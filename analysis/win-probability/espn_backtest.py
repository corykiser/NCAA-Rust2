"""An independent check of src/ratings.rs, on data it was not fitted to.

The constants in ratings.rs came from BartTorvik's logs for 2017-2026. This
scores them on ESPN's, for 2010-2026: another feed, and seven tournaments that
had no part in choosing them. It is also where POLL_POINTS_PER_SPOT comes from,
and the reason api.rs leaves out games against schools outside Division I.

Ratings are frozen the day before the tournament starts, as they are for someone
filling in a bracket. Needs only numpy.

    python3 espn_backtest.py fetch    # ~2,750 small requests, about 4 minutes
    python3 espn_backtest.py          # a few seconds
"""
import collections, concurrent.futures, csv, datetime, json, os, sys, time
import urllib.error, urllib.request
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DAYS, POLLS = os.path.join(HERE, "espn"), os.path.join(HERE, "polls")
YEARS = [y for y in range(2010, 2027) if y != 2020]  # no tournament in 2020
SCOREBOARD = ("https://site.api.espn.com/apis/site/v2/sports/basketball/"
              "mens-college-basketball/scoreboard?dates={:%Y%m%d}&groups=50&limit=500")
POLL = ("https://sports.core.api.espn.com/v2/sports/basketball/leagues/"
        "mens-college-basketball/seasons/{}/types/2/weeks/1/rankings/1")
POINTS_PER_LOGIT = 7.109
SECOND_IDS = {"6446": "112358"}  # LIU, which ESPN lists twice before 2020


# ---------------------------------------------------------------- fetching

def season_days(year):
    day, end = datetime.date(year - 1, 11, 1), datetime.date(year, 4, 10)
    while day <= end:
        yield day
        day += datetime.timedelta(1)

def get(url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=40) as r:
                return json.load(r)
        except Exception as error:
            if attempt == 3 or getattr(error, "code", None) == 404:
                raise
            time.sleep(2 ** attempt)

def fetch_day(day):
    path = os.path.join(DAYS, f"{day}.json")
    if os.path.exists(path):
        return
    games = []
    for event in get(SCOREBOARD.format(day))["events"]:
        c = event["competitions"][0]
        side = {t["homeAway"]: t for t in c["competitors"]}
        if len(side) != 2:
            continue
        rank = lambda t: (t.get("curatedRank") or {}).get("current")
        games.append(dict(
            id=event["id"], done=event["status"]["type"].get("completed"),
            neutral=c.get("neutralSite"),
            note=(c.get("notes") or [{}])[0].get("headline"),
            h=side["home"]["team"]["id"], a=side["away"]["team"]["id"],
            hs=side["home"].get("score"), as_=side["away"].get("score"),
            hr=rank(side["home"]), ar=rank(side["away"])))
    json.dump(games, open(path, "w"))

def fetch_poll(year):
    path = os.path.join(POLLS, f"{year}.json")
    if not os.path.exists(path):
        try:
            ranks = get(POLL.format(year))["ranks"]
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise
            ranks = []  # 2010-11 is missing; load() makes do
        json.dump([(r["team"]["$ref"].split("/teams/")[1].split("?")[0], r["current"])
                   for r in ranks], open(path, "w"))

def fetch():
    os.makedirs(DAYS, exist_ok=True); os.makedirs(POLLS, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch_day, [d for y in YEARS for d in season_days(y)]))
        list(pool.map(fetch_poll, YEARS))


# ---------------------------------------------------------------- the season

def listed_ids():
    path = os.path.join(HERE, "..", "..", "src", "team_ids.csv")
    rows = csv.reader(line for line in open(path) if not line.startswith("#"))
    next(rows)
    return {row[1] for row in rows}

def division_one(games, listed):
    """The rule in api.rs: in the table, or a full schedule partly at home."""
    played, home = collections.Counter(), collections.Counter()
    for g in games:
        played[g["h"]] += 1; played[g["a"]] += 1; home[g["h"]] += not g["neutral"]
    counts = sorted(n for t, n in played.items() if t in listed)
    typical = counts[len(counts) // 2]
    return {t for t, n in played.items()
            if t in listed or (2 * n >= typical and 4 * home[t] >= n)}

def is_tournament(game):
    note = (game["note"] or "").upper()
    return "MEN'S BASKETBALL CHAMPIONSHIP" in note and any(k in note for k in (
        "REGION", "FINAL FOUR", "NATIONAL CHAMPIONSHIP", "NATIONAL SEMIFINAL",
        "FIRST FOUR", "OPENING ROUND", "1ST ROUND"))

def load(year, listed):
    seen, games = set(), []
    for day in season_days(year):
        for g in json.load(open(os.path.join(DAYS, f"{day}.json"))):
            if not g["done"] or g["id"] in seen or not g["hs"] or not g["as_"]:
                continue
            g["margin"] = int(g["hs"]) - int(g["as_"]); g["date"] = day
            g["h"], g["a"] = (SECOND_IDS.get(t, t) for t in (g["h"], g["a"]))
            if g["margin"]:
                seen.add(g["id"]); games.append(g)
    tourney = [g for g in games if is_tournament(g)]
    start = min(g["date"] for g in tourney)
    before = [g for g in games if g["date"] < start]
    poll = {t: 26 - r for t, r in json.load(open(os.path.join(POLLS, f"{year}.json")))}
    if not poll:
        # ESPN has no poll for 2010-11, but the first scoreboards carry the ranks.
        for g in games:
            if (g["date"] - games[0]["date"]).days <= 10:
                for team, rank in ((g["h"], g["hr"]), (g["a"], g["ar"])):
                    if rank and rank <= 25:
                        poll.setdefault(team, 26 - rank)
    return dict(before=before, tourney=tourney, start=start, poll=poll,
                d1=division_one(before, listed))

def fit(games, lam=1.0, site_flags=True, cap=None):
    """ratings.rs's ridge fit. Returns {team: points} and the home edge."""
    ids = {t: i for i, t in enumerate(sorted({t for g in games for t in (g["h"], g["a"])}))}
    n = len(ids)
    X = np.zeros((len(games), n + 1))
    row = np.arange(len(games))
    X[row, [ids[g["h"]] for g in games]] = 1
    X[row, [ids[g["a"]] for g in games]] = -1
    X[:, n] = [0.0 if g["neutral"] and site_flags else 1.0 for g in games]
    y = np.array([g["margin"] for g in games], float)
    if cap:
        y = np.clip(y, -cap, cap)
    solution = np.linalg.solve(X.T @ X + np.diag([lam] * n + [1e-6]), X.T @ y)
    return {t: solution[i] for t, i in ids.items()}, solution[n]


# ---------------------------------------------------------------- scoring

RNG = np.random.default_rng(1)

def log_loss(margin, won):
    return np.logaddexp(0, -np.where(won, margin, -margin) / POINTS_PER_LOGIT)

def interval(diff):
    draws = diff[RNG.integers(0, len(diff), (8000, len(diff)))].mean(1)
    return "[%+.4f, %+.4f]" % tuple(np.percentile(draws, [2.5, 97.5]))

def best_scale(margin, won):
    b = 1 / 7.0
    for _ in range(50):
        p = 1 / (1 + np.exp(-b * margin))
        info = (p * (1 - p) * margin ** 2).sum()
        b += ((won - p) * margin).sum() / info
    se = info ** -0.5
    return "%.2f (%.2f to %.2f)" % (1 / b, 1 / (b + 1.96 * se), 1 / (b - 1.96 * se))

def predict(seasons, everyone=False, **options):
    out = []
    for y in YEARS:
        s = seasons[y]
        games = [g for g in s["before"] if everyone or (g["h"] in s["d1"] and g["a"] in s["d1"])]
        rating, _ = fit(games, **options)
        out += [rating[g["h"]] - rating[g["a"]] for g in s["tourney"]]
    return np.array(out)

def poll_strength(rows):
    """Points per spot, in rating points, and its standard error (by season)."""
    year, margin, F = rows[:, 0], rows[:, 1], rows[:, 2:4]
    inv = np.linalg.inv(F.T @ F)
    b = inv @ F.T @ margin
    scores = [F[year == y].T @ (margin - F @ b)[year == y] for y in np.unique(year)]
    k = len(scores)
    cov = inv @ sum(np.outer(s, s) for s in scores) @ inv * k / (k - 1)
    return b[1] / b[0], cov[1, 1] ** 0.5 / b[0]

def pooled(*samples):
    est = [poll_strength(s) for s in samples]
    w = np.array([1 / se ** 2 for _, se in est])
    return float(np.dot([e for e, _ in est], w) / w.sum()), float(w.sum() ** -0.5)

def late_games(year, s):
    """The six weeks before the tournament, each predicted from the games before it."""
    games, rows = [g for g in s["before"] if g["h"] in s["d1"] and g["a"] in s["d1"]], []
    for week in range(6, 0, -1):
        lo = s["start"] - datetime.timedelta(7 * week)
        rating, edge = fit([g for g in games if g["date"] < lo])
        for g in games:
            if lo <= g["date"] < lo + datetime.timedelta(7) and g["h"] in rating and g["a"] in rating:
                rows.append((year, g["margin"],
                             rating[g["h"]] - rating[g["a"]] + (0 if g["neutral"] else edge),
                             s["poll"].get(g["h"], 0) - s["poll"].get(g["a"], 0)))
    return rows

def main():
    listed = listed_ids()
    seasons = {y: load(y, listed) for y in YEARS}
    games = [(y, g) for y in YEARS for g in seasons[y]["tourney"]]
    year = np.array([y for y, _ in games])
    won = np.array([g["margin"] > 0 for _, g in games])
    print(f"{sum(len(s['before']) for s in seasons.values())} games before "
          f"{len(YEARS)} tournaments of {len(games)} games\n")

    base = predict(seasons); L = log_loss(base, won)
    print(f"as shipped, no poll: {L.mean():.4f}   2010-16 {L[year < 2017].mean():.4f}"
          f"   2017-26 {L[year >= 2017].mean():.4f}")
    print(f"best points per logit: {best_scale(base, won)}\n")
    for name, options in [("lambda 0.25", dict(lam=0.25)), ("lambda 0.5", dict(lam=0.5)),
                          ("lambda 2", dict(lam=2)), ("lambda 4", dict(lam=4)),
                          ("lambda 8", dict(lam=8)), ("margin cap 20", dict(cap=20)),
                          ("margin cap 30", dict(cap=30)),
                          ("no neutral-site flags", dict(site_flags=False)),
                          ("with non-Division I games", dict(everyone=True)),
                          ("both of those", dict(everyone=True, site_flags=False))]:
        M = log_loss(predict(seasons, **options), won)
        print(f"  {name:28s}{M.mean():.4f}  {(M - L).mean():+.4f} {interval(M - L)}")

    p = 1 / (1 + np.exp(-abs(base) / POINTS_PER_LOGIT)); right = (base > 0) == won
    print("\nfavourite said / won")
    for lo, hi in [(.5, .6), (.6, .7), (.7, .8), (.8, .9), (.9, .96), (.96, 1.01)]:
        k = (p >= lo) & (p < hi)
        print(f"  {p[k].mean():.3f} / {right[k].mean():.3f}  (n = {k.sum()})")

    spots = np.array([seasons[y]["poll"].get(g["h"], 0) - seasons[y]["poll"].get(g["a"], 0)
                      for y, g in games])
    T = np.column_stack([year, [g["margin"] for _, g in games], base, spots]).astype(float)
    W = np.array([r for y in YEARS for r in late_games(y, seasons[y])], float)
    print("\npreseason AP poll, points per spot")
    print("  tournament %.3f +/- %.3f" % poll_strength(T))
    print("  six weeks before it %.3f +/- %.3f" % poll_strength(W))
    print("  pooled %.3f +/- %.3f" % pooled(T, W))
    M = np.empty(len(games))
    for y in YEARS:  # the strength is learned without the season it is scored on
        k = year == y
        c, _ = pooled(T[~k], W[W[:, 0] != y])
        M[k] = log_loss(base[k] + c * spots[k], won[k])
    d = M - L
    print(f"  held out: {M.mean():.4f}  {d.mean():+.4f} {interval(d)}, better in "
          f"{sum(d[year == y].mean() < 0 for y in YEARS)} of {len(YEARS)} seasons; "
          f"2010-16 {d[year < 2017].mean():+.4f}, 2017-26 {d[year >= 2017].mean():+.4f}")
    shipped = log_loss(base + 0.07 * spots, won)
    print(f"  as shipped, 0.07: {shipped.mean():.4f}; best points per logit "
          f"{best_scale(base + 0.07 * spots, won)}")

if __name__ == "__main__":
    fetch() if sys.argv[1:] == ["fetch"] else main()
