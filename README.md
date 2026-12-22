# NCAA March Madness Bracket Optimizer

A bracket optimization tool built in Rust. It solves the single-bracket problem
exactly, and uses genetic algorithms and Monte Carlo simulation for multi-bracket
portfolios.

## Features

- **Exact single-bracket solver**: the highest-expected-value bracket, proven optimal, in milliseconds
- **Free data sources, no API keys**: BartTorvik season game logs, the NCAA's own API, or ESPN
- **Genetic Algorithm Optimization**: Population-based evolution with Team-Round mutation and crossover
- **Portfolio Optimization**: Enter several brackets that cover for each other, built to finish first in your pool
- **Monte Carlo Simulation**: Score brackets against thousands of simulated tournament outcomes
- **Configurable Scoring**: Support for various scoring systems (per-round points, seed bonuses)
- **Team locks**: pin any team to any round, honored exactly and preserved through optimization

## How It Works

### Core Concepts

**Exact expected value**: A bracket's expected score is the sum over its 63
picks of `points × P(that pick actually wins that game)`. The advancement
probabilities depend only on the rating model, never on your picks, so they are
computed once by a pass over the bracket tree. No sampling, no error bars.

**Monte Carlo Scenarios**: The optimizer generates thousands of random tournament brackets based on team win probabilities (derived from ELO ratings). These scenarios represent possible tournament outcomes.

**Best-Ball Scoring**: For a portfolio of N brackets, the score against each scenario is the *maximum* score among all brackets. The fitness is the average best-ball score across all scenarios. This naturally encourages diversity.

**Team-Round Pairs**: The genetic algorithm operates on Team-Round pairs as genes (e.g., "Duke reaches the Final Four"). This is semantically meaningful - mutations and crossovers preserve bracket consistency.

### Single-Bracket Modes (`--optimization-mode`)

The expected-value objective is linear in the advancement probabilities, and the
only coupling between games is structural — the team you pick to win a game must
be a team you already advanced into it. That makes it a dynamic program over the
bracket tree rather than a search problem:

```text
best[game][team] = points(round, seed) × P(team wins game)
                 + best[child containing team][team]
                 + MAX over u of best[other child][u]
```

64 teams over 6 rounds, a few thousand multiply-adds.

| Mode | What it does |
|---|---|
| `exact` (default) | Dynamic program. Provably optimal, deterministic, ~3 ms. |
| `ga` | Population-based GA against Monte Carlo scenarios. |
| `hybrid` | Simulated annealing with GA operators. |
| `legacy` | Hill climbing. |

The heuristic modes print their gap to the exact optimum, so their output can be
read against the number it should be compared with:

```text
Expected score of this bracket: 232.88
Exact optimum:                  233.38  (gap 0.50, 99.8% of optimum)
```

Monte Carlo is still what portfolio mode needs: best-ball scoring takes a
maximum over your brackets, which is not linear and has no equivalent closed
form.

### Portfolio Modes (`--portfolio-strategy`)

1. **Exact basis + coordinate ascent** (`--portfolio-strategy exact-basis`, default)
   - Maximizes `P(one of my entries finishes first)` against the rest of the
     pool or, with `--objective best-ball`, expected best-ball score — see
     [Objectives](#objectives)
   - Builds every bracket that is exactly optimal subject to one extra
     advancement requirement — 384 constrained solves, a few milliseconds — and
     greedily selects the entries that add most to the portfolio
   - Then sweeps entries one at a time, replacing each with the best alternative
     on offer, until nothing improves. Besides those brackets and every one-team
     change, the exact solver proposes some of its own: the best bracket over
     just the tournaments where that entry could still change the result
   - Deterministic, and the strongest of these on held-out tournaments
   - Also reports a held-out figure, from tournaments and opponents the search
     never saw, so you can see how much of the gain is real rather than fitted
     to the sample

2. **Whole Portfolio GA** (`--portfolio-strategy ga-whole`)
   - Evolves entire portfolios as individuals
   - Each portfolio contains N brackets
   - Fitness = best-ball score against Monte Carlo scenarios

3. **Sequential Portfolio** (`--portfolio-strategy ga-sequential`)
   - Optimizes brackets one at a time
   - Each new bracket is optimized for marginal contribution to the frozen portfolio
   - Often finds better solutions than whole portfolio evolution

4. **Simulated Annealing** (`--portfolio-strategy annealing`)
   - Classic SA optimization on portfolio
   - Uses Team-Round mutations

### Objectives

Maximizing expected *score* is only correct if your payout is linear in points.
Most pools pay the top finisher, and then what you want is
`P(one of my entries finishes first)` — which depends on what everyone else
entered, not just on the tournament.

That distinction is not cosmetic. The expected-score-optimal bracket is
favourite-heavy, and so is the public consensus bracket, so maximizing expected
score steers you toward the bracket most likely to be duplicated by a large
slice of the field. In 2023, 18.9% of ESPN's 18.9 million entries picked Alabama
to win it all: being right about Alabama meant splitting first place with three
and a half million people.

So `--portfolio` optimizes for finishing first unless you say otherwise. Tell it
how big your pool is; it assumes 100 entries, yours included:

```bash
# Three brackets for a 200-person pool
cargo run --release -- --tournament-year 2027 --portfolio 3 --pool-entries 200

# One bracket for the same pool. (Without --portfolio you get the bracket with
# the highest expected score instead.)
cargo run --release -- --tournament-year 2027 --portfolio 1 --pool-entries 200

# A pool that pays by points rather than by place
cargo run --release -- --tournament-year 2027 --portfolio 3 --objective best-ball
```

This is also what makes several brackets hedge each other. An entry earns
nothing in a tournament another of yours has already won, so the second and
third are chosen for the outcomes the first one misses.

Against the real 2023 ESPN field, scoring each portfolio by how often it
actually finishes first in tournaments, and against opponents, that none of them
was built on (`cargo run --release --bin bench -- contrarian`):

| Pool size | Entries | EV-optimal | Best-ball | First-place | vs EV |
|---:|---:|---:|---:|---:|---:|
| 20 | 1 | 17.327% | 17.096% | **17.869%** | 1.03x |
| 100 | 1 | 4.411% | 4.307% | **5.104%** | 1.16x |
| 100 | 3 | 4.492% | 11.348% | **12.914%** | 2.88x |
| 1,000 | 3 | 0.802% | 1.654% | **2.580%** | 3.22x |
| 10,000 | 3 | 0.144% | 0.226% | **0.467%** | 3.25x |

Two things to read off it. **Pool size decides how contrarian to be**: in a
20-person pool the expected-score bracket is nearly optimal, and by 1,000
entrants optimizing for first place wins over three times as often. And the
**expected score you give up is small** — the winning entries above sacrifice at
most 15 points of expected score out of ~233 to multiply their win rate.

At one entry in a 100-person pool the objective already changes the champion,
from Houston (the expected-score optimum, and a popular pick) to Gonzaga.

**Where the opponent model comes from.** ESPN's Tournament Challenge publishes,
for every round and all 64 teams, the share of entries picking that team to
survive. They are fetched for you, refreshed on each run until entries close,
and cached under `./data/`. Those are marginals, not whole brackets, so
`field.rs` reconstructs a joint distribution: walking the bracket, an entry
advances a team with probability proportional to its *conditional* advance rate,
which reproduces the published marginals while producing legal brackets. Supply
your own numbers with `--pick-popularity <file.json>` (same schema as the
cache). If ESPN has nothing for that year the run says so and falls back to
`--chalk-tilt` — a model of a public that picks chalkier than the ratings
justify. The fallback is a shape, not data, and how concentrated the public is
on the favourite is the single biggest input to this objective; `--fetch-picks
<year>` stops instead of guessing.

**Limits.** The competition is simulated directly: `--pool-entries` brackets,
and new ones throughout the simulation, so the answer does not depend on one
arbitrary guess at who you are playing. That takes a few seconds for three
entries in a pool of 100 or 1,000, and about half a minute for ten entries or a
pool of 10,000. Optimizing for first place also leans much harder on the rating
model being right than maximizing expected score does.

## Installation

```bash
git clone https://github.com/corykiser/NCAA-Rust2.git
cd NCAA-Rust2
cargo build --release
```

## Usage

### Basic Usage

```bash
# Generate a 5-bracket portfolio for a 50-person pool
cargo run --release -- --portfolio 5 --pool-entries 50

# The same with a genetic algorithm, which maximizes best-ball score
cargo run --release -- --portfolio 5 --portfolio-strategy ga-whole --generations 200

# Generate using sequential optimization
cargo run --release -- --portfolio 5 --portfolio-strategy ga-sequential --generations 200 --pool-size 10000
```

### Rating Models

`--ratings` decides how game results become the one number per team that every
optimizer is downstream of. Measured over nine seasons and 600 NCAA tournament
games — the harness is in `analysis/win-probability/`, the full write-up in
[docs/WIN_PROBABILITY_METHODS.md](docs/WIN_PROBABILITY_METHODS.md):

| `--ratings` | What it is | Tournament log loss | Needs |
|---|---|---|---|
| `adjusted` (default) | Ridge least squares solving every team's strength at once | **0.544** | A season game log |
| `elo` | The original streaming Elo, kept so the two can be raced | 0.608 | A season game log |
| `seed` | Seed number alone, from a monotone fit to nine tournaments | 0.562 | Nothing but the bracket |

For reference, a coin flip is 0.693. Elo learns strength of schedule
transitively, one game at a time, and with ~360 teams playing ~30 games each it
never finishes propagating — which is why it loses to the seed numbers the
selection committee published. The adjusted fit solves for every team
simultaneously and lands within noise of BartTorvik's own published T-Rank.

The adjusted ratings also credit teams for where the preseason AP poll had them,
up to 1.75 points for the top team. Over sixteen tournaments that improved log
loss by a further 0.003, on seasons held out of the fit. The poll is fetched
once a season; without it the run says so and uses the games alone.

`seed` is the backup. It is used automatically, with a loud banner, whenever the
chosen model cannot be produced — no game log, an empty season, a degenerate
fit — because a bracket built from seeds is worth entering and a bracket built
from 1500-for-everyone is not. Pick it explicitly to skip the game fetch
entirely.

```bash
# The default
cargo run --release -- --tournament-year 2027

# Race the old model against the new one on the same field
cargo run --release -- --tournament-year 2027 --ratings elo

# No game data needed at all
cargo run --release -- --tournament-year 2027 --ratings seed
```

Expected-score numbers are **not comparable across rating models**. A model that
is more confident reports a higher expected score whether or not it is more
right; only out-of-sample log loss says which is better.

### Data Sources

Everything the optimizer needs is free and needs no key or account.

| `--source` | Where it comes from | How it fetches | Notes |
|---|---|---|---|
| `torvik` (default) | `barttorvik.com` season game log | One CSV request for the whole season | Marks neutral-site games |
| `ncaa` | `ncaa-api.henrygd.me` scoreboard | One request per day, ~158 per season | Official results; no neutral-site flag, which costs about 0.001 of log loss |
| `espn` | `site.api.espn.com` scoreboard | One request per day | Frequently answers `403` to cloud and datacenter IPs |
| `csv` | Bundled `fivethirtyeight_ncaa_forecasts.csv` | Local file | **Frozen 2023 data.** FiveThirtyEight shut down in 2025 |

The `ncaa` and `espn` scoreboards include games against schools outside Division
I. Those are left out, because they inflate the ratings of whoever scheduled them.

`--source` only decides where *game results* come from. Three other feeds are used
regardless, and all are also free:

- **The field**: `ncaa-api.henrygd.me/brackets/basketball-men/d1/{year}` — the
  NCAA's published bracket, with every seed, the region names, and the Final
  Four pairing. Fetched automatically, for `--tournament-year` or the
  tournament that ends the season.
- **The preseason AP poll**: `sports.core.api.espn.com`, for the default ratings.
- **The opposing pool**: ESPN Tournament Challenge pick rates, for portfolios
  that aim to finish first (see [Objectives](#objectives)).

Schools are matched between feeds on the NCAA's id for them, not on their
names, which every feed abbreviates differently (`src/team_ids.csv`).

Each source has its own cache, refreshed after six hours. If the refresh fails,
a copy up to a week old is used with a warning rather than thrown away.

The 2023 CSV is kept because the tests and `bench` run against a real, fixed
field. It is not a data source for a current bracket — 538's endpoints now
redirect to abcnews.com.

```bash
# Ratings from the NCAA's own API instead of Torvik
cargo run --release -- --source ncaa --portfolio 5
```

### A Season Start to Finish

```bash
# November through Selection Sunday: ratings only, refreshed as games are played
cargo run --release -- --elo-only   # alias: --ratings-only

# Selection Sunday onward: the real field, once the NCAA publishes it
cargo run --release -- --tournament-year 2027

# Three entries, optimized for actually winning a 200-person pool
cargo run --release -- --tournament-year 2027 --portfolio 3 \
    --pool-entries 200
```

The season and the tournament year are one choice: give either and the other
follows, and a pair that disagrees is an error. With neither, it is the current
season (`2026-2027` from July 2026 onward). Before November the game log is
empty and the tool says so rather than producing ratings from nothing.

Before Selection Sunday there is no bracket to fill in, and the tool stops and
says so. To see what it does before then, `--sample-bracket` uses the 2024 field
as a stand-in; those are not this year's teams.

### The Opening Round

From 2027 the field is 76 teams, and twelve opening-round games on Tuesday and
Wednesday decide who gets the last twelve of the 64 bracket slots. You can run
the optimizer before they are played. An undecided slot is shown as
`Texas/NC State` and rated as a weighted mix of the two schools, and picking it
means picking whichever one gets through; `--lock-team` accepts either name.

The bracket is fetched again on each run until every slot is settled, so
rerunning on Thursday morning picks up the winners. The same applies to the four
First Four games of the 68-team years.

### Key Options

| Option | Description | Default |
|--------|-------------|---------|
| `--optimization-mode` | `exact`, `ga`, `hybrid`, or `legacy` (single bracket) | `exact` |
| `--portfolio N` | Number of brackets to generate | - |
| `--portfolio-strategy` | `exact-basis`, `ga-whole`, `ga-sequential`, `annealing`, `champion`, `diverse` | `exact-basis` |
| `--pool-entries N` | Everyone in your pool, you included | 100 |
| `--objective` | `first-place`, or `best-ball` if your pool pays by points | `first-place` |
| `--tournament-year` | Tournament to fill in; also selects its season | Current season's |
| `--season` | Season to rate teams on, e.g. `2026-2027` | `--tournament-year`'s |
| `--sample-bracket` | Use the 2024 field as a stand-in before the bracket is out | false |
| `--lock-team` | Pin a team to a round, e.g. `"Duke:FinalFour"` (repeatable) | - |
| `--generations N` | GA generations per optimization | 200 |
| `--pool-size N` | Number of Monte Carlo scenarios | 60000 for `exact-basis`, else 10000 |
| `--ratings` | Rating model: `adjusted`, `elo`, or `seed` | `adjusted` |
| `--source` | Where game results come from: `torvik`, `ncaa`, `espn`, or `csv` | `torvik` |
| `--allow-partial-data` | Proceed despite missing game data (see below) | false |
| `--verbose` | Show detailed progress | false |

### Team Locks

```bash
# Solve exactly for the best bracket in which Duke reaches the Final Four
cargo run --release -- --lock-team "Duke:FinalFour"

# Locks compose, and everything they do not pin is still optimized
cargo run --release -- --lock-team "Duke:FinalFour" --lock-team "UConn:Winner"
```

Rounds are `Round2`, `Sweet16`, `Elite8`, `FinalFour`, `Championship`, `Winner`.
Locks that cannot hold together are rejected up front:

```text
Error: Houston and Alabama cannot both win their round-5 game — they meet there
```

Locks hold in every bracket of a portfolio, whichever strategy builds it. The
`champion` strategy needs a different champion per bracket, so locking a team to
`Winner` leaves it one bracket to make, and it says so.

A team name must be the team's own, in any feed's spelling of it (`UConn`,
`Connecticut`). Anything else is an error with suggestions, never a silent guess
at a different school.

### Data Integrity

Ratings computed from a missing or partial season look exactly like real ones —
every team sits at the 1500 default and every matchup becomes a coin flip. A
failed or incomplete fetch is therefore a hard error, and an incomplete season
is never written to the cache. `--allow-partial-data` opts out.

### Scoring Configuration

```bash
# Custom scoring (points per round)
cargo run --release -- --portfolio 5 \
  --score-r1 1 --score-r2 2 --score-r3 4 \
  --score-r4 8 --score-r5 16 --score-r6 32 \
  --seed-r1 add --seed-r4 multiply
```

Seed scoring modes:
- `add`: Base points + seed number
- `multiply`: Base points × seed number
- `none`: Base points only

## Configuration File

Create a `config.yaml` for persistent settings:

```yaml
scoring:
  round_scores: [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
  seed_scoring: [Add, Add, Add, Multiply, Multiply, Multiply]

ga:
  population_size: 100
  generations: 200
  mutation_rate: 0.3
  crossover_rate: 0.8
  elitism_count: 5
  tournament_size: 3

simulation:
  pool_size: 60000   # leave out for a default that suits the strategy
```

## Architecture

```
src/
├── main.rs          # CLI and orchestration
├── tree.rs          # Static bracket structure: child/parent/round tables
├── advancement.rs   # Exact per-game advancement probabilities
├── exact.rs         # Exact optimal bracket (dynamic program) and EV scoring
├── bracket.rs       # Bracket representation and scoring
├── picks.rs         # Compact bracket the optimizers work on: 63 winners + 63 bits
├── score.rs         # Scenario pool and the branchless SIMD scoring kernels
├── optimize.rs      # Portfolio construction: exact basis, greedy, coordinate ascent, solver proposals
├── field.rs         # The rest of the pool: public pick rates and opponent sampling
├── ga.rs            # Genetic algorithm (MonteCarloScenarios, TeamRoundMutator, LockSet)
├── ingest.rs        # Data loading, field validation, team ratings
├── names.rs         # Deterministic team-name resolution
├── team_ids.rs      # One id per school across feeds (table in team_ids.csv)
├── ratings.rs       # Opponent-adjusted ratings (default) and the seed fallback
├── poll.rs          # The preseason AP poll, credited on top of those ratings
├── elo.rs           # ELO rating calculations
├── api.rs           # HTTP clients, caching, and the per-day scoreboard sources
├── torvik.rs        # BartTorvik season game log (the default ratings source)
├── ncaa_bracket.rs  # The NCAA's published bracket: field, seeds, regions, FF pairing
├── portfolio.rs     # Portfolio management and constrained brackets
├── anneal.rs        # Simulated annealing optimizer
└── config.rs        # YAML configuration
```

The bracket layout lives in exactly one place, `tree.rs`. Within a region the
eight round-1 games are in seed order (`1v16, 2v15, ...`), which is *not* tree
order — the `1v16` winner plays the `8v9` winner. Every module that needs to
walk the bracket uses the child/parent tables rather than re-deriving that.

## Configuration Precedence

Built-in defaults, then `config.yaml`, then CLI flags. A flag you do not pass
leaves the config file's value in place; a flag you do pass wins.

## Performance

Single bracket, exact mode: ~3 ms including CSV parsing, and deterministic.

Portfolio mode is where the work goes, and it is dominated by one kernel:
scoring a candidate bracket against a pool of sampled tournaments. Three changes
account for most of the speedup over the original implementation.

**The scoring loop is branchless.** Written the obvious way — `if the winners
match { score += points }` — it compiles to a branch per game, and whether a
pick matches a sampled tournament is close to a coin flip, so one scenario costs
sixty branch mispredictions. `score.rs` compares sixteen games at a time with
SSE2 and masks the payouts instead.

**The scenario pool is bytes.** A scenario is 64 bytes of winner indices, not a
`Bracket` with three reference-counted team handles per game. A 10,000-scenario
pool went from ~75 MB and two million atomic refcount operations to 640 KB.

**Frozen work is not recomputed.** When a portfolio is fixed except for one
entry, the rest of it has a constant per-scenario best; evaluating a replacement
costs one bracket's scoring rather than the whole portfolio's.

Measured on four cores against the shipped 2023 field (`cargo run --release
--bin bench`):

| Benchmark | Before | After | |
|---|---:|---:|---:|
| Build a 10,000-scenario pool | 71.2 ms | 2.1 ms | 33x |
| Score one bracket vs 10k scenarios | 854 µs | 77 µs | 11x |
| Best-ball, 5 brackets vs 10k | 3.70 ms | 0.72 ms | 5.1x |
| Marginal contribution vs 10k | 4.32 ms | 0.13 ms | 34x |
| Force a team to a round | 354 ns | 23 ns | 15x |
| GA, single bracket, 100 pop x 20 gen | 1.63 s | 55 ms | 30x |
| GA, 5-bracket portfolio, 50 pop x 10 gen | 1.97 s | 86 ms | 23x |

Those are the same operations doing the same thing — `cargo test` checks the new
kernel against the original scorer pick for pick.

### Does it find better portfolios?

Speed only matters if the answers improve. Optimizing against a finite sample of
tournaments will always flatter itself, so the comparison below scores each
result on a *held-out* pool of 200,000 scenarios it was never optimized
against. Training pool 50,000 scenarios; GAs at 100 population by 200
generations.

| Entries | `exact-basis` | `ga-whole` | `ga-sequential` |
|---:|---:|---:|---:|
| 1 | **233.31** (0.2 s) | 231.94 (3.0 s) | 232.03 (2.3 s) |
| 3 | **277.30** (2.4 s) | 276.56 (5.7 s) | 274.42 (8.7 s) |
| 5 | **296.43** (3.6 s) | 295.34 (8.7 s) | 292.62 (16.3 s) |
| 10 | **323.32** (8.4 s) | 319.93 (16.6 s) | 320.03 (29.5 s) |

Reproduce with `cargo run --release --bin bench -- quality`.

The single-entry row is the tell: `exact-basis` returns the provably optimal
bracket there, and the GAs do not reach it even with 200 generations.

## Tests

```bash
cargo test
```

The suite checks the properties that matter rather than only unit behavior: that
every bracket produced by any path is structurally legal, that the bit encoding
round-trips, that forcing a team to a round actually gets it there, that locks
survive mutation, and that the dynamic program's answer matches exhaustive
enumeration of all 32,768 outcomes of each region.

## License

MIT License

Copyright (c) 2022-2025 Cory Kiser

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
