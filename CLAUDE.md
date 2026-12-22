# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

NCAA March Madness bracket optimizer written in Rust. Uses ELO ratings
calculated from live game data. Every feed it depends on is free and keyless:
BartTorvik's season game log (default), the NCAA's API, or ESPN. The bundled
FiveThirtyEight CSV is a frozen 2023 snapshot kept for tests and benchmarks —
538 shut down in 2025 and its endpoints redirect to abcnews.com.

The single-bracket problem is solved **exactly** (`src/exact.rs`) — maximizing expected score is a dynamic program over the bracket tree, not a search. Genetic algorithms and simulated annealing remain for multi-bracket portfolios, where best-ball scoring takes a maximum over brackets and has no closed form.

## Build and Run Commands

```bash
# Build the project
cargo build --release

# Run with default settings (BartTorvik ratings, this season's bracket).
# Errors until the bracket is published on Selection Sunday.
cargo run --release
cargo run --release -- --sample-bracket       # 2024 field as a stand-in

# A particular tournament; the season follows from the year
cargo run --release -- --tournament-year 2026

# Run with specific data source
cargo run --release -- --source torvik  # BartTorvik game log (default)
cargo run --release -- --source ncaa    # NCAA API (henrygd), one request per day
cargo run --release -- --source espn    # ESPN API; 403s from datacenter IPs
cargo run --release -- --source csv     # Frozen 2023 FiveThirtyEight snapshot

# Generate portfolio of diverse brackets
cargo run --release -- --portfolio 5 --portfolio-strategy exact-basis

# Portfolios maximize P(finish first) against the real public field. Say how
# big the pool is, or ask for raw points
cargo run --release -- --tournament-year 2027 --portfolio 3 --pool-entries 200
cargo run --release -- --tournament-year 2027 --portfolio 3 --objective best-ball
cargo run --release -- --portfolio 5 --portfolio-strategy ga-whole
cargo run --release -- --portfolio 5 --portfolio-strategy ga-sequential
cargo run --release -- --portfolio 5 --portfolio-strategy annealing
cargo run --release -- --portfolio 5 --portfolio-strategy champion
cargo run --release -- --portfolio 5 --portfolio-strategy diverse

# ELO-only mode (skip bracket optimization)
cargo run --release -- --elo-only

# Lock specific teams to reach rounds
cargo run --release -- --lock-team "Duke:FinalFour" --lock-team "UConn:Winner"

# Run tests
cargo test

# Benchmark the hot paths (synthetic-free: uses the shipped 2023 field)
cargo run --release --bin bench
cargo run --release --bin bench -- score/        # filter to one group
cargo run --release --bin bench -- quality       # portfolio quality shootout
cargo run --release --bin bench -- hedge         # is the EV optimum a good entry?
cargo run --release --bin bench -- contrarian    # objective vs pool size

# Run single test
cargo test test_expected_score
```

## Architecture

### Core Data Flow
1. **Data Ingestion** (`api.rs`, `torvik.rs`, `ingest.rs`): Fetch game results from BartTorvik, the NCAA API, ESPN, or the frozen CSV, and parse into `GameResult` structs
2. **Rating Calculation** (`ratings.rs`, `elo.rs`): Solve every team's strength at once by ridge least squares on game margin, then credit the preseason AP poll (`poll.rs`) (default), or process games chronologically with Elo (`--ratings elo`), or use seed alone (`--ratings seed`, the fallback)
3. **Tournament Setup** (`ncaa_bracket.rs`, `ingest.rs`): Read the NCAA's published bracket, then create `TournamentInfo` with 64 teams organized by region and seed
4. **Bracket Simulation** (`bracket.rs`): Generate brackets using Monte Carlo simulation with probability-weighted outcomes
5. **Optimization** (`exact.rs`, `ga.rs`, `anneal.rs`, `pool.rs`): the single bracket is solved exactly; the heuristics remain for portfolios and for comparison
6. **Portfolio Generation** (`optimize.rs`, `portfolio.rs`): build multi-entry portfolios that maximize the chance of finishing first, or expected best-ball score

### Key Structs

- **`TournamentInfo`**: Holds 64 teams with `RcTeam` (Arc<Team>) for efficient sharing, plus the derived tables the optimizers need (`seed_of`, `region_rank`, `r1_teams`, `r1_game_of_team`, `advancement`). The field is validated on construction — duplicate `(region, seed)` slots, duplicate names, and out-of-range seeds are rejected rather than silently overwriting each other.
- **`Bracket`**: 63 games stored as flat vector (R1: 0-31, R2: 32-47, R3: 48-55, R4: 56-59, R5: 60-61, R6: 62), uses binary representation for mutations. This is the *display* form — the optimizers work on `Picks` (see below) and materialise a `Bracket` once, at the end.
- **`Picks`** (`src/picks.rs`): the same bracket in 72 bytes of `Copy` data — 63 winner indices plus the 63-bit encoding, no allocation and no reference counting.
- **`ScenarioPool`** (`src/score.rs`): sampled tournaments as flat bytes, with the branchless SIMD kernels that score candidates against them.
- **`Game`**: Single matchup with win probabilities calculated via logistic function: `1 / (1 + 10^(-rating_diff * 30.464 / 400))`
- **`ScoringConfig`**: Configurable round scoring with seed bonuses (Add, Multiply, or None per round)

### Parallel Processing
Uses `rayon` for scenario generation, population evaluation, and candidate
scanning. Parallelism is kept to **one level** — see `src/score.rs`.

## CLI Arguments Reference

| Flag | Default | Description |
|------|---------|-------------|
| `--ratings` | adjusted | Rating model: adjusted, elo, seed |
| `--source` | torvik | Where game results come from: torvik, ncaa, espn, csv |
| `--season` | auto | Season format: "2024-2025". Follows `--tournament-year`; disagreeing with it is an error |
| `--tournament-year` | auto | Tournament to fill in. Follows `--season` |
| `--bracket-file` | - | Local JSON file with bracket teams |
| `--sample-bracket` | false | Use the 2024 field as a stand-in before the bracket is published |
| `--generations` | 200 | Genetic algorithm generations |
| `--batch-size` | 1000 | Monte Carlo simulations per scoring (legacy mode) |
| `--portfolio` | - | Number of brackets to generate |
| `--portfolio-strategy` | exact-basis | Strategy: exact-basis, ga-whole, ga-sequential, annealing, champion, diverse |
| `--objective` | first-place | What to maximize: first-place (exact-basis only), best-ball. The other strategies default to best-ball and reject first-place |
| `--pool-entries` | 100 | Total entries in your pool, including yours |
| `--field-replicates` | 4 | Fields of opponents each simulated tournament is played against |
| `--fetch-picks` | - | Stop if ESPN has no pick rates for this year, instead of guessing at the public |
| `--pick-popularity` | - | JSON file of public pick rates |
| `--chalk-tilt` | 1.6 | Favourite bias of the fallback public model |
| `--diversity-weight` | 5.0 | Weight for bracket diversity (legacy strategies) |
| `--lock-team` | - | Lock team to round (repeatable) |
| `--score-r1` through `--score-r6` | 1,2,4,8,16,32 | Points per round |
| `--seed-r1` through `--seed-r6` | add/multiply | Seed scoring mode per round |
| `--config` | - | Path to YAML configuration file |
| `--generate-config` | - | Print sample config.yaml and exit |
| `--optimization-mode` | exact | Single bracket mode: exact, ga, hybrid, legacy |
| `--allow-partial-data` | false | Proceed despite missing/incomplete game data |
| `--population-size` | - | Override GA population size |
| `--pool-size` | 60000 / 10000 | Simulated tournaments: exact-basis / everything else |
| `--smart-mutation` | - | Override smart mutation setting |
| `-v, --verbose` | false | Verbose output during optimization |

## Configuration File

Settings can be configured via `config.yaml` (auto-loaded if present):

```yaml
scoring:
  round_scores: [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
  seed_scoring: ["add", "add", "add", "multiply", "multiply", "multiply"]

ga:
  population_size: 100
  generations: 200
  mutation_rate: 0.15
  crossover_rate: 0.7
  elitism_count: 5
  tournament_size: 3
  smart_mutation: true
  smart_mutation_rate: 0.8

simulation:
  # pool_size: 60000   # unset, exact-basis uses 60000 and the heuristics 10000

portfolio:
  num_brackets: 5
```

The committed `config.yaml` loads on every run from the repository, so a value
written there overrides the default everywhere. A test keeps it, and the
generated sample, equal to the defaults.

Generate a sample config: `cargo run -- --generate-config > config.yaml`

## Genetic Algorithm (New)

The GA implementation (`src/ga.rs`) provides:

- **SimulationPool**: Pre-generates N random brackets for consistent scoring. Avoids regenerating random brackets each evaluation.
- **Best-Ball Scoring**: Portfolio fitness = average of max(scores) across simulations. Only one bracket needs to score well per simulation.
- **Smart Mutation**: Instead of random bit flips, picks a team and round, forces that team to advance to that round. Changes propagate to earlier rounds.
- **Sequential Portfolio Optimization**: Optimizes bracket 1, freezes it. Optimizes bracket 2 for marginal contribution to portfolio, freezes. Repeat.

Key commands:
```bash
# Single bracket with GA (default)
cargo run --release

# Portfolio with GA and best-ball scoring
cargo run --release -- --portfolio 5 --portfolio-strategy ga-whole -v

# Hybrid SA+GA for single bracket
cargo run --release -- --optimization-mode hybrid -v

# Use legacy hill-climbing
cargo run --release -- --optimization-mode legacy
```

## Exact Single-Bracket Solver (`src/exact.rs`)

Expected score is `SUM over games of points(round, seed of pick) * P(pick wins that game)`.
The advancement probabilities (`src/advancement.rs`) depend only on the rating
model, so the objective is linear and the only coupling between games is
structural. That makes it a DP over the bracket tree:

```text
best[game][team] = points(round, seed) * P(team wins game)
                 + best[child containing team][team]
                 + MAX over u of best[other child][u]
```

64 teams over 6 rounds. Provably optimal, deterministic, ~3 ms including data
loading — against ~11 s and a different champion each run for the GA.

`--lock-team` drops into the same recurrence: forcing a team to win a game just
removes every other team from that game's candidate set. Conflicting locks are
detected before any work happens.

The heuristic modes print their gap to the exact optimum, which is what makes
their output interpretable.

## Bracket Structure (`src/tree.rs`)

The flat 63-game layout lives in one place. Within a region the eight round-1
games are in **seed order** (`1v16, 2v15, 3v14, ...`), which is not tree order —
the `1v16` winner plays the `8v9` winner. `CHILDREN`, `PARENT`, and `ROUND_OF`
encode this; nothing else should re-derive it.

## Compact Representation (`src/picks.rs`)

`Bracket` carries three `Arc<Team>` handles and a probability triple per game —
189 atomic refcount bumps and two allocations per construction. That is right
for printing a result and wrong for an inner loop that builds millions of
candidates.

`Picks` is 72 bytes of `Copy` data: the 63 game winners and the 63-bit encoding,
kept in step by construction. Every optimizer works on `Picks`;
`Bracket::from_picks` materialises the display form once, at the end.

`Picks::force_to_round` walks only the twelve games a move can reach (the team's
path up, then the ancestors above it) rather than re-decoding all 63.

## Scoring (`src/score.rs`)

A `ScenarioPool` is a flat `Vec<u8>`, 64 bytes of winner indices per scenario.
Storing sampled tournaments as `Bracket`s instead cost ~75 MB and two million
atomics for a 10,000-scenario pool.

The kernel is branchless. Spelled `if winners match { acc += points }`, LLVM
emits a branch per game, and a pick matching a sampled tournament is close to a
coin flip — sixty mispredictions per scenario, which was most of the cost. The
SSE2 path compares sixteen games at once and masks the payouts; there is a
branchless scalar fallback for other architectures. `cargo test` checks the
kernel against the original `FastBracket::score_against` pick for pick.

Rules for anything touching this file:

- **Parallelism is one level.** Score a population across threads with the
  scenario loop serial inside, or score one candidate across threads — never
  both. Nested rayon was a quarter of total run time in the callgrind profile.
- **Per-scenario scores are `f32`, means are `f64`.** A row score is a sum of at
  most 63 table entries and is exact in `f32` for integer scoring rules;
  accumulating 100,000 of them is not.
- **Reduction order is fixed**, so results are reproducible run to run.

## Portfolio Optimization (`src/optimize.rs`)

Best-ball payout `E_s[max_i score(b_i, s)]` has a maximum inside an expectation:
no closed form, and none of the linearity the single-bracket DP exploits.
Finishing first is a threshold on top of that. Three structural facts do most of
the work anyway.

**Conditional optimality.** The reason to enter a second bracket is to cover an
outcome the first one misses, and the best cover for "team X wins it all" is the
exact optimum given that lock. Sweeping 64 teams by 6 depths is 384 solves —
milliseconds — and gives a basis of a few hundred brackets, each optimal for the
bet it represents.

**Separability under freezing.** With every entry but one fixed, their
per-scenario best is a constant vector, so evaluating a replacement costs one
bracket's scoring rather than the portfolio's. That makes an exhaustive
coordinate sweep affordable, and every accepted swap raises the objective by
construction, so it converges.

**A weighted average score is still linear.** Those neighbourhoods change one
team's path at a time. `Objective::proposals` changes all 63 games at once: it
weights the scenarios by how much this entry could change the result
(`Competition::leverage`), and `exact::solve_for` returns the best bracket for
exactly those scenarios. Under best-ball the weights are 1 where the entry is the
portfolio's best and 0 elsewhere, and the proposal provably never scores worse
than the entry. For first place it is a heuristic at several widths, scored like
any other candidate.

This is a strong local optimum, not the global one — nothing tractable gives the
global optimum here. It is deterministic, and beats the GAs on held-out score at
every portfolio size.

`evaluate` re-scores a finished portfolio on a pool, and for first place on
opponents, that it was not built on. Report that: some of any in-sample gain is
fitting the sample. `bench contrarian` and `bench sweep` do.

What was tried on 3 entries in a 100-person pool, held out over several seeds,
so that it does not get re-proposed. The search before this one won 12.5% of the
time, this one wins 12.9%, and the most expensive search tried won 13.0%.

- **Evolution and policy search** (the cross-entropy method, standing in for RL)
  from scratch: 12.8%. Evolution started from the finished portfolio: no better.
- **An explicit bonus for being different**: nothing at small weights, and a
  large one took the win rate to 8.7%. Difference is what a good portfolio looks
  like, not what makes it good; finishing first already pays nothing for a
  scenario another entry has won.
- **Two-team moves** on top of the solver's proposals: at most 0.02 points for a
  third more time, or 0.05 for four times as much. **Asking the solver to
  improve its own proposal**: nothing.
- **Weighting second and third prizes**: under 1% of the payout.

## Objectives (`Objective` in `src/optimize.rs`)

Two, and the difference is the whole ballgame for a real pool.

- `FirstPlace` — expected share of first place against a sampled public field.
  Right when the pool pays the top finisher, which is most pools, so it is the
  default.
- `BestBall` — expected best-ball score. Right only when the payout is linear
  in points.

Both reduce a portfolio to one number per scenario (its best entry's score) and
differ only in what they do with it, so greedy selection and coordinate ascent
never see the objective — they only ask "value of this candidate against this
baseline". Adding a third objective means adding a variant, not a search.

Ties are what make `FirstPlace` interesting: finishing level with `n` other
entries is worth `1/(n+1)`, so a champion a fifth of the field also picked is
heavily discounted. Dropping the tie term collapses the whole contrarian effect.

Opponents are redrawn every `SCENARIOS_PER_FIELD` scenarios, not fixed for the
run. Neither that nor a bigger pool does much alone — with 3 entries in a
100-person pool, 12.68% held out for 10,000 scenarios and eight fixed fields,
12.74% with redrawing, 12.61% with 60,000 scenarios instead — and 12.88% with
both. The search tunes itself to whichever of the two is in short supply.

## The Opposing Field (`src/field.rs`)

ESPN's Tournament Challenge publishes, per round and per team, the share of
entries picking that team to survive — `fetch_espn` pulls all six rounds and
caches to `data/picks_{year}.json`. First-place runs fetch it unasked; only
`--fetch-picks` makes its absence an error. The year is the season being rated,
`--sample-bracket` included: pairing the 2024 public with another season's
ratings claimed an 81% chance of winning. In 2023, 18.9% of 18.9M entries picked
Alabama to win it all.

Those are **marginals**, not a joint distribution. `sample_entry` reconstructs
one: walking the bracket, an entry advances a team with probability
proportional to its *conditional* advance rate (`reach[r] / reach[r-1]`),
normalized against the opponent it actually faces. A test checks that 20,000
sampled entries reproduce the published marginals to within 0.05.

`chalk` is the no-data fallback. It tilts each *game* probability toward the
favourite and runs the advancement recurrence, rather than tilting marginals
and renormalizing — a favourite's round-1 share clamps at 1.0, the clamped mass
disappears, and the round stops summing to its number of survivors.

**Joining pick data to the field is by `(region, seed)`, not by name.** The pick
source says "FAU", "UConn", "Texas A&M-CC"; the ratings source says "Florida
Atlantic", "Connecticut", "Texas A&M-Corpus Christi" — 11 of 64 mismatched in
2023 and an alias table would rot every year. Instead `resolve_teams` resolves
the names that are unambiguous *within their seed* (only 4-6 candidates), lets
those vote on which source region is which tournament region, and then places
every remaining team exactly. Do not replace this with fuzzy name matching; a
silent wrong match corrupts the opponent model invisibly. Each round's shares
must also add up to its number of survivors: a half-published round would
otherwise read as a public that picks at random.

## Binary Encoding

Each bracket is 63 booleans. A bit is `true` when the numerically lower seed
wins, or — for the cross-region Final Four and final — when the alphabetically
earlier region wins. The definition lives in `TournamentInfo::bit_true_winner`,
and `decode_winners` / `binary_from_winners` are the only encode/decode paths.

A bit's meaning depends on who reaches that game, so flipping an early bit
changes what later bits refer to. `TeamRoundMutator::force_index_to_round` is
the directed alternative: it walks the team's actual path up the parent chain
and sets each bit against the real opponent.

## Team Locks (`LockSet`)

Mutation and crossover rewrite the bit vector, so a lock applied only to a
starting bracket is gone after one generation. `LockSet::repair` is applied to
every candidate the optimizers produce, and `ConstrainedBracketBuilder` verifies
the constraints hold before returning. Every portfolio strategy takes the
`LockSet`; a new one that does not is a flag the user passed and nobody read.

`LockSet::new` sorts the locks shallowest first, and repair depends on it:
forcing a team to a round re-decides the games above from their retained bits,
which can hand a deeper lock's game to someone else.

## Configuration Precedence

Built-in defaults, then `config.yaml`, then CLI flags. The `--score-r*` and
`--seed-r*` flags are `Option`s so "not passed" is distinguishable from "passed
the default", which is what lets the config file's `scoring:` section take
effect.

## Testing

`cargo test`. The suite is property-oriented:

- **Legality**: every bracket from every path — random, decoded, mutated,
  crossed over, constrained, exact — satisfies "the winner of a game played in
  it, and a game's participants are the winners of its two feeding games".
- **Round-trip**: `binary -> winners -> binary` is the identity.
- **Operator postcondition**: after `force_index_to_round(t, n)`, team `t`
  actually wins `n` games, for all 64 teams at all 6 depths.
- **Lock durability**: locks still hold after 200 rounds of mutation.
- **Exhaustive**: with the last two rounds scored at zero the regions decouple,
  so the DP's answer is checked against brute force over all 2^15 outcomes of
  each region.
- **Local optimality**: no single bit flip and no forced team-round move beats
  the exact solution.
- **Calibration**: the exact expected value agrees with a 40,000-trial Monte
  Carlo estimate, and a bracket's mean score over a 200,000-scenario pool agrees
  with its exact expected value.
- **Kernel equivalence**: the SIMD scoring kernel matches the original
  straightforward `f64` scorer on every pair in a sample, and the parallel and
  serial reductions agree to the last bit.
- **Portfolio monotonicity**: more entries never score worse, a one-entry
  portfolio is the exact optimum, the local search never loses ground, no
  replacement on offer improves a finished portfolio, and the result is identical
  across repeated runs.
- **Solver proposals**: the DP matches brute force for arbitrary pick values, a
  best-ball proposal never scores below the entry it would replace, and locks
  hold in every proposal.
- **Win probability**: it stays in `[0, 1]`, rises with entries, sits near a
  coin flip against a single opponent, and optimizing it beats the
  expected-score bracket at actually finishing first.
- **No quiet substitutions**: a similar name never stands in for a school, a
  failed refresh never discards usable games, one source is never served
  another's cache, and a missing bracket is an error. The feed and cache tests
  pass the fetch in as a closure, so none of them needs a network.
- **Opponent field**: sampled public entries are legal brackets and reproduce
  the marginals they were built from; each round's marginals sum to its number
  of survivors and never rise with round.

## Benchmarking

`src/bin/bench.rs` times the hot paths against the shipped 2023 FiveThirtyEight
field. Use the real field, not invented ratings: a wide rating spread makes
every game close to decided, which collapses the search space and flatters any
optimizer — and it hides the branch-misprediction cost that a realistic field
exposes.

Profile with callgrind (`valgrind --tool=callgrind --cache-sim=no`); `perf` is
not available in the container. Set `RAYON_NUM_THREADS=1` so the profile is not
buried in worker-thread spin.

## Data Sources (`api.rs`, `torvik.rs`, `ncaa_bracket.rs`)

Four separate feeds, all free and keyless. Which one supplies game results is
`--source`; the others are used regardless.

**Ratings.** `torvik` is the default because it is one request for the whole
season instead of 158. A day-by-day source fails a season on any one bad day,
and there is no partial credit: `--allow-partial-data` exists precisely because
a season missing days produces ratings that look normal and are wrong. Torvik
also marks neutral-site games, which the NCAA scoreboard does not (ESPN's does).

**Only Division I games.** The two scoreboards list games against Division II and
III schools and Torvik's log does not; every rating constant was measured on
Torvik. `division_one_only` in `api.rs` drops them on the way out of the cache.
Who is in Division I is `team_ids.csv`, plus any school that plays a full schedule
and hosts a quarter of it — the table is one season's list, and without that rule
a school that has since joined or left would lose all its games.

The game log is two rows per game, one from each team's point of view. Home
rows carry the whole game and away rows are dropped; neutral games have two `N`
rows and are deduplicated on the matchup. The winner's score is written first
regardless of which team the row is about.

**The preseason AP poll** (`poll.rs`), from `sports.core.api.espn.com`. Optional:
without it the ratings are 0.003 of log loss worse and the run says so.

**The field.** `ncaa-api.henrygd.me/brackets/basketball-men/d1/{year}` is the
NCAA's own bracket: seeds, region names, and — read off the regional finals'
`victorBracketPositionId` — which regions meet in which semifinal. That pairing
rotates every year (2026 was East/South and West/Midwest, not the alphabetical
East/West and South/Midwest) and it decides which teams can ever play, so it is
read rather than assumed. `TournamentInfo::from_teams_with_layout` takes it.

**The public.** ESPN's Tournament Challenge (`gambit-api.fantasy.espn.com`)
still serves pick rates for `--fetch-picks`. That host answers normally; it is
`site.api.espn.com`, the scoreboard, that returns `403` to cloud and datacenter
IPs. A non-2xx response is reported as the status it was, and a source that
refuses the first eight days in a row is abandoned rather than walked for all
158.

**The opening round.** Four games through 2026, twelve from 2027, played on the
Tuesday and Wednesday after Selection Sunday. `ncaa_bracket.rs` reads which slot
each one feeds from `victorBracketPositionId`; until it is played the slot is a
`BracketTeam` with two `contenders`. `ProbabilityCache::new` is the only place
that uncertainty enters: a matchup is the average over who might be in it,
weighted by the contenders' own win probability. The approximation is that a
slot's games are treated as independent, when a win is evidence that the better
school got through. A test bounds the error against the exact mixture at 0.01
for schools six points apart, wider than any 2026 pair.

## Matching Schools Across Feeds (`team_ids.rs`)

Ratings and the bracket come from different feeds that spell schools
differently, and joining them on name similarity fails silently: "South Florida"
contains "Florida", so in 2026 an 11-seed was given Florida's rating and came
out as champion. The join is on the NCAA's slug. The bracket and the NCAA
scoreboard carry it; `team_ids.csv` maps ESPN's ids and BartTorvik's names onto
it. A school missing from the table is matched on its exact name or rated from
its seed, out loud. `names::resolve_exact` is the rule everywhere, including
`--lock-team`; the looser `names::resolve` is only for `field.rs`, where stray
matches are outvoted.

The table was derived by pairing the feeds' games on date and score, not typed.
When a school joins Division I, add its row the same way.

## Team Ratings (`ratings.rs`)

`ProbabilityCache` turns one number per team into all 2,016 matchup
probabilities, so that number is what every optimizer is downstream of. The
default model fits it by ridge least squares over the season game log:

```text
margin(game) = rating[home] - rating[away] + home_edge * (not neutral)
```

Ratings are in **points of scoring margin against an average D-I team**. The
design matrix is never formed — each game touches exactly three columns, so
accumulating the normal equations is O(games) — and one Cholesky over the
resulting ~366x366 system takes ~11 ms for a full season (`bench ratings`). That
is once per invocation, before any optimization; nothing about the hot path
changes.

Why not Elo: Elo learns strength of schedule transitively, one game at a time,
and with ~360 teams playing ~30 games each on near-disjoint schedules it never
finishes propagating. Measured over nine seasons and 600 tournament games, Elo
scores 0.608 log loss against 0.544 for the least-squares fit — and 0.573 for
the seed numbers alone, which is to say Elo loses to the selection committee.
The full comparison is `docs/WIN_PROBABILITY_METHODS.md`; the harness that
produced it is `analysis/win-probability/`.

Three things in here are load-bearing and were measured, not guessed:

- **`POINTS_PER_LOGIT = 7.109`.** The link, fitted with the calibration held out
  a season at a time. `RATING_538_PER_POINT` is derived from it so that the
  existing `10^(-diff * 30.464/400)` in `ProbabilityCache` reproduces the fitted
  logistic exactly — which is why adopting this model changed no code in the
  scoring path.
- **The home term is fitted, not assumed.** Nine seasons put it between 2.44 and
  3.54 points, mean 3.09. `HOME_ADVANTAGE = 100.0` on the Elo path is 4.09
  points, about 30% hot. A fitted edge far from 3.09 means the feed's site flags
  are wrong — the NCAA scoreboard does not mark neutral-site games at all — and
  the run says so.
- **`RIDGE_LAMBDA = 1.0`.** Flat between 0.5 and 2; above 8 it starts to hurt,
  and at 32 the fit is worse than Elo, because over-shrinking compresses exactly
  the strong teams a tournament field is made of.

**The preseason AP poll is added on top of the fit**, 0.07 points per place
(`POLL_POINTS_PER_SPOT`): held-out log loss 0.5563 to 0.5530 over 1,066
tournament games, interval 0.0005 to 0.0060. It must be the preseason poll — the
latest one restates the results the ratings already have and gained nothing — and
it is added after the fit, not used as a prior, which the games would wash out.
`analysis/win-probability/espn_backtest.py` reproduces this, and re-checks the
constants above on seven tournaments that did not choose them.

`SEED_POINTS` is the fallback: 16 numbers fitted to the same 600 tournament games
and projected onto the monotone cone, because the unconstrained fit rates 9-seeds
above 8-seeds on 600 games of noise. It engages automatically, with a loud
banner, whenever the chosen model cannot be produced. `MAX_SEED_FALLBACKS` in
`main.rs` caps how many *individual* teams may fall back for an unresolvable
name — a handful is a spelling, a field full of them is two feeds that disagree
systematically, and rating a whole tournament off seeds while claiming to have
used a season of games is exactly the quiet wrongness this codebase refuses.

Things that were tested and rejected, so they do not get re-proposed: an
offence/defence split per possession (+0.0008, and it would tie the model to one
feed's extra columns), recency weighting (slightly negative), blowout capping
(+0.0004), seed as an extra feature on top of the ratings (actively harmful),
ensembling (never beat its best component), last season's ratings as a prior
(-0.0011, interval touching zero), a bonus for winning, shrinking toward
conference averages, pace- or consistency-dependent variance, and LightGBM on nineteen features
(+0.003 on tournament games with an interval straddling zero, and *worse* on the
32,571-game late-season sample).

## Rating Scales (`elo.rs`)

`to_538_scale` converts Elo to the 538 scale `ProbabilityCache` expects. The two
are the same logistic curve at different widths — one 538 point is 30.464 Elo
points — so the conversion is linear and preserves every win probability. It
must not clamp: an earlier version mapped 1200-1800 onto 60-100 and clamped, and
a full season's ratings run past 2000, so the entire tournament field converted
to exactly 100.0. Every game became a coin flip, and since the default scoring
multiplies by seed, the "optimal" bracket became whichever one had the highest
seeds in it — a 16 over a 1, and no 1-seed in the Final Four.

## Data Caching

API responses are cached in `./data/` directory:
- `games_{source}_{season}.json`: Season game results, one file per source so
  that no source is served another's games. Refreshed after 6 hours; if that
  fails, a copy up to 7 days old is used with a warning, because the only other
  fallback is seeds. A copy written after the season ended is never refetched.
- `bracket_{year}.json`: Tournament field, including the Final Four pairing and
  any undecided slots. Used without asking only when all 64 slots are settled
  and every team has an NCAA id; otherwise refetched, and kept in case that
  fails.
- `poll_{year}.json`: Preseason AP poll. Never refetched; it cannot change.
- `picks_{year}.json`: ESPN public pick rates (see `src/field.rs`). Kept for good
  once ESPN says entries have closed; until then refetched on every run, with the
  cached copy used if that fails
