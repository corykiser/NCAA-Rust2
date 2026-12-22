mod advancement;
mod anneal;
mod api;
mod bracket;
mod config;
mod elo;
mod exact;
mod field;
mod ga;
mod game_result;
mod ingest;
mod ncaa_bracket;
mod names;
mod optimize;
mod picks;
mod poll;
mod pool;
mod portfolio;
mod ratings;
mod score;
mod team_ids;
mod torvik;
mod tree;

use bracket::{ScoringConfig, SeedScoring};
use clap::{Parser, ValueEnum};
use config::Config;
use ga::{
    GeneticAlgorithm, HybridOptimizer, LockSet, MonteCarloScenarios, SequentialPortfolioOptimizer,
    WholePortfolioGA,
};
use field::PickPopularity;
use portfolio::{AdvancementRound, BracketConstraint, BracketPortfolio, ConstrainedBracketBuilder};
use std::process::ExitCode;

#[derive(Debug, Clone, ValueEnum)]
enum DataSourceArg {
    /// BartTorvik season game log — one request, free, no key (default)
    Torvik,
    /// NCAA API (henrygd) scoreboard, fetched day by day
    Ncaa,
    /// ESPN API scoreboard, fetched day by day
    Espn,
    /// Frozen FiveThirtyEight CSV — 2023 only; 538 shut down in 2025
    Csv,
}

#[derive(Debug, Clone, Copy, PartialEq, ValueEnum)]
enum RatingModel {
    /// Opponent-adjusted least squares over the season game log (default).
    /// 0.544 log loss on nine seasons of tournament games.
    Adjusted,
    /// ELO, kept so the two can be raced on the same field. 0.608.
    Elo,
    /// Seed alone — needs no game data at all. 0.562. The backup.
    Seed,
}

#[derive(Debug, Clone, ValueEnum)]
enum PortfolioStrategy {
    /// Greedy selection over exactly-optimal conditional brackets, then
    /// coordinate-ascent polish. Deterministic, strongest, and the only one
    /// that can aim to finish first.
    ExactBasis,
    /// Each bracket bets on a different championship winner (legacy)
    Champion,
    /// Greedily maximize EV while penalizing similarity (legacy)
    Diverse,
    /// Evolve whole portfolio at once using SA, fitness = best-ball score
    Annealing,
    /// Evolve whole portfolio at once using GA, fitness = best-ball score
    GaWhole,
    /// Sequential: optimize bracket 1, freeze, optimize bracket 2 for marginal contribution, etc.
    GaSequential,
}

#[derive(Debug, Clone, Copy, PartialEq, ValueEnum)]
enum ObjectiveArg {
    /// P(one of my entries finishes first) against the rest of the pool
    FirstPlace,
    /// Expected best-ball score — right when the payout is linear in points
    BestBall,
}

#[derive(Debug, Clone, ValueEnum)]
enum OptimizationMode {
    /// Exact dynamic-programming solve — provably optimal expected value
    Exact,
    /// Legacy hill-climbing optimization
    Legacy,
    /// Population-based Genetic Algorithm
    Ga,
    /// Hybrid Simulated Annealing + GA
    Hybrid,
}

#[derive(Parser, Debug)]
#[command(name = "ncaa-bracket-optimizer")]
#[command(author = "NCAA Bracket Optimizer")]
#[command(version = "1.0")]
#[command(about = "Optimizes March Madness brackets using ELO ratings and genetic algorithms")]
struct Args {
    /// Data source for team ratings
    #[arg(short, long, value_enum, default_value = "torvik")]
    source: DataSourceArg,

    /// Season to rate teams on (e.g., 2024-2025). Defaults to the season of
    /// --tournament-year, or the current one
    #[arg(long)]
    season: Option<String>,

    /// Tournament to fill in (e.g., 2024 for March Madness 2024). Defaults to
    /// the one that ends the season
    #[arg(short, long)]
    tournament_year: Option<i32>,

    /// Path to bracket JSON file with teams, seeds, and regions
    /// Alternative to fetching from API
    #[arg(long)]
    bracket_file: Option<String>,

    /// Use the 2024 field as a stand-in, to try the tool out before this year's
    /// bracket is announced
    #[arg(long, conflicts_with_all = ["bracket_file", "tournament_year"])]
    sample_bracket: bool,

    /// Path to the frozen FiveThirtyEight CSV (only used with --source csv)
    #[arg(long, default_value = BUNDLED_CSV)]
    csv_path: String,

    /// Cache directory for API data
    #[arg(long, default_value = "./data")]
    cache_dir: String,

    /// Number of generations for genetic algorithm
    #[arg(short, long, default_value = "200")]
    generations: u32,

    /// Batch size for scoring simulations
    #[arg(short, long, default_value = "1000")]
    batch_size: i32,

    /// Which model turns game results into team ratings
    #[arg(long, value_enum, default_value = "adjusted")]
    ratings: RatingModel,

    /// Show top N teams by rating
    #[arg(long, default_value = "25")]
    show_top: usize,

    /// Only calculate and show ratings (skip bracket optimization)
    #[arg(long, alias = "ratings-only", default_value = "false")]
    elo_only: bool,

    /// Generate a portfolio of N diverse brackets instead of a single optimized bracket
    #[arg(long)]
    portfolio: Option<usize>,

    /// Diversity weight for portfolio generation (higher = more diverse brackets)
    #[arg(long, default_value = "5.0")]
    diversity_weight: f64,

    /// Strategy for portfolio generation
    #[arg(long, value_enum, default_value = "exact-basis")]
    portfolio_strategy: PortfolioStrategy,

    /// What the portfolio search maximizes. Defaults to first-place for the
    /// exact-basis strategy; the others only do best-ball
    #[arg(long, value_enum)]
    objective: Option<ObjectiveArg>,

    /// Total entries in your pool, including yours. Sets how much competition
    /// `--objective first-place` optimizes against.
    #[arg(long, default_value = "100")]
    pool_entries: usize,

    /// Fields of opponents to play each simulated tournament against. New ones
    /// are drawn throughout the simulation whatever this is
    #[arg(long, default_value = "4")]
    field_replicates: usize,

    /// JSON file of public pick rates (see --fetch-picks)
    #[arg(long)]
    pick_popularity: Option<String>,

    /// Stop unless ESPN's published pick rates for this tournament year can be
    /// had. They are fetched anyway when optimizing for first place, with
    /// --chalk-tilt standing in if they are not available
    #[arg(long)]
    fetch_picks: Option<i32>,

    /// Fallback bias toward favourites when no pick data is available.
    /// 1.0 is the rating model itself; above that is a chalkier public.
    #[arg(long, default_value = "1.6")]
    chalk_tilt: f64,

    /// Number of steps for annealing strategy
    #[arg(long, default_value = "10000")]
    anneal_steps: usize,

    /// Lock a specific team to reach a round (format: "TeamName:FinalFour")
    /// Can be specified multiple times
    #[arg(long)]
    lock_team: Vec<String>,

    // ===== NEW GA OPTIONS =====

    /// Path to YAML configuration file
    #[arg(long)]
    config: Option<String>,

    /// Generate a sample configuration file and exit
    #[arg(long)]
    generate_config: bool,

    /// Optimization mode for single bracket
    #[arg(long, value_enum, default_value = "exact")]
    optimization_mode: OptimizationMode,

    /// Continue even when game data is missing or incomplete.
    /// Without this, an empty or partial season is a hard error rather than a
    /// run against uniform 1500 ratings that looks the same as a real one.
    #[arg(long, default_value = "false")]
    allow_partial_data: bool,

    /// GA population size (overrides config)
    #[arg(long)]
    population_size: Option<usize>,

    /// Simulated tournaments to score against (overrides config)
    /// [default: 60000 for exact-basis, 10000 otherwise]
    #[arg(long)]
    pool_size: Option<usize>,

    /// Enable smart mutation (team/round based)
    #[arg(long)]
    smart_mutation: Option<bool>,

    /// Verbose output during optimization
    #[arg(short, long)]
    verbose: bool,

    // Scoring Configuration
    //
    // These override the `scoring:` section of the config file, which in turn
    // overrides the built-in defaults. They are Options so that "not passed"
    // is distinguishable from "passed the default value" — otherwise a config
    // file's scoring section can never take effect.

    /// Points for Round 1 [default: 1]
    #[arg(long)]
    score_r1: Option<f64>,
    /// Points for Round 2 [default: 2]
    #[arg(long)]
    score_r2: Option<f64>,
    /// Points for Round 3 / Sweet 16 [default: 4]
    #[arg(long)]
    score_r3: Option<f64>,
    /// Points for Round 4 / Elite 8 [default: 8]
    #[arg(long)]
    score_r4: Option<f64>,
    /// Points for Round 5 / Final Four [default: 16]
    #[arg(long)]
    score_r5: Option<f64>,
    /// Points for Round 6 / Championship [default: 32]
    #[arg(long)]
    score_r6: Option<f64>,

    /// Seed scoring mode for R1: add, multiply, or none [default: add]
    #[arg(long)]
    seed_r1: Option<String>,
    /// Seed scoring mode for R2 [default: add]
    #[arg(long)]
    seed_r2: Option<String>,
    /// Seed scoring mode for R3 [default: add]
    #[arg(long)]
    seed_r3: Option<String>,
    /// Seed scoring mode for R4 [default: multiply]
    #[arg(long)]
    seed_r4: Option<String>,
    /// Seed scoring mode for R5 [default: multiply]
    #[arg(long)]
    seed_r5: Option<String>,
    /// Seed scoring mode for R6 [default: multiply]
    #[arg(long)]
    seed_r6: Option<String>,
}

fn parse_seed_mode(s: &str) -> Result<SeedScoring, String> {
    match s.to_lowercase().as_str() {
        "add" => Ok(SeedScoring::Add),
        "multiply" | "mult" => Ok(SeedScoring::Multiply),
        "none" | "off" => Ok(SeedScoring::None),
        other => Err(format!(
            "unknown seed scoring mode '{}'. Expected add, multiply, or none",
            other
        )),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("\nError: {}", message);
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let args = Args::parse();

    if args.generate_config {
        println!("{}", config::generate_sample_config());
        println!("\n# Save this to config.yaml and customize as needed");
        return Ok(());
    }

    println!("NCAA Bracket Optimizer");
    println!("======================");
    println!();

    let mut app_config = Config::load_or_default(args.config.as_deref());
    if let Some(pop_size) = args.population_size {
        app_config.ga.population_size = pop_size;
    }
    if let Some(pool_size) = args.pool_size {
        app_config.simulation.pool_size = Some(pool_size);
    }
    app_config.ga.generations = args.generations as usize;

    let (season, year) = season_from_args(&args)?;
    let objective = objective_from_args(&args)?;
    let scoring_config = scoring_from_args(&args, &app_config)?;
    print_scoring(&scoring_config);

    let tournamentinfo = match load_tournament(&args, &season, year)? {
        Some(t) => t,
        None => return Ok(()), // --elo-only
    };

    let constraints = parse_lock_constraints(&args.lock_team)?;

    // Resolve constraints once, up front. A misspelled or ambiguous team name
    // and a pair of locks that cannot both hold are both errors here rather
    // than surprises after an optimization run.
    let mut builder = ConstrainedBracketBuilder::new(&tournamentinfo, &scoring_config);
    for constraint in &constraints {
        builder = builder.with_constraint(constraint.clone());
        println!(
            "Locking {} to reach {:?}",
            constraint.team_name, constraint.must_reach
        );
    }
    let locks = builder.locks()?;
    if !constraints.is_empty() {
        println!();
    }

    if let Some(num_brackets) = args.portfolio {
        run_portfolio_mode(
            &tournamentinfo,
            year,
            num_brackets,
            objective,
            args.diversity_weight,
            &args.portfolio_strategy,
            &locks,
            args.generations,
            args.anneal_steps,
            &scoring_config,
            &app_config,
            &args,
            args.verbose,
        )?;
    } else {
        match args.optimization_mode {
            OptimizationMode::Exact => {
                run_exact_optimization(&tournamentinfo, &locks, &scoring_config)?
            }
            OptimizationMode::Legacy => run_legacy_optimization(
                &tournamentinfo,
                &locks,
                args.generations,
                args.batch_size,
                &scoring_config,
            ),
            OptimizationMode::Ga => {
                run_ga_optimization(&tournamentinfo, &app_config, &scoring_config, &locks, args.verbose)
            }
            OptimizationMode::Hybrid => run_hybrid_optimization(
                &tournamentinfo,
                &app_config,
                &scoring_config,
                &locks,
                args.verbose,
            ),
        }
    }

    Ok(())
}

/// Resolve scoring from built-in defaults, then the config file, then the CLI.
///
/// There used to be two of these live at once: `main` built one from the CLI
/// flags while the sequential-portfolio and hybrid optimizers built their own
/// from the YAML file. `--score-r6 100` therefore changed the answer in some
/// modes and was silently ignored in others.
fn scoring_from_args(args: &Args, app_config: &Config) -> Result<ScoringConfig, String> {
    let base = app_config
        .to_scoring_config()
        .map_err(|e| format!("invalid scoring in config file: {}", e))?;

    let cli_scores = [
        args.score_r1,
        args.score_r2,
        args.score_r3,
        args.score_r4,
        args.score_r5,
        args.score_r6,
    ];
    let cli_modes = [
        &args.seed_r1,
        &args.seed_r2,
        &args.seed_r3,
        &args.seed_r4,
        &args.seed_r5,
        &args.seed_r6,
    ];

    let mut resolved = base;
    for round in 0..6 {
        if let Some(points) = cli_scores[round] {
            resolved.round_scores[round] = points;
        }
        if let Some(mode) = cli_modes[round] {
            resolved.round_seed_scoring[round] = parse_seed_mode(mode)?;
        }
    }

    for (round, points) in resolved.round_scores.iter().enumerate() {
        if !points.is_finite() || *points < 0.0 {
            return Err(format!(
                "round {} score must be a non-negative number, got {}",
                round + 1,
                points
            ));
        }
    }

    Ok(resolved)
}

fn print_scoring(scoring_config: &ScoringConfig) {
    println!("Scoring Configuration:");
    for round in 0..6 {
        println!(
            "  R{}: {} ({:?})",
            round + 1,
            scoring_config.round_scores[round],
            scoring_config.round_seed_scoring[round]
        );
    }
    println!();
}

/// Load the tournament field, or `None` if `--elo-only` handled the run.
fn load_tournament(
    args: &Args,
    season: &str,
    year: i32,
) -> Result<Option<ingest::TournamentInfo>, String> {
    match args.source {
        DataSourceArg::Csv => {
            println!("Loading data from CSV file: {}", args.csv_path);
            println!(
                "Note: FiveThirtyEight shut down in 2025 and this file is a \
                 frozen 2023 snapshot. It is here for tests and benchmarks, \
                 not for picking a 2027 bracket."
            );
            Ok(Some(ingest::TournamentInfo::initialize(&args.csv_path)?))
        }
        DataSourceArg::Espn | DataSourceArg::Ncaa | DataSourceArg::Torvik => {
            let source = match args.source {
                DataSourceArg::Espn => api::DataSource::ESPN,
                DataSourceArg::Ncaa => api::DataSource::NCAA,
                DataSourceArg::Torvik => api::DataSource::Torvik,
                DataSourceArg::Csv => unreachable!(),
            };

            println!("Source: {:?}", source);
            println!("Season: {}", season);
            println!();

            let client = api::ApiClient::new(source, &args.cache_dir, args.allow_partial_data);
            // The bracket comes first: without one there is nothing to rate
            // teams for, and a day-by-day source takes minutes to say so.
            let field = if args.elo_only {
                None
            } else {
                Some(load_bracket_teams(args, year, |year| {
                    client.fetch_tournament_bracket(year)
                })?)
            };
            let fitted = fit_ratings(args, season, &client)?;
            fitted.print_top_teams(args.show_top);

            let Some(field) = field else {
                println!();
                println!("Ratings-only mode: Skipping bracket optimization.");
                return Ok(None);
            };
            announce_undecided(&field);
            if args.ratings != RatingModel::Seed && tournament_is_over(year) {
                println!();
                println!(
                    "NOTE: the {} tournament has been played, and its games are part of the \n\
                     \x20     season these ratings come from. The bracket below has seen the \n\
                     \x20     results; it is not what you would have been given beforehand.",
                    year
                );
            }

            let rated = ingest::TournamentInfo::from_rating_source_with_layout(
                &fitted.source(),
                field.teams,
                &field.region_layout,
                MAX_SEED_FALLBACKS,
            )?;

            if !rated.fell_back.is_empty() {
                println!();
                println!(
                    "WARNING: {} team(s) had no rating and were rated from their seed:",
                    rated.fell_back.len()
                );
                for line in &rated.fell_back {
                    println!("{}", line);
                }
                println!(
                    "  A seed-only rating is a real model (0.562 tournament log loss), \n\
                     but it knows nothing about this season. Check the spelling if this \n\
                     is a team you care about."
                );
            }

            Ok(Some(rated.info))
        }
    }
}

/// How many individual teams may be rated from their seed before the field is
/// treated as a systematic name-resolution failure rather than a few spellings.
const MAX_SEED_FALLBACKS: usize = 4;

/// A fitted rating model, owned so `RatingSource` can borrow from it.
enum FittedRatings {
    Adjusted(ratings::RidgeRatings),
    Elo(elo::EloSystem),
    /// The backup: no game data needed, or none that could be had.
    Seed,
}

impl FittedRatings {
    fn source(&self) -> ingest::RatingSource<'_> {
        match self {
            FittedRatings::Adjusted(r) => ingest::RatingSource::Adjusted(r),
            FittedRatings::Elo(e) => ingest::RatingSource::Elo(e),
            FittedRatings::Seed => ingest::RatingSource::Seed,
        }
    }

    fn print_top_teams(&self, n: usize) {
        match self {
            FittedRatings::Adjusted(r) => r.print_top_teams(n),
            FittedRatings::Elo(e) => e.print_top_teams(n),
            FittedRatings::Seed => {
                println!("\nRatings come from seed alone; there is nothing to rank.");
            }
        }
    }
}

/// Print the banner that says the backup engaged.
///
/// Loud on purpose. Falling back to seeds is a legitimate answer to a dead feed
/// and a bad thing to discover after entering a pool, so it is never silent.
fn announce_fallback(why: &str) {
    println!();
    println!("{}", "!".repeat(72));
    println!("FALLING BACK TO SEED-ONLY RATINGS");
    println!("  {}", why);
    println!(
        "  Seed-only scores 0.562 log loss on nine seasons of tournament games,\n\
         \x20 against 0.544 for the adjusted fit. The bracket below is worth\n\
         \x20 entering; it just knows nothing about how this season went."
    );
    println!("{}", "!".repeat(72));
}

/// Work the preseason AP poll into fitted ratings, or say why it is not there.
///
/// Going without costs 0.003 of log loss. That is worth a line, not a refusal,
/// and nowhere near a reason to give up the ratings and fall back to seeds.
fn add_preseason_poll(fit: &mut ratings::RidgeRatings, season: &str, client: &api::ApiClient) {
    let poll = season
        .rsplit('-')
        .next()
        .and_then(|year| year.parse().ok())
        .ok_or_else(|| format!("cannot read a year from season '{}'", season))
        .and_then(|year| client.preseason_poll(year));
    match poll {
        Ok(poll) => {
            let credited = fit.add_preseason_poll(&poll);
            println!(
                "  preseason AP poll: {} ranked teams, worth up to {:+.2} points",
                credited,
                ratings::POLL_POINTS_PER_SPOT * f64::from(poll::POLL_SPOTS)
            );
            if credited < poll.ranked.len() {
                println!(
                    "  NOTE: {} ranked team(s) have no games in this log and got no credit.",
                    poll.ranked.len() - credited
                );
            }
        }
        Err(e) => println!(
            "  NOTE: no preseason AP poll, so these ratings are from games alone, \n\
             \x20       which is slightly less accurate. {}",
            e
        ),
    }
}

/// Fit whichever rating model was asked for, falling back to seeds if it cannot
/// be produced.
fn fit_ratings(
    args: &Args,
    season: &str,
    client: &api::ApiClient,
) -> Result<FittedRatings, String> {
    // Seeds need no game log at all, which is the whole point of the mode: it is
    // the one that still works when every free feed is down.
    if args.ratings == RatingModel::Seed {
        println!("Ratings: seed only — no game data required.");
        return Ok(FittedRatings::Seed);
    }

    println!("Fetching game data...");
    // A failed fetch used to fall back to an empty game list, which left every
    // team at the default 1500 rating. Every matchup then became a coin flip and
    // the optimizer produced confident-looking output from pure noise,
    // indistinguishable from a real run. Seeds are the honest answer instead.
    let mut games = match client.fetch_season(season) {
        Ok(games) => games,
        Err(e) => {
            announce_fallback(&format!(
                "could not fetch game data: {}\n  \
                 Retry, or try another free source: `--source torvik`, `--source ncaa`.",
                e
            ));
            return Ok(FittedRatings::Seed);
        }
    };

    if games.iter().filter(|g| g.is_completed).count() == 0 && !args.allow_partial_data {
        announce_fallback(&format!(
            "no completed games found for season {}. Check the season string.",
            season
        ));
        return Ok(FittedRatings::Seed);
    }

    println!();
    match args.ratings {
        RatingModel::Adjusted => {
            println!(
                "Fitting opponent-adjusted ratings from {} games...",
                games.len()
            );
            match ratings::fit(&games, ratings::RIDGE_LAMBDA) {
                Ok(mut fit) => {
                    println!(
                        "  {} teams, {} games, home edge {:+.2} points",
                        fit.team_count(),
                        fit.games_used,
                        fit.home_edge
                    );
                    // Nine seasons put the home edge between 2.4 and 3.6 points.
                    // A fitted edge far outside that says the feed's site flags
                    // are wrong, not that the sport changed — the NCAA
                    // scoreboard does not mark neutral-site games at all, so every
                    // neutral game there is scored as a home game and drags the
                    // estimate down. Worth saying out loud; not worth refusing.
                    if (fit.home_edge - ratings::DEFAULT_HOME_EDGE).abs() > 1.5 {
                        println!(
                            "  NOTE: that is a long way from the {:.2} points nine seasons \n\
                             \x20       of Torvik data give. If this source does not mark \n\
                             \x20       neutral-site games, `--source torvik` does.",
                            ratings::DEFAULT_HOME_EDGE
                        );
                    }
                    add_preseason_poll(&mut fit, season, client);
                    Ok(FittedRatings::Adjusted(fit))
                }
                Err(e) => {
                    announce_fallback(&format!("the rating fit failed: {}", e));
                    Ok(FittedRatings::Seed)
                }
            }
        }
        RatingModel::Elo => {
            println!("Calculating ELO ratings from {} games...", games.len());
            let mut elo_system = elo::EloSystem::new(season.to_string());
            elo_system.process_games(&mut games);
            if elo_system.games_processed == 0 {
                announce_fallback("ELO processed no games.");
                return Ok(FittedRatings::Seed);
            }
            Ok(FittedRatings::Elo(elo_system))
        }
        RatingModel::Seed => unreachable!("handled above"),
    }
}

/// The four regions in the order `TournamentInfo` places them when the real
/// pairing is unknown — a bracket file or the sample field.
fn default_region_layout() -> [String; 4] {
    tree::REGION_ORDER.map(|r| r.to_string())
}

fn load_bracket_teams(
    args: &Args,
    year: i32,
    fetch: impl FnOnce(i32) -> Result<ncaa_bracket::BracketField, String>,
) -> Result<ncaa_bracket::BracketField, String> {
    if args.sample_bracket {
        println!("{}", "!".repeat(72));
        println!("SAMPLE BRACKET: the 2024 field, for trying the tool out.");
        println!("  Do not enter this in a pool; these are not the {} teams.", year);
        println!("{}", "!".repeat(72));
        return Ok(ncaa_bracket::BracketField {
            teams: ingest::TournamentInfo::sample_bracket_teams(),
            region_layout: default_region_layout(),
        });
    }

    if let Some(ref bracket_path) = args.bracket_file {
        println!("Loading bracket from file: {}", bracket_path);
        let file = api::load_bracket_from_file(bracket_path)?;
        if let Some(file_year) = file.tournament_year.filter(|&y| y != year) {
            return Err(format!(
                "{} is the {} bracket, but this run is for {}. Add `--tournament-year {}`.",
                bracket_path, file_year, year, file_year
            ));
        }
        println!("Loaded {} teams from bracket file", file.teams.len());
        return Ok(ncaa_bracket::BracketField {
            teams: file.teams,
            // A hand-written file carries no Final Four pairing, so the regions
            // are paired in the order they are listed.
            region_layout: file.region_layout.unwrap_or_else(default_region_layout),
        });
    }

    // There used to be a third answer here: when the year was only derived from
    // the season, a missing bracket was replaced by the 2024 field after a
    // one-line note, and the run went on to print an "optimal" bracket of teams
    // that were not in the tournament. That is every run before Selection
    // Sunday.
    fetch(year).map_err(|e| {
        format!(
            "no {year} bracket to fill in: {e}\n\n\
             The field is announced on Selection Sunday, in mid-March. Until then:\n  \
             --elo-only               rank this season's teams\n  \
             --tournament-year {last}   run last year's tournament\n  \
             --sample-bracket         try the tool on a sample field\n  \
             --bracket-file <path>    supply a field yourself",
            last = year - 1
        )
    })
}

/// Whether the title game of `year` has been played, which is in early April.
fn tournament_is_over(year: i32) -> bool {
    let today = chrono::Local::now().date_naive();
    chrono::NaiveDate::from_ymd_opt(year, 4, 10).is_some_and(|end| today > end)
}

/// Say which slots two schools are still playing for.
fn announce_undecided(field: &ncaa_bracket::BracketField) {
    let undecided: Vec<&game_result::BracketTeam> = field.undecided().collect();
    if undecided.is_empty() {
        return;
    }
    println!();
    println!(
        "{} slot(s) are waiting on an opening-round game:",
        undecided.len()
    );
    for slot in undecided {
        println!("  {} {} ({})", slot.seed, slot.team_name, slot.region);
    }
    println!(
        "  Each is rated as a weighted mix of its two schools, and picking one\n\
         \x20 means picking whichever gets through. Rerun once those games are\n\
         \x20 played for a sharper answer."
    );
}

/// The season to rate teams on and the year of the tournament to fill in.
///
/// They are one choice, not two: the 2026 tournament is played by teams whose
/// season was 2025-2026. `--tournament-year` used to leave the season at its
/// default, so asking for the 2026 bracket in December 2026 filled it in with
/// ratings from the season after it.
fn resolve_season(
    season: Option<&str>,
    tournament_year: Option<i32>,
    fallback: &str,
) -> Result<(String, i32), String> {
    let end_year = |season: &str| -> Result<i32, String> {
        season
            .split_once('-')
            .and_then(|(start, end)| Some((start.parse::<i32>().ok()?, end.parse::<i32>().ok()?)))
            .filter(|(start, end)| *start >= 1000 && *end == start + 1)
            .map(|(_, end)| end)
            .ok_or_else(|| format!("invalid season '{}', expected e.g. 2025-2026", season))
    };

    match (season, tournament_year) {
        (Some(season), Some(year)) if end_year(season)? != year => Err(format!(
            "--season {} and --tournament-year {} are different seasons; the {} \
             tournament ends the {}-{} season. Leave --season out to have it follow \
             the tournament year.",
            season,
            year,
            year,
            year - 1,
            year
        )),
        (None, Some(year)) => Ok((format!("{}-{}", year - 1, year), year)),
        (season, _) => {
            let season = season.unwrap_or(fallback);
            Ok((season.to_string(), end_year(season)?))
        }
    }
}

/// The bundled CSV is the 2023 tournament, whatever else is asked for.
const BUNDLED_CSV: &str = "fivethirtyeight_ncaa_forecasts.csv";
const BUNDLED_CSV_SEASON: &str = "2022-2023";

fn season_from_args(args: &Args) -> Result<(String, i32), String> {
    let from_csv = matches!(args.source, DataSourceArg::Csv);
    let current = api::current_season();
    let fallback = if from_csv { BUNDLED_CSV_SEASON } else { current.as_str() };
    let (season, year) = resolve_season(args.season.as_deref(), args.tournament_year, fallback)?;

    if from_csv && args.csv_path == BUNDLED_CSV && season != BUNDLED_CSV_SEASON {
        return Err(format!(
            "--source csv is the 2023 tournament and cannot be used for {}.",
            year
        ));
    }
    if let Some(picks) = args.fetch_picks.filter(|&picks| picks != year) {
        return Err(format!(
            "--fetch-picks {} is the public's picks for a different tournament: this \
             run is for {}. Use `--fetch-picks {}`, or add `--tournament-year {}`.",
            picks, year, year, picks
        ));
    }
    Ok((season, year))
}

/// What to maximize. Most pools pay whoever finishes first, so that is the
/// default wherever it can be had. Asking for it where it cannot is an error:
/// ignoring the flag would hand back brackets built for something else.
fn objective_from_args(args: &Args) -> Result<ObjectiveArg, String> {
    let exact_basis = matches!(args.portfolio_strategy, PortfolioStrategy::ExactBasis);
    let entries = match args.portfolio {
        Some(0) => return Err("--portfolio needs at least one bracket.".to_string()),
        Some(entries) => entries,
        None if args.objective == Some(ObjectiveArg::FirstPlace) => {
            return Err("--objective first-place needs --portfolio; with one entry in \
                        your pool that is `--portfolio 1`."
                .to_string());
        }
        None => return Ok(ObjectiveArg::BestBall),
    };

    if !exact_basis && args.objective == Some(ObjectiveArg::FirstPlace) {
        return Err("only --portfolio-strategy exact-basis can optimize for first \
                    place; the other strategies maximize best-ball score."
            .to_string());
    }

    let default = if exact_basis { ObjectiveArg::FirstPlace } else { ObjectiveArg::BestBall };
    let objective = args.objective.unwrap_or(default);
    if objective == ObjectiveArg::FirstPlace && args.pool_entries <= entries {
        return Err(format!(
            "--pool-entries {} leaves nobody to beat: it counts everyone in the pool, \
             including your own {}.",
            args.pool_entries, entries
        ));
    }
    Ok(objective)
}

/// Parse team lock constraints from CLI arguments.
/// Format: "TeamName:Round".
fn parse_lock_constraints(lock_args: &[String]) -> Result<Vec<BracketConstraint>, String> {
    let mut constraints = Vec::new();

    for arg in lock_args {
        let (team_name, round_text) = arg
            .rsplit_once(':')
            .ok_or_else(|| format!("invalid --lock-team '{}', expected 'TeamName:Round'", arg))?;

        let round = match round_text.trim().to_lowercase().as_str() {
            "round2" | "r2" | "32" => AdvancementRound::Round2,
            "sweet16" | "s16" | "16" => AdvancementRound::Sweet16,
            "elite8" | "e8" | "8" => AdvancementRound::Elite8,
            "finalfour" | "f4" | "4" | "final4" => AdvancementRound::FinalFour,
            "championship" | "finals" | "2" => AdvancementRound::Championship,
            "winner" | "champion" | "1" => AdvancementRound::Winner,
            other => {
                return Err(format!(
                    "unknown round '{}' in --lock-team '{}'. Expected one of: \
                     Round2, Sweet16, Elite8, FinalFour, Championship, Winner",
                    other, arg
                ))
            }
        };

        constraints.push(BracketConstraint::new(team_name.trim(), round));
    }

    Ok(constraints)
}

/// Solve exactly for the highest-expected-value bracket.
fn run_exact_optimization(
    tournamentinfo: &ingest::TournamentInfo,
    locks: &LockSet,
    scoring_config: &ScoringConfig,
) -> Result<(), String> {
    println!();
    println!("=== Exact Optimization ===");
    println!("Maximizing expected score by dynamic programming over the bracket tree.");
    if !locks.is_empty() {
        println!("Subject to {} team lock(s).", locks.locks.len());
    }
    println!();

    let solution =
        exact::solve(tournamentinfo, scoring_config, &locks.locks).map_err(|e| e.to_string())?;

    solution.bracket.pretty_print();
    println!(
        "Optimal expected score: {:.2}  (no legal bracket scores higher under these rules)",
        solution.expected_value
    );

    Ok(())
}

/// Run GA-based single bracket optimization
fn run_ga_optimization(
    tournamentinfo: &ingest::TournamentInfo,
    app_config: &Config,
    scoring_config: &ScoringConfig,
    locks: &LockSet,
    verbose: bool,
) {
    println!();
    println!("=== Genetic Algorithm Optimization ===");
    println!("Population size: {}", app_config.ga.population_size);
    println!("Generations: {}", app_config.ga.generations);
    println!("Simulation pool size: {}", app_config.simulation.heuristic_pool_size());
    println!();

    let pool = MonteCarloScenarios::new(
        tournamentinfo,
        app_config.simulation.heuristic_pool_size(),
        scoring_config,
    );

    let mut ga = GeneticAlgorithm::new(tournamentinfo, app_config.ga.clone(), *scoring_config)
        .with_locks(locks.clone(), tournamentinfo);

    let best_bracket = ga.run(tournamentinfo, &pool, verbose);

    println!();
    println!("Optimization complete!");
    println!();
    best_bracket.pretty_print();

    report_against_optimum(tournamentinfo, &best_bracket, scoring_config, locks);
}

/// Run hybrid SA+GA single bracket optimization
fn run_hybrid_optimization(
    tournamentinfo: &ingest::TournamentInfo,
    app_config: &Config,
    scoring_config: &ScoringConfig,
    locks: &LockSet,
    verbose: bool,
) {
    println!();
    println!("=== Hybrid SA+GA Optimization ===");
    println!("Generations: {}", app_config.ga.generations);
    println!("Simulation pool size: {}", app_config.simulation.heuristic_pool_size());
    println!();

    let optimizer = HybridOptimizer::new(app_config.clone(), *scoring_config, locks.clone());
    let best_bracket = optimizer.optimize_single(tournamentinfo, verbose);

    println!();
    println!("Optimization complete!");
    println!();
    best_bracket.pretty_print();

    report_against_optimum(tournamentinfo, &best_bracket, scoring_config, locks);
}

/// Legacy hill-climbing: keep a champion bracket, mutate it, keep improvements.
fn run_legacy_optimization(
    tournamentinfo: &ingest::TournamentInfo,
    locks: &LockSet,
    generations: u32,
    batch_size: i32,
    scoring_config: &ScoringConfig,
) {
    println!();
    println!("=== Legacy Hill-Climbing Optimization ===");
    println!();

    let mut best = locks.repair(
        bracket::Bracket::new(tournamentinfo, Some(scoring_config)),
        tournamentinfo,
        scoring_config,
    );

    let mut batch = pool::Batch::new(tournamentinfo, batch_size, scoring_config);
    // The incumbent's fitness, measured the same way as every challenger's.
    // This used to be compared against `bracket.score` — the bracket's *perfect*
    // score, a constant several times larger than any batch average — so the
    // comparison never succeeded and the loop never accepted anything.
    let mut best_score = batch.score_against_ref(&best);

    let num_children = 63;
    let mut mutation_rate = 5.0 / 63.0;

    println!(
        "Starting {} generations, {} children per generation, initial mutation rate {:.4}",
        generations, num_children, mutation_rate
    );
    println!("Generation 0 score: {:.2}", best_score);

    for i in 0..generations {
        let children = best
            .create_n_children(tournamentinfo, num_children, mutation_rate, Some(scoring_config))
            .into_iter()
            .map(|c| locks.repair(c, tournamentinfo, scoring_config));

        for child in children {
            let score = batch.score_against_ref(&child);
            if score > best_score {
                best_score = score;
                best = child;
            }
        }

        let progress = i as f64 / generations as f64;
        if progress > 0.50 {
            mutation_rate = 1.0 / 63.0;
        } else if progress > 0.25 {
            mutation_rate = 2.0 / 63.0;
        }

        if i % 25 == 0 {
            println!(
                "{}: score {:.2}, std dev {:.2}, EV {:.2}",
                i, best_score, batch.batch_score_std_dev, best.expected_value
            );
        }
    }

    println!();
    println!("Optimization complete!");
    println!();
    best.pretty_print();

    report_against_optimum(tournamentinfo, &best, scoring_config, locks);
}

/// Show how far a search-based result falls short of the exact optimum.
///
/// The exact solve is cheap enough to run alongside any other mode, so there is
/// no reason to report a heuristic's score without the number it should be
/// compared against.
fn report_against_optimum(
    tournamentinfo: &ingest::TournamentInfo,
    bracket: &bracket::Bracket,
    scoring_config: &ScoringConfig,
    locks: &LockSet,
) {
    let found = exact::expected_value(tournamentinfo, bracket, scoring_config);
    println!("Expected score of this bracket: {:.2}", found);

    match exact::solve(tournamentinfo, scoring_config, &locks.locks) {
        Ok(solution) => {
            let gap = solution.expected_value - found;
            println!(
                "Exact optimum:                  {:.2}  (gap {:.2}, {:.1}% of optimum)",
                solution.expected_value,
                gap,
                100.0 * found / solution.expected_value
            );
        }
        Err(e) => eprintln!("Could not compute the exact optimum: {}", e),
    }
}

/// Resolve where the public's picks come from: a file, or ESPN, or — failing
/// both — a chalk model standing in for data we do not have.
///
/// Picks that were asked for by name are an error when they cannot be had.
/// Otherwise a tournament ESPN has no picks for still gets an answer.
fn load_pick_popularity(
    tournamentinfo: &ingest::TournamentInfo,
    args: &Args,
    year: i32,
    fetch: impl FnOnce(i32) -> Result<field::PickPopularityFile, String>,
) -> Result<PickPopularity, String> {
    if let Some(path) = &args.pick_popularity {
        return PickPopularity::load(path, tournamentinfo);
    }

    // The picks have to be for the season being rated, sample bracket or not. A
    // public that filled in 2024 brackets for reasons this season's ratings
    // know nothing about is one the optimizer thinks it can beat 81% of the time.
    let picks = fetch(year).and_then(|file| PickPopularity::from_file(&file, tournamentinfo));

    match picks {
        Err(e) if args.fetch_picks.is_none() => {
            eprintln!(
                "NOTE: no public pick data for {} ({}).\n\
                 Guessing with a public that favours favourites (--chalk-tilt {:.2}). \
                 How many people\nshare your champion is the biggest input to finishing \
                 first, so run this again once\nESPN has the real numbers, or supply \
                 your own with --pick-popularity.",
                year, e, args.chalk_tilt
            );
            Ok(PickPopularity::chalk(tournamentinfo, args.chalk_tilt))
        }
        picks => picks,
    }
}

/// Run portfolio mode - generate multiple diverse brackets
fn run_portfolio_mode(
    tournamentinfo: &ingest::TournamentInfo,
    year: i32,
    num_brackets: usize,
    objective: ObjectiveArg,
    diversity_weight: f64,
    strategy: &PortfolioStrategy,
    locks: &LockSet,
    generations: u32,
    anneal_steps: usize,
    scoring_config: &ScoringConfig,
    app_config: &Config,
    args: &Args,
    verbose: bool,
) -> Result<(), String> {
    println!();
    println!("=== Portfolio Mode ===");
    println!("Generating {} brackets...", num_brackets);
    println!("Strategy: {:?}", strategy);
    println!();

    let brackets: Vec<bracket::Bracket> = match strategy {
        PortfolioStrategy::ExactBasis => {
            println!("Mode: exact conditional basis + coordinate ascent");

            let pool_size = app_config.simulation.exact_basis_pool_size();
            let pool = score::ScenarioPool::new(
                tournamentinfo,
                pool_size,
                scoring_config,
                ga::DEFAULT_POOL_SEED,
            );

            // The competition, if we are optimizing against it. Sampling the
            // field and reducing it to per-scenario order statistics is the
            // only up-front cost; after that an entry is evaluated at the same
            // price as under best-ball.
            let public = match objective {
                ObjectiveArg::BestBall => None,
                ObjectiveArg::FirstPlace => Some(load_pick_popularity(
                    tournamentinfo,
                    args,
                    year,
                    |year| field::fetch_espn(year, &args.cache_dir),
                )?),
            };
            let opponents = args.pool_entries.saturating_sub(num_brackets);
            let competition = public.as_ref().map(|public| {
                let (favourite, share) = public.favourite();
                println!("Public picks:  {}", public.source);
                if let Some(n) = public.sample_size {
                    println!("Entries seen:  {}", n);
                }
                println!(
                    "Most-picked champion: {} ({:.1}% of entries)",
                    tournamentinfo.teams[favourite as usize].name,
                    share * 100.0
                );
                println!(
                    "Competition:   {} other entries, for a pool of {} (set yours with --pool-entries)",
                    opponents, args.pool_entries
                );
                println!();
                public.competition(
                    tournamentinfo,
                    &pool,
                    args.field_replicates.max(1),
                    opponents,
                    ga::DEFAULT_POOL_SEED,
                )
            });

            let objective = match &competition {
                Some(c) => optimize::Objective::FirstPlace(c),
                None => optimize::Objective::BestBall,
            };
            println!("Maximizing:    {}", objective.name());
            println!(
                "Estimated against {} sampled tournaments",
                pool_size
            );
            println!();

            let plan = optimize::optimize_for(
                tournamentinfo,
                scoring_config,
                &pool,
                locks,
                num_brackets,
                objective,
                verbose,
            );

            println!("\n=== Portfolio Optimization Complete ===");
            println!("Conditionally optimal brackets considered: {}", plan.basis_size);
            println!("Coordinate-ascent sweeps to convergence:   {}", plan.sweeps);

            // Optimizing against a finite sample always flatters itself; a
            // second, independently drawn pool says how much of the gain
            // survives outside the sample it was fitted to. The opponents have
            // to be new ones too.
            let holdout_seed = ga::DEFAULT_POOL_SEED ^ 0xFFFF_FFFF;
            match &public {
                None => {
                    let holdout = optimize::holdout_score(
                        tournamentinfo,
                        scoring_config,
                        &plan.entries,
                        pool_size.max(50_000),
                        holdout_seed,
                    );
                    println!("Best single entry:        {:.2}", plan.single_entry);
                    println!("Best-ball, in-sample:     {:.2}", plan.best_ball);
                    println!("Best-ball, held out:      {:.2}", holdout);
                    println!("Added by the local search: {:+.2}", plan.polish_gain);
                }
                Some(public) => {
                    let unseen = score::ScenarioPool::new(
                        tournamentinfo,
                        pool_size.max(200_000),
                        scoring_config,
                        holdout_seed,
                    );
                    let strangers =
                        public.competition(tournamentinfo, &unseen, 1, opponents, holdout_seed);
                    let holdout = optimize::evaluate(
                        &unseen,
                        &plan.entries,
                        optimize::Objective::FirstPlace(&strangers),
                    );
                    let fair = num_brackets as f64 / args.pool_entries as f64;
                    println!("Winning score, average:       {:.1}", strangers.mean_top_score());
                    println!(
                        "P(finish first), in-sample:   {:.2}%  ({:+.2}% from the local search)",
                        plan.best_ball * 100.0,
                        plan.polish_gain * 100.0
                    );
                    println!(
                        "P(finish first), held out:    {:.2}%  ({:.2}x a random entrant's {:.2}%)",
                        holdout * 100.0,
                        holdout / fair,
                        fair * 100.0
                    );
                }
            }
            if num_brackets > 1 {
                println!(
                    "Entries differ on {:.0} of 63 games on average",
                    plan.mean_spread()
                );
            }

            plan.brackets(tournamentinfo, scoring_config)
        }
        PortfolioStrategy::Champion => {
            let portfolio =
                BracketPortfolio::generate_champion_stratified(tournamentinfo, num_brackets, scoring_config, locks);
            portfolio.print_summary_with_config(Some(scoring_config));
            portfolio.print_pairwise_distances(scoring_config);
            portfolio.brackets
        }
        PortfolioStrategy::Diverse => {
            println!("Diversity weight: {:.2}", diversity_weight);
            let portfolio = BracketPortfolio::generate_greedy_diverse(
                tournamentinfo,
                num_brackets,
                diversity_weight,
                generations,
                scoring_config,
                locks,
            );
            portfolio.print_summary_with_config(Some(scoring_config));
            portfolio.print_pairwise_distances(scoring_config);
            portfolio.brackets
        }
        PortfolioStrategy::Annealing => {
            println!("Mode: Simulated Annealing (whole portfolio)");
            println!(
                "Fitness: Best-ball score against {} simulations",
                app_config.simulation.heuristic_pool_size()
            );
            println!("Annealing steps: {}", anneal_steps);
            println!();
            let portfolio = BracketPortfolio::generate_annealing_diverse(
                tournamentinfo,
                num_brackets,
                app_config.simulation.heuristic_pool_size(),
                anneal_steps,
                scoring_config,
                locks,
            );
            portfolio.print_summary_with_config(Some(scoring_config));
            portfolio.brackets
        }
        PortfolioStrategy::GaWhole => {
            println!("Mode: Genetic Algorithm (whole portfolio evolution)");
            println!("Population size: {} portfolios", app_config.ga.population_size);
            println!("Generations: {}", app_config.ga.generations);
            println!(
                "Fitness: Best-ball score against {} simulations",
                app_config.simulation.heuristic_pool_size()
            );
            println!();

            let pool = MonteCarloScenarios::new(
                tournamentinfo,
                app_config.simulation.heuristic_pool_size(),
                scoring_config,
            );

            let mut ga = WholePortfolioGA::new(
                tournamentinfo,
                num_brackets,
                app_config.ga.clone(),
                *scoring_config,
            )
            .with_locks(locks.clone(), tournamentinfo);

            let brackets = ga.run(tournamentinfo, &pool, verbose);

            println!("\n=== Portfolio Optimization Complete ===");
            println!(
                "Final best-ball score: {:.2}",
                pool.score_portfolio_best_ball(&brackets, scoring_config)
            );
            brackets
        }
        PortfolioStrategy::GaSequential => {
            println!("Mode: Sequential GA (freeze-and-optimize)");
            println!("Population size: {}", app_config.ga.population_size);
            println!("Generations per bracket: {}", app_config.ga.generations);
            println!("Simulation pool size: {}", app_config.simulation.heuristic_pool_size());
            println!();

            let optimizer =
                SequentialPortfolioOptimizer::new(app_config.clone(), *scoring_config, locks.clone());
            optimizer.optimize(tournamentinfo, num_brackets, verbose)
        }
    };

    println!("\nPortfolio champions:");
    for (i, b) in brackets.iter().enumerate() {
        println!(
            "  Bracket {}: {} (seed {}) - expected score {:.2}",
            i + 1,
            b.winner.name,
            b.winner.seed,
            exact::expected_value(tournamentinfo, b, scoring_config)
        );
    }

    for (i, b) in brackets.iter().enumerate() {
        println!("\n=== Bracket {} ===", i + 1);
        b.pretty_print();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(line: &str) -> Args {
        Args::try_parse_from(std::iter::once("ncaa").chain(line.split_whitespace()))
            .unwrap_or_else(|e| panic!("{}: {}", line, e))
    }

    #[test]
    fn the_season_follows_the_tournament_year() {
        let resolve = |season, year| resolve_season(season, year, "2026-2027");
        assert_eq!(resolve(None, Some(2026)).unwrap(), ("2025-2026".into(), 2026));
        assert_eq!(resolve(Some("2023-2024"), None).unwrap(), ("2023-2024".into(), 2024));
        assert_eq!(resolve(None, None).unwrap(), ("2026-2027".into(), 2027));
        assert!(resolve(Some("2025-2026"), Some(2026)).is_ok());

        let err = resolve(Some("2026-2027"), Some(2026)).unwrap_err();
        assert!(err.contains("2025-2026"), "{}", err);
        for bad in ["2026", "2026-27", "2025-2027", "last-year", "1-2"] {
            assert!(resolve(Some(bad), None).is_err(), "{}", bad);
        }
    }

    #[test]
    fn public_picks_must_be_for_the_same_tournament() {
        let err = season_from_args(&args("--season 2026-2027 --fetch-picks 2024")).unwrap_err();
        assert!(err.contains("--fetch-picks 2027"), "{}", err);
        assert!(season_from_args(&args("--tournament-year 2024 --fetch-picks 2024")).is_ok());
    }

    #[test]
    fn the_bundled_csv_is_only_ever_2023() {
        assert_eq!(season_from_args(&args("--source csv")).unwrap().1, 2023);
        assert!(season_from_args(&args("--source csv --fetch-picks 2023")).is_ok());
        assert!(season_from_args(&args("--source csv --tournament-year 2026")).is_err());
    }

    /// No published bracket has to stop the run, not swap in another year's
    /// teams — which is what every run before Selection Sunday did.
    #[test]
    fn a_missing_bracket_is_an_error_unless_the_sample_is_asked_for() {
        let unpublished = |_| Err("the 2027 field has 0 teams".to_string());
        let err = load_bracket_teams(&args(""), 2027, unpublished).unwrap_err();
        assert!(err.contains("the 2027 field has 0 teams"), "{}", err);
        assert!(err.contains("--sample-bracket"), "{}", err);

        let sample = load_bracket_teams(&args("--sample-bracket"), 2027, unpublished).unwrap();
        assert_eq!(sample.teams.len(), 64);
        // Every sample team has to be one the ratings can find.
        for team in &sample.teams {
            assert!(team_ids::from_name(&team.team_name).is_some(), "{}", team.team_name);
        }
    }

    #[test]
    fn portfolios_aim_to_finish_first_wherever_that_is_possible() {
        let objective = |line: &str| objective_from_args(&args(line));
        use ObjectiveArg::{BestBall, FirstPlace};
        assert_eq!(objective("--portfolio 3").unwrap(), FirstPlace);
        assert_eq!(objective("--portfolio 3 --objective best-ball").unwrap(), BestBall);
        assert_eq!(objective("--portfolio 3 --portfolio-strategy ga-whole").unwrap(), BestBall);
        assert_eq!(objective("").unwrap(), BestBall);

        // Asked for where it cannot be had, it is an error and not best-ball.
        for line in [
            "--objective first-place",
            "--portfolio 3 --portfolio-strategy annealing --objective first-place",
            "--portfolio 0",
        ] {
            assert!(objective(line).is_err(), "{}", line);
        }
    }

    #[test]
    fn a_pool_has_to_have_somebody_else_in_it() {
        let err = objective_from_args(&args("--portfolio 5 --pool-entries 5")).unwrap_err();
        assert!(err.contains("--pool-entries"), "{}", err);
        assert!(objective_from_args(&args("--portfolio 5 --pool-entries 6")).is_ok());
        // Best-ball never looks at the opponents.
        assert!(objective_from_args(&args("--portfolio 200 --objective best-ball")).is_ok());
    }

    #[test]
    fn missing_public_picks_are_guessed_unless_they_were_asked_for() {
        let t = ingest::tests::tournament();
        let unpublished = |_| Err("404 Not Found".to_string());

        let guess = load_pick_popularity(&t, &args("--portfolio 3"), 2027, unpublished).unwrap();
        assert!(guess.source.contains("chalk"), "{}", guess.source);

        let asked = args("--portfolio 3 --fetch-picks 2027");
        assert!(load_pick_popularity(&t, &asked, 2027, unpublished).is_err());
        let file = args("--portfolio 3 --pick-popularity /no/such/file.json");
        assert!(load_pick_popularity(&t, &file, 2027, unpublished).is_err());
    }

    #[test]
    fn picks_come_from_the_season_being_rated() {
        let t = ingest::tests::tournament();
        let year_fetched = |line: &str| {
            let mut year = None;
            let fetch = |y| {
                year = Some(y);
                Err(String::new())
            };
            load_pick_popularity(&t, &args(line), 2027, fetch).unwrap();
            year
        };
        assert_eq!(year_fetched("--portfolio 3"), Some(2027));
        assert_eq!(year_fetched("--portfolio 3 --sample-bracket"), Some(2027));
    }
}
