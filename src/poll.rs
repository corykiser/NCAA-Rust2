//! The preseason AP poll, the one thing the ratings use besides scores.
//!
//! A season of scores says how teams have played; what the poll adds is how
//! good people who had seen the rosters expected them to be. The value of that
//! outlasts the season: see `ratings::POLL_POINTS_PER_SPOT`, which holds the
//! measurement and the weight it gets.
//!
//! It has to be the *preseason* poll. The one published just before the
//! tournament is a summary of the same results the ratings are fitted to, and
//! adding it to them was worth nothing (`docs/WIN_PROBABILITY_METHODS.md`).

use crate::team_ids;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Places in the poll. Ties can put a team or two more than this in it.
pub const POLL_SPOTS: i32 = 25;

/// Fewer ranked teams than this and the response is not a whole poll.
const MIN_RANKED: usize = 20;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreseasonPoll {
    /// The year the season ends: 2027 for 2026-27.
    pub year: i32,
    pub ranked: Vec<RankedTeam>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RankedTeam {
    pub team_id: String,
    pub rank: i32,
}

/// ESPN's copy of a season's first AP poll.
pub fn url(year: i32) -> String {
    format!(
        "https://sports.core.api.espn.com/v2/sports/basketball/leagues/\
         mens-college-basketball/seasons/{}/types/2/weeks/1/rankings/1",
        year
    )
}

/// Read ESPN's response, refusing anything that is not a whole preseason poll.
pub fn parse(json: &Value, year: i32) -> Result<PreseasonPoll, String> {
    let label = json.pointer("/occurrence/displayValue").and_then(Value::as_str);
    if label != Some("Preseason") {
        return Err(format!(
            "ESPN's first {} poll is labelled {:?}, not \"Preseason\"",
            year,
            label.unwrap_or("nothing")
        ));
    }

    let ranked: Vec<RankedTeam> = json
        .get("ranks")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|entry| {
            let rank = i32::try_from(entry.get("current")?.as_i64()?).ok()?;
            // The team is only a link: ".../seasons/2027/teams/57?lang=en".
            let link = entry.pointer("/team/$ref")?.as_str()?;
            let espn_id = link.split("/teams/").nth(1)?.split(['?', '/']).next()?;
            (1..=POLL_SPOTS).contains(&rank).then(|| RankedTeam {
                team_id: team_ids::from_espn_id(espn_id)
                    .unwrap_or_else(|| format!("espn:{}", espn_id)),
                rank,
            })
        })
        .collect();

    if ranked.len() < MIN_RANKED {
        return Err(format!(
            "ESPN's {} preseason poll lists only {} ranked teams",
            year,
            ranked.len()
        ));
    }
    Ok(PreseasonPoll { year, ranked })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ESPN's response, cut to the fields that are read. Duke is id 150.
    fn response(label: &str, ranks: impl Iterator<Item = (i32, i32)>) -> Value {
        let ranks: Vec<Value> = ranks
            .map(|(rank, id)| {
                serde_json::json!({"current": rank, "team": {
                    "$ref": format!("http://sports.core.api.espn.com/v2/seasons/2027/teams/{}?lang=en", id)
                }})
            })
            .collect();
        serde_json::json!({"occurrence": {"displayValue": label}, "ranks": ranks})
    }

    #[test]
    fn ranked_teams_carry_the_id_the_ratings_use() {
        let json = response("Preseason", (1..=25).map(|r| (r, if r == 2 { 150 } else { 900_000 + r })));
        let poll = parse(&json, 2027).unwrap();
        assert_eq!(poll.ranked.len(), 25);
        assert_eq!(poll.ranked[1], RankedTeam { team_id: "ncaa:duke".into(), rank: 2 });
        assert_eq!(poll.ranked[0].team_id, "espn:900001", "unknown, and says so");
    }

    /// A later poll has the season's results in it already, and part of a poll
    /// would mark down the teams that are missing from it.
    #[test]
    fn only_a_whole_preseason_poll_will_do() {
        let whole = || (1..=25).map(|r| (r, r));
        assert!(parse(&response("Preseason", whole()), 2027).is_ok());
        assert!(parse(&response("Week 8", whole()), 2027).is_err());
        assert!(parse(&response("Preseason", whole().take(9)), 2027).is_err());
        assert!(parse(&serde_json::json!({}), 2027).is_err());
    }
}
