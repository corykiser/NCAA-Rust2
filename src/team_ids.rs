//! One id per school, shared by every feed.
//!
//! Ratings come from one feed and the bracket from another, and the two spell
//! schools differently: the bracket's "South Florida" is the NCAA scoreboard's
//! "South Fla.", and its "FAU" is BartTorvik's "Florida Atlantic". Joining them
//! by how similar the names look goes wrong silently. "South Florida" contains
//! "Florida", so in 2026 an 11-seed was given Florida's rating and came out as the
//! champion; "FAU" is a substring of "Stephen F. Austin".
//!
//! So the join is on an id instead. The NCAA's slug (`south-fla`) is the key,
//! because the bracket feed carries it directly; `team_ids.csv` maps the other
//! feeds onto it. A school the table does not know — one that has just joined
//! Division I — keeps its normalized name as its id and is matched on that name
//! exactly, or not at all.

use crate::names;
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

const TABLE: &str = include_str!("team_ids.csv");

/// Marks an id as an NCAA slug, so it can never collide with a normalized name.
const PREFIX: &str = "ncaa:";

struct Ids {
    slugs: HashSet<&'static str>,
    by_espn_id: HashMap<&'static str, &'static str>,
    /// Normalized NCAA and BartTorvik names, to slug.
    by_name: HashMap<String, &'static str>,
}

fn rows() -> impl Iterator<Item = [&'static str; 4]> {
    TABLE
        .lines()
        .filter(|line| !line.starts_with('#') && !line.trim().is_empty())
        .skip(1) // column names
        .map(|line| {
            let mut fields = line.split(',');
            let mut next = || fields.next().expect("team_ids.csv has four columns");
            [next(), next(), next(), next()]
        })
}

fn ids() -> &'static Ids {
    static IDS: OnceLock<Ids> = OnceLock::new();
    IDS.get_or_init(|| {
        let mut slugs = HashSet::new();
        let mut by_espn_id = HashMap::new();
        let mut by_name = HashMap::new();
        for [slug, espn_id, ncaa_name, torvik_name] in rows() {
            slugs.insert(slug);
            by_espn_id.insert(espn_id, slug);
            by_name.insert(names::normalize(ncaa_name), slug);
            by_name.insert(names::normalize(torvik_name), slug);
        }
        Ids {
            slugs,
            by_espn_id,
            by_name,
        }
    })
}

/// The id for an NCAA slug, as the bracket and scoreboard feeds carry it.
pub fn from_slug(slug: &str) -> Option<String> {
    let slug = slug.trim();
    (!slug.is_empty()).then(|| format!("{}{}", PREFIX, slug))
}

/// The id for one of ESPN's numeric team ids.
pub fn from_espn_id(espn_id: &str) -> Option<String> {
    ids().by_espn_id.get(espn_id).and_then(|slug| from_slug(slug))
}

/// The id for a school's name, if the name is *exactly* one the table lists.
pub fn from_name(name: &str) -> Option<String> {
    ids()
        .by_name
        .get(&names::normalize(name))
        .and_then(|slug| from_slug(slug))
}

/// The id for a name, falling back to the normalized name for a school the
/// table does not list.
pub fn from_name_or_normalized(name: &str) -> String {
    from_name(name).unwrap_or_else(|| names::normalize(name))
}

/// Whether `id` names a school unambiguously, rather than being a spelling.
pub fn is_canonical(id: &str) -> bool {
    id.starts_with(PREFIX)
}

/// Whether `id` is a school in the table, all of which are in Division I.
///
/// Not the same as [`is_canonical`]: the NCAA gives every school a slug, and its
/// Division I scoreboard lists the Division II and III schools that visit.
pub fn is_listed(id: &str) -> bool {
    id.strip_prefix(PREFIX).is_some_and(|slug| ids().slugs.contains(slug))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_is_one_row_per_school() {
        let all: Vec<_> = rows().collect();
        assert_eq!(all.len(), 365);
        for column in 0..4 {
            let distinct: HashSet<&str> = all.iter().map(|row| row[column]).collect();
            assert_eq!(distinct.len(), all.len(), "column {} repeats a value", column);
        }
    }

    /// Two schools sharing a normalized name would silently overwrite each other.
    #[test]
    fn no_name_belongs_to_two_schools() {
        let mut owner: HashMap<String, &str> = HashMap::new();
        for [slug, _, ncaa_name, torvik_name] in rows() {
            for name in [ncaa_name, torvik_name] {
                let previous = owner.insert(names::normalize(name), slug);
                assert!(
                    previous.is_none() || previous == Some(slug),
                    "'{}' is both {:?} and {}",
                    name,
                    previous,
                    slug
                );
            }
        }
    }

    #[test]
    fn the_feeds_agree_on_a_school_they_spell_differently() {
        let south_florida = from_slug("south-fla");
        assert!(south_florida.is_some());
        assert_eq!(from_name("South Fla."), south_florida);
        assert_eq!(from_name("South Florida"), south_florida);
        assert_eq!(from_espn_id("58"), south_florida);
        assert_ne!(from_name("Florida"), south_florida);
    }

    #[test]
    fn a_name_that_only_resembles_a_school_is_not_that_school() {
        // Each of these used to resolve to the shorter name it contains.
        for (name, wrong) in [
            ("Kansas City", "Kansas"),
            ("Ga. Southern", "Southern"),
            ("Northern Iowa", "Iowa"),
        ] {
            assert_ne!(from_name(name), from_name(wrong), "{}", name);
        }
        assert_eq!(from_name("Nowhere Polytechnic"), None);
        assert_eq!(from_slug(" "), None);
    }
}
