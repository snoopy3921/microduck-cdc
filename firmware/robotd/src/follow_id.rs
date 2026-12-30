//! Who Follow is following: the person's looks (detectd's re-ID vectors) remembered, and when a
//! person may be taken up.
//!
//! The user's rules (2026-12-30): nobody is followed until looked at for [`Rules::look`]; the looks
//! of those seconds are then their identity. Seen again within [`Rules::wait`] of being lost, they
//! are followed on at once. After that the robot stands, they are forgotten, and the next person
//! looked at long enough is the one.

use std::time::{Duration, Instant};

/// Out of sight this long and whoever turns up has to look like them.
const GLANCE: Duration = Duration::from_millis(1000);
/// A look at a new person may be interrupted this long and still count as one.
const LAPSE: Duration = Duration::from_millis(700);
/// How many looks an identity starts with, and how many it grows to.
const FIRST: usize = 8;
const MOST: usize = 20;
/// A look is learnt when it is this much surer than [`Rules::same`] and still something new.
const LEARN_OVER: f64 = 0.1;
const LEARN_UNDER: f64 = 0.92;
/// Somebody else in view is them after all: this much more alike, this many looks in a row.
const BETTER: f64 = 0.12;
const STRIKES: u8 = 3;

#[derive(Debug, Clone, Copy)]
pub(crate) struct Rules {
    pub look: Duration,
    pub wait: Duration,
    pub same: f64,
}

/// Looking somebody over before following them.
#[derive(Debug)]
struct Trial {
    since: Instant,
    last: Instant,
    looks: Vec<Vec<f32>>,
}

#[derive(Debug, Default)]
pub(crate) struct Identity {
    looks: Vec<Vec<f32>>,
    /// Somebody is followed, in sight or lost for less than [`Rules::wait`].
    locked: bool,
    seen: Option<Instant>,
    trial: Option<Trial>,
    strikes: u8,
}

/// A detector's vector at unit length; `None` without one.
pub(crate) fn unit(raw: &[i8]) -> Option<Vec<f32>> {
    let n = raw.iter().map(|v| (*v as f32).powi(2)).sum::<f32>().sqrt();
    (n > 0.0).then(|| raw.iter().map(|v| *v as f32 / n).collect())
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() { 0.0 } else { a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>() as f64 }
}

impl Identity {
    /// Somebody is remembered.
    pub fn known(&self) -> bool {
        !self.looks.is_empty()
    }

    /// Being looked over, for how long: the head may look, the legs wait.
    pub fn looking(&self, now: Instant) -> Option<Duration> {
        self.trial.as_ref().map(|t| now.saturating_duration_since(t.since))
    }

    pub fn state(&self, now: Instant) -> &'static str {
        match (self.locked, &self.trial) {
            (true, _) if self.unseen(now) > GLANCE => "waiting",
            (true, _) => "locked",
            (_, Some(_)) => "looking",
            _ => "nobody",
        }
    }

    fn unseen(&self, now: Instant) -> Duration {
        self.seen.map_or(Duration::ZERO, |t| now.saturating_duration_since(t))
    }

    /// Somebody turning up after a while who does not look like the one waited for.
    pub fn stranger(&self, now: Instant, same: Option<f64>, rules: &Rules) -> bool {
        self.locked && self.unseen(now) > GLANCE && same.is_some_and(|s| s < rules.same)
    }

    /// How much a look is like the person remembered: the cosine to their nearest look.
    pub fn same(&self, look: &[f32]) -> Option<f64> {
        self.looks.iter().map(|l| dot(l, look)).max_by(f64::total_cmp)
    }

    /// Time passes: true when the one lost is given up and forgotten.
    pub fn tick(&mut self, now: Instant, rules: &Rules) -> bool {
        if self.trial.as_ref().is_some_and(|t| now.saturating_duration_since(t.last) > LAPSE) {
            self.trial = None;
        }
        if !self.locked || self.unseen(now) <= rules.wait {
            return false;
        }
        tracing::info!("follow: forgotten");
        *self = Self::default();
        true
    }

    /// Whether somebody in view other than `picked` is the one: likelier by [`BETTER`],
    /// [`STRIKES`] looks running.
    pub fn rival(&mut self, picked: Option<usize>, same: &[Option<f64>], rules: &Rules) -> Option<usize> {
        let best = same
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.map(|s| (i, s)))
            .max_by(|a, b| a.1.total_cmp(&b.1))?;
        let than = match picked {
            Some(i) => same[i]?,
            None => 0.0,
        };
        if Some(best.0) == picked || best.1 < rules.same || best.1 < than + BETTER {
            self.strikes = 0;
            return None;
        }
        self.strikes += 1;
        if self.strikes < STRIKES {
            return None;
        }
        self.strikes = 0;
        Some(best.0)
    }

    /// The one being followed or looked over is in view, with a look at them when there was one.
    /// `alone`: nobody else is. True when it has just locked on to them.
    pub fn saw(&mut self, at: Instant, look: Option<Vec<f32>>, alone: bool, rules: &Rules) -> bool {
        if self.locked {
            self.seen = Some(at);
            if alone
                && let Some(look) = look
                && let Some(same) = self.same(&look)
                && (rules.same + LEARN_OVER..LEARN_UNDER).contains(&same)
            {
                // The first looks stay; the later ones make room for new ones.
                if self.looks.len() >= MOST {
                    self.looks.remove(FIRST);
                }
                self.looks.push(look);
            }
            return false;
        }
        let trial = self.trial.get_or_insert(Trial { since: at, last: at, looks: Vec::new() });
        if at.saturating_duration_since(trial.last) > LAPSE {
            *trial = Trial { since: at, last: at, looks: Vec::new() };
        }
        trial.last = at;
        trial.looks.extend(look);
        if at.saturating_duration_since(trial.since) < rules.look {
            return false;
        }
        let Some(trial) = self.trial.take() else { return false };
        // No looks at all (no re-ID running): the place alone has to do.
        let step = trial.looks.len().div_ceil(FIRST).max(1);
        self.looks = trial.looks.into_iter().step_by(step).collect();
        tracing::info!(looks = self.looks.len(), "follow: locked on to a person");
        self.locked = true;
        self.seen = Some(at);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RULES: Rules = Rules { look: Duration::from_secs(3), wait: Duration::from_secs(5), same: 0.6 };
    const A: [f32; 3] = [1.0, 0.0, 0.0];
    const B: [f32; 3] = [0.3, 0.954, 0.0];

    /// Looks at `who` 4 times a second from `from` to `to`; the times it locked on.
    fn see(id: &mut Identity, t0: Instant, who: [f32; 3], from: f64, to: f64) -> Vec<f64> {
        let mut locked = Vec::new();
        for i in (from * 4.0) as u32..(to * 4.0) as u32 {
            let t = i as f64 / 4.0;
            let at = t0 + Duration::from_secs_f64(t);
            id.tick(at, &RULES);
            if id.saw(at, Some(who.to_vec()), true, &RULES) {
                locked.push(t);
            }
        }
        locked
    }

    #[test]
    fn three_seconds_of_looking_lock_on() {
        let (mut id, t0) = (Identity::default(), Instant::now());
        assert_eq!(see(&mut id, t0, A, 0.0, 6.0), [3.0]);
        assert_eq!(id.state(t0 + Duration::from_secs(6)), "locked");
        assert!(id.same(&A).unwrap() > 0.99 && id.same(&B).unwrap() < 0.4);
    }

    #[test]
    fn lost_for_less_than_the_wait_is_followed_on_at_once() {
        let (mut id, t0) = (Identity::default(), Instant::now());
        see(&mut id, t0, A, 0.0, 4.0); // last seen at 3.75
        let back = t0 + Duration::from_millis(8500);
        assert!(!id.tick(back, &RULES));
        assert_eq!(id.state(back), "waiting");
        assert!(id.stranger(back, id.same(&B), &RULES), "somebody else is not taken for them");
        assert!(!id.stranger(back, id.same(&A), &RULES));
        assert!(!id.saw(back, Some(A.to_vec()), true, &RULES));
        assert_eq!((id.state(back), id.looking(back)), ("locked", None));
    }

    #[test]
    fn lost_for_longer_the_next_one_is_looked_at_for_three_seconds() {
        let (mut id, t0) = (Identity::default(), Instant::now());
        see(&mut id, t0, A, 0.0, 4.0);
        assert!(id.tick(t0 + Duration::from_millis(8800), &RULES));
        assert!(!id.known());
        assert_eq!(see(&mut id, t0, B, 9.0, 14.0), [12.0]);
        assert!(id.same(&B).unwrap() > 0.99 && id.same(&A).unwrap() < 0.4);
    }

    #[test]
    fn the_one_remembered_is_found_again_beside_a_stranger() {
        let (mut id, t0) = (Identity::default(), Instant::now());
        see(&mut id, t0, A, 0.0, 4.0);
        let same = [id.same(&B), id.same(&A)];
        assert_eq!(id.rival(Some(0), &same, &RULES), None);
        assert_eq!(id.rival(Some(1), &same, &RULES), None, "the right one clears the count");
        assert_eq!(id.rival(Some(0), &same, &RULES), None);
        assert_eq!(id.rival(Some(0), &same, &RULES), None);
        assert_eq!(id.rival(Some(0), &same, &RULES), Some(1));
    }

    #[test]
    fn without_re_id_the_place_does() {
        let (mut id, t0) = (Identity::default(), Instant::now());
        let hits = (0..20).filter(|i| id.saw(t0 + Duration::from_millis(250 * i), None, true, &RULES)).count();
        assert_eq!(hits, 1);
    }
}
