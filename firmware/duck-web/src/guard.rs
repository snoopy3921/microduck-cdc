//! Follow's heat guard: while robotd's [follow] is on and the board reaches FOLLOW_HOT_C, switch Follow off,
//! whoever turned it on. The detectors took the board to 100 °C on 2026-12-28; the CPU then drops to 408 MHz.

use std::time::Duration;

use serde_json::json;

const ROBOT_TOML: &str = "/etc/robot/feetech-ft5/robotd.toml";
pub const FOLLOW_HOT_C: f64 = 95.0;

/// `enabled` of the [follow] table, false when the file or the table is missing.
pub fn follow_on(text: &str) -> bool {
    text.parse::<toml::Table>()
        .ok()
        .and_then(|t| t.get("follow")?.get("enabled")?.as_bool())
        .unwrap_or(false)
}

pub async fn run() {
    loop {
        tokio::time::sleep(Duration::from_secs(5)).await;
        let on = tokio::fs::read_to_string(ROBOT_TOML).await.map(|t| follow_on(&t)).unwrap_or(false);
        if !on {
            continue;
        }
        let Some(t) = crate::board::hottest_c() else { continue };
        if t < FOLLOW_HOT_C {
            continue;
        }
        let r = crate::config::run("set", Some(&json!({"key": "follow.enabled", "value": false}))).await;
        if r.get("ok") == Some(&json!(true)) {
            tracing::warn!(temp_c = t, "board too hot: Follow switched off");
        } else {
            tracing::error!(temp_c = t, answer = %r, "board too hot but Follow could not be switched off");
            tokio::time::sleep(Duration::from_secs(30)).await;
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn reads_follow() {
        assert!(super::follow_on("[audio]\nvolume = 0\n[follow]\nenabled = true\ntarget = \"any\"\n"));
        assert!(!super::follow_on("[follow]\nenabled = false\n"));
        assert!(!super::follow_on("[audio]\nvolume = 0\n"));
    }
}
