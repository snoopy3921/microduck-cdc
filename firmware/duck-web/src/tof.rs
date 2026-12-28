//! The head ToF sensor: tofd's `tof.stream` on its socket, kept as the latest frame while some page watches it
//! (the Tổng quan tab), like the servo rows. Each zone becomes a range in mm, "nothing in range", or a failed
//! measurement, from ST's status byte.

use std::path::PathBuf;
use std::time::Duration;
use tokio::time::Instant;

use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;
use tokio::sync::watch;

use crate::robotd::Latest;

/// ST VL53L5/L7 target status: 5 is a valid range, 6 and 9 valid with a wrapped/merged target; 255 means
/// nothing was found in range; anything else is a measurement that failed.
fn zone(mm: i64, status: u64) -> Value {
    match status {
        5 | 6 | 9 if mm > 0 => json!({"kind": "range", "mm": mm}),
        255 => json!({"kind": "none"}),
        _ => json!({"kind": "fail"}),
    }
}

/// tof.frame params -> what the page draws: {t: "tof", zones, nearest_mm, rows, cols, seq}
pub fn page_frame(frame: &Value) -> Value {
    let d = frame.get("distance_mm").and_then(Value::as_array).cloned().unwrap_or_default();
    let s = frame.get("status").and_then(Value::as_array).cloned().unwrap_or_default();
    let zones: Vec<Value> = d
        .iter()
        .zip(s.iter())
        .map(|(mm, st)| zone(mm.as_i64().unwrap_or(0), st.as_u64().unwrap_or(0)))
        .collect();
    let nearest = zones.iter().filter_map(|z| z.get("mm").and_then(Value::as_i64)).min();
    json!({"t": "tof", "zones": zones, "nearest_mm": nearest, "rows": frame.get("rows"), "cols": frame.get("cols"), "seq": frame.get("seq")})
}

pub async fn stream(socket: PathBuf, tx: watch::Sender<Latest>, mut watchers: watch::Receiver<usize>) {
    loop {
        if watchers.wait_for(|n| *n > 0).await.map(|_| ()).is_err() {
            return;
        }
        tokio::select! {
            r = stream_once(&socket, &tx) => {
                if let Err(e) = r { tracing::debug!(error = %e, "tof stream ended"); }
                tx.send_replace(Latest::default());
                tokio::time::sleep(Duration::from_secs(2)).await;
            }
            _ = async { let _ = watchers.wait_for(|n| *n == 0).await; } => {}
        }
    }
}

async fn stream_once(socket: &PathBuf, tx: &watch::Sender<Latest>) -> std::io::Result<()> {
    let s = UnixStream::connect(socket).await?;
    let (r, mut w) = s.into_split();
    w.write_all(format!("{}\n", json!({"jsonrpc": "2.0", "id": 1, "method": "tof.stream", "params": {}})).as_bytes()).await?;
    let mut lines = BufReader::new(r).lines();
    loop {
        let line = tokio::time::timeout(Duration::from_secs(3), lines.next_line())
            .await
            .map_err(|_| std::io::Error::new(std::io::ErrorKind::TimedOut, "tofd silent"))??
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "tofd closed"))?;
        let Ok(m) = serde_json::from_str::<Value>(&line) else { continue };
        if m.get("method").and_then(Value::as_str) == Some("tof.frame") {
            tx.send_replace(Latest { value: Some(page_frame(&m["params"])), at: Some(Instant::now()) });
        } else if let Some(e) = m.get("error") {
            return Err(std::io::Error::other(format!("tofd refused: {e}")));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zones_and_nearest() {
        let f = json!({"rows": 2, "cols": 2, "seq": 7, "distance_mm": [300, 0, 120, 900], "status": [5, 255, 9, 4]});
        let p = page_frame(&f);
        assert_eq!(p["zones"][0]["kind"], "range");
        assert_eq!(p["zones"][1]["kind"], "none");
        assert_eq!(p["zones"][3]["kind"], "fail");
        assert_eq!(p["nearest_mm"], 120);
    }
}
