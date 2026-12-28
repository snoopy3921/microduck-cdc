//! Talking to robotd over its JSON-RPC socket: one-off calls, the state stream and a health poll.
//!
//! Every call opens its own connection. robotd answers a call in milliseconds, and a fresh
//! connection per call means one stuck answer can never hold up the next command (the stop
//! button above all).

use std::path::PathBuf;
use std::time::Duration;

use duck_ipc_proto::method;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;
use tokio::sync::watch;
use tokio::time::{Instant, timeout};

#[derive(Clone)]
pub struct Robotd {
    socket: PathBuf,
}

/// The latest of something robotd sent, and when it came.
#[derive(Clone, Default)]
pub struct Latest {
    pub value: Option<Value>,
    pub at: Option<Instant>,
}

impl Latest {
    pub fn fresh(&self, max_age: Duration) -> Option<&Value> {
        match (self.value.as_ref(), self.at) {
            (Some(v), Some(at)) if at.elapsed() <= max_age => Some(v),
            _ => None,
        }
    }
}

impl Robotd {
    pub fn new(socket: PathBuf) -> Self {
        Self { socket }
    }

    /// One request, answered. Err carries a sentence for the page.
    pub async fn call(&self, method: &str, params: Value, wait: Duration) -> Result<Value, String> {
        let work = async {
            let stream = UnixStream::connect(&self.socket)
                .await
                .map_err(|_| "robotd chưa chạy".to_string())?;
            let (read, mut write) = stream.into_split();
            let req = json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params});
            write
                .write_all(format!("{req}\n").as_bytes())
                .await
                .map_err(|e| format!("không gửi được cho robotd: {e}"))?;
            let mut lines = BufReader::new(read).lines();
            while let Some(line) = lines.next_line().await.map_err(|e| format!("robotd ngắt kết nối: {e}"))? {
                let Ok(msg) = serde_json::from_str::<Value>(&line) else { continue };
                if msg.get("id") != Some(&json!(1)) {
                    continue; // a notification
                }
                if let Some(err) = msg.get("error") {
                    let text = err.get("message").and_then(Value::as_str).unwrap_or("robotd từ chối");
                    return Err(text.to_string());
                }
                return Ok(msg.get("result").cloned().unwrap_or(Value::Null));
            }
            Err("robotd đóng kết nối mà không trả lời".to_string())
        };
        timeout(wait, work).await.unwrap_or_else(|_| Err("robotd không trả lời kịp".to_string()))
    }

    /// A notification: no answer wanted (robot.move is sent this way, 10 times a second).
    pub async fn notify(&self, method: &str, params: Value) -> Result<(), String> {
        let work = async {
            let mut stream = UnixStream::connect(&self.socket)
                .await
                .map_err(|_| "robotd chưa chạy".to_string())?;
            let msg = json!({"jsonrpc": "2.0", "method": method, "params": params});
            stream
                .write_all(format!("{msg}\n").as_bytes())
                .await
                .map_err(|e| format!("không gửi được cho robotd: {e}"))
        };
        timeout(Duration::from_secs(2), work).await.unwrap_or_else(|_| Err("robotd không nhận kịp".to_string()))
    }

    /// Keep `tx` holding robotd's latest robot.state, reconnecting forever.
    pub async fn stream_state(self, hz: u32, tx: watch::Sender<Latest>) {
        loop {
            if let Err(e) = self.stream_once(hz, &tx).await {
                tracing::debug!(error = %e, "state stream ended");
            }
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
    }

    async fn stream_once(&self, hz: u32, tx: &watch::Sender<Latest>) -> Result<(), String> {
        let stream = UnixStream::connect(&self.socket).await.map_err(|e| e.to_string())?;
        let (read, mut write) = stream.into_split();
        let req = json!({"jsonrpc": "2.0", "id": 1, "method": method::ROBOT_SUBSCRIBE, "params": {"hz": hz}});
        write.write_all(format!("{req}\n").as_bytes()).await.map_err(|e| e.to_string())?;
        let mut lines = BufReader::new(read).lines();
        loop {
            // robotd sends `hz` states a second; three seconds of silence means it is gone
            let line = match timeout(Duration::from_secs(3), lines.next_line()).await {
                Ok(Ok(Some(line))) => line,
                Ok(Ok(None)) => return Err("closed".into()),
                Ok(Err(e)) => return Err(e.to_string()),
                Err(_) => return Err("silent for 3 s".into()),
            };
            let Ok(msg) = serde_json::from_str::<Value>(&line) else { continue };
            if msg.get("method").and_then(Value::as_str) == Some(method::ROBOT_STATE) {
                if let Some(params) = msg.get("params") {
                    tx.send_replace(Latest { value: Some(params.clone()), at: Some(Instant::now()) });
                }
            }
        }
    }

    /// Keep `tx` holding robot.health, asked once a second.
    pub async fn poll_health(self, tx: watch::Sender<Latest>) {
        let mut tick = tokio::time::interval(Duration::from_secs(1));
        loop {
            tick.tick().await;
            if let Ok(v) = self.call(method::ROBOT_HEALTH, Value::Null, Duration::from_secs(2)).await {
                tx.send_replace(Latest { value: Some(v), at: Some(Instant::now()) });
            }
        }
    }
}
