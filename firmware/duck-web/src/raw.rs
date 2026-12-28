//! robot.rawSubscribe: robotd's raw stream, for the per-servo table on the Servo tab.
//!
//! Wire (robotd raw_codec.rs, schema r17.raw.v1): after the JSON answer line, records of
//! u32-LE length, u8 kind, then JSON (kind 1) or a tagged tree (kinds 2 and 4). Tree tags:
//! 0 null, 1 false, 2 true, 3 i64, 4 u64, 5 f64 (8 bytes LE each), 6 string (u32 length +
//! UTF-8), 7 array (u32 count + values), 8 map (u32 count + [untagged key string, value]).

use std::path::PathBuf;
use std::time::Duration;

use duck_ipc_proto::method;
use serde_json::{Map, Number, Value, json};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;
use tokio::sync::watch;
use tokio::time::Instant;

use crate::robotd::Latest;

const MAX_RECORD: usize = 8 * 1024 * 1024;

struct Reader<'a> {
    b: &'a [u8],
    i: usize,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Option<&[u8]> {
        let s = self.b.get(self.i..self.i + n)?;
        self.i += n;
        Some(s)
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn word(&mut self) -> Option<[u8; 8]> {
        self.take(8)?.try_into().ok()
    }
    fn text(&mut self) -> Option<String> {
        let n = self.u32()? as usize;
        Some(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn value(&mut self, depth: u32) -> Option<Value> {
        if depth > 64 {
            return None;
        }
        let tag = *self.take(1)?.first()?;
        Some(match tag {
            0 => Value::Null,
            1 => Value::Bool(false),
            2 => Value::Bool(true),
            3 => json!(i64::from_le_bytes(self.word()?)),
            4 => json!(u64::from_le_bytes(self.word()?)),
            5 => Number::from_f64(f64::from_le_bytes(self.word()?)).map(Value::Number).unwrap_or(Value::Null),
            6 => Value::String(self.text()?),
            7 => {
                let n = self.u32()?;
                let mut a = Vec::with_capacity(n.min(4096) as usize);
                for _ in 0..n {
                    a.push(self.value(depth + 1)?);
                }
                Value::Array(a)
            }
            8 => {
                let n = self.u32()?;
                let mut m = Map::new();
                for _ in 0..n {
                    let k = self.text()?;
                    m.insert(k, self.value(depth + 1)?);
                }
                Value::Object(m)
            }
            _ => return None,
        })
    }
}

/// One record's body (after the length) to JSON.
pub fn decode(body: &[u8]) -> Option<Value> {
    let (&kind, rest) = body.split_first()?;
    if kind == 1 {
        return serde_json::from_slice(rest).ok();
    }
    let mut r = Reader { b: rest, i: 0 };
    r.value(0)
}

/// Keep `tx` holding the latest `bus` section robotd streams (servo rows and bus counters), but only
/// while some page watches the servo table (`watchers` > 0): the raw stream is 50 big records a second,
/// and decoding it for nobody cost a quarter of a core on the duck.
pub async fn stream_bus(socket: PathBuf, tx: watch::Sender<Latest>, mut watchers: watch::Receiver<usize>) {
    loop {
        if watchers.wait_for(|n| *n > 0).await.map(|_| ()).is_err() {
            return;
        }
        tokio::select! {
            r = stream_once(&socket, &tx) => {
                if let Err(e) = r { tracing::debug!(error = %e, "raw stream ended"); }
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
            _ = async { let _ = watchers.wait_for(|n| *n == 0).await; } => {}
        }
    }
}

async fn stream_once(socket: &PathBuf, tx: &watch::Sender<Latest>) -> Result<(), String> {
    let stream = UnixStream::connect(socket).await.map_err(|e| e.to_string())?;
    let (read, mut write) = stream.into_split();
    let req = json!({"jsonrpc": "2.0", "id": 1, "method": method::ROBOT_RAW_SUBSCRIBE, "params": {}});
    write.write_all(format!("{req}\n").as_bytes()).await.map_err(|e| e.to_string())?;
    let mut read = BufReader::new(read);
    let mut answer = String::new();
    read.read_line(&mut answer).await.map_err(|e| e.to_string())?;
    if !answer.contains("\"accepted\":true") {
        return Err(format!("refused: {}", answer.trim()));
    }
    let mut body = Vec::new();
    loop {
        let mut len = [0u8; 4];
        tokio::time::timeout(Duration::from_secs(3), read.read_exact(&mut len))
            .await
            .map_err(|_| "silent for 3 s".to_string())?
            .map_err(|e| e.to_string())?;
        let n = u32::from_le_bytes(len) as usize;
        if n > MAX_RECORD {
            return Err("record too large".into());
        }
        body.resize(n, 0);
        read.read_exact(&mut body).await.map_err(|e| e.to_string())?;
        if let Some(bus) = decode(&body).and_then(|mut v| v.get_mut("bus").map(Value::take)).filter(|b| !b.is_null()) {
            tx.send_replace(Latest { value: Some(bus), at: Some(Instant::now()) });
        }
    }
}

/// The Servo tab's rows: one per servo, from the latest bus section.
pub fn servo_rows(bus: &Value) -> Value {
    let by_id = bus.pointer("/device_communication/by_id");
    let rows: Vec<Value> = bus
        .pointer("/native/servo_observations/rows")
        .and_then(Value::as_array)
        .map(|rows| {
            rows.iter()
                .map(|r| {
                    let id = r.get("id").and_then(Value::as_u64).unwrap_or(0);
                    let comm = by_id.and_then(|b| b.get(id.to_string()));
                    let count = |k: &str| comm.and_then(|c| c.get(k)).and_then(Value::as_u64).unwrap_or(0);
                    json!({
                        "id": id,
                        "name": r.get("name"),
                        "fresh": r.get("responding").and_then(Value::as_bool).unwrap_or(false),
                        "raw": r.get("position_raw"),
                        "temp": r.get("temperature_c"),
                        "volt": r.get("volts"),
                        "load": r.get("load_raw"),
                        "comm": {"missed": count("missing") + count("timeout")},
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    json!({"t": "servo", "rows": rows})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_a_tagged_tree() {
        // {"a": [1u64, -2i64, 0.5, "x", null, true]}
        let mut b = vec![2u8, 8];
        b.extend(1u32.to_le_bytes());
        b.extend(1u32.to_le_bytes());
        b.push(b'a');
        b.push(7);
        b.extend(6u32.to_le_bytes());
        b.push(4);
        b.extend(1u64.to_le_bytes());
        b.push(3);
        b.extend((-2i64).to_le_bytes());
        b.push(5);
        b.extend(0.5f64.to_le_bytes());
        b.push(6);
        b.extend(1u32.to_le_bytes());
        b.push(b'x');
        b.push(0);
        b.push(2);
        assert_eq!(decode(&b), Some(json!({"a": [1, -2, 0.5, "x", null, true]})));
    }

    #[test]
    fn truncated_input_is_none() {
        assert_eq!(decode(&[2, 7, 5, 0, 0, 0]), None);
    }
}
