//! /api/diary for the Nhật ký tab: reads the files diary/diary.py writes, one JSON row a line, one file a boot.
//! No `file`: the list, newest first, with how each boot ended. `?file=NAME`: that file's rows (the last
//! MAX_ROWS, plus its boot rows). Read-only.

use std::collections::HashMap;
use std::io::{BufRead, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use axum::Json;
use axum::extract::{Query, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde_json::{Value, json};

use crate::App;

const DIR: &str = "/var/lib/microduck-cdc-diary";
const MAX_ROWS: usize = 40_000; // about 11 hours at one row a second

fn valid_name(name: &str) -> bool {
    // 20261228-201600-1a2b3c4d.jsonl
    let b = name.as_bytes();
    b.len() == 30
        && name.ends_with(".jsonl")
        && b[..8].iter().all(u8::is_ascii_digit)
        && b[8] == b'-'
        && b[9..15].iter().all(u8::is_ascii_digit)
        && b[15] == b'-'
        && b[16..24].iter().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(c))
}

fn boot_id() -> String {
    std::fs::read_to_string("/proc/sys/kernel/random/boot_id").map(|s| s.trim().chars().take(8).collect()).unwrap_or_default()
}

fn first_row(path: &Path) -> Value {
    let Ok(f) = std::fs::File::open(path) else { return Value::Null };
    std::io::BufReader::new(f).lines().map_while(Result::ok).find_map(|l| serde_json::from_str(&l).ok()).unwrap_or(Value::Null)
}

fn last_row(path: &Path) -> Value {
    let Ok(mut f) = std::fs::File::open(path) else { return Value::Null };
    let len = f.metadata().map(|m| m.len()).unwrap_or(0);
    let _ = f.seek(SeekFrom::Start(len.saturating_sub(4096)));
    let mut tail = String::new();
    let mut buf = Vec::new();
    if f.read_to_end(&mut buf).is_ok() {
        tail = String::from_utf8_lossy(&buf).into_owned();
    }
    // the last line can be cut by a power loss: take the last one that parses
    tail.lines().rev().find_map(|l| serde_json::from_str(l).ok()).unwrap_or(Value::Null)
}

fn listing(dir: &Path) -> Value {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return json!({"ok": false, "error": "Vịt chưa cài nhật ký (deploy/diary.sh install)."});
    };
    let now = boot_id();
    let mut names: Vec<String> = entries.filter_map(|e| e.ok()?.file_name().into_string().ok()).filter(|n| valid_name(n)).collect();
    names.sort_unstable_by(|a, b| b.cmp(a));
    let files: Vec<Value> = names
        .iter()
        .map(|name| {
            let path: PathBuf = dir.join(name);
            let (first, last) = (first_row(&path), last_row(&path));
            let ended = if !now.is_empty() && name.ends_with(&format!("-{now}.jsonl")) {
                "running"
            } else if last.get("k").and_then(Value::as_str) == Some("stop") {
                "stop"
            } else {
                "cut"
            };
            json!({"name": name, "bytes": std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0),
                   "start": first.get("w"), "end": last.get("w"), "up_end": last.get("up"), "ended": ended})
        })
        .collect();
    json!({"ok": true, "files": files})
}

fn read(dir: &Path, name: &str) -> Value {
    if !valid_name(name) {
        return json!({"ok": false, "error": "Tên file không hợp lệ."});
    }
    let Ok(f) = std::fs::File::open(dir.join(name)) else {
        return json!({"ok": false, "error": "Không có file này."});
    };
    let mut rows: Vec<Value> =
        std::io::BufReader::new(f).lines().map_while(Result::ok).filter_map(|l| serde_json::from_str(&l).ok()).collect();
    let mut skipped = 0;
    if rows.len() > MAX_ROWS {
        skipped = rows.len() - MAX_ROWS;
        let tail = rows.split_off(skipped);
        rows.retain(|r| r.get("k").and_then(Value::as_str) == Some("boot"));
        rows.extend(tail);
    }
    json!({"ok": true, "name": name, "rows": rows, "skipped": skipped})
}

pub async fn get(State(app): State<App>, headers: HeaderMap, Query(q): Query<HashMap<String, String>>) -> Response {
    let no_store = [(header::CACHE_CONTROL, "no-store")];
    if app.auth.session_of(&headers).is_none() {
        return (StatusCode::UNAUTHORIZED, no_store, Json(json!({"ok": false, "error": "Hãy đăng nhập lại."}))).into_response();
    }
    let file = q.get("file").cloned();
    let result = tokio::task::spawn_blocking(move || match file {
        Some(name) => read(Path::new(DIR), &name),
        None => listing(Path::new(DIR)),
    })
    .await
    .unwrap_or_else(|_| json!({"ok": false, "error": "Lỗi khi đọc nhật ký."}));
    let code = if result.get("ok") == Some(&json!(true)) { StatusCode::OK } else { StatusCode::NOT_FOUND };
    (code, no_store, Json(result)).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names() {
        assert!(valid_name("20261228-201600-1a2b3c4d.jsonl"));
        assert!(!valid_name("../../etc/passwd"));
        assert!(!valid_name("20261228-201600-1a2b3c4X.jsonl"));
    }

    #[test]
    fn list_and_read() {
        let dir = std::env::temp_dir().join(format!("duck-web-diary-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("20261228-201600-00000000.jsonl"), "{\"k\":\"boot\",\"w\":1}\n{\"k\":\"s\",\"w\":2,\"up\":3}\n{\"k\":\"stop\",\"w\":4,\"up\":5}\n{\"cut").unwrap();
        let l = listing(&dir);
        assert_eq!(l["files"][0]["ended"], "stop");
        assert_eq!(l["files"][0]["end"], 4);
        let r = read(&dir, "20261228-201600-00000000.jsonl");
        assert_eq!(r["rows"].as_array().unwrap().len(), 3);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
