//! The Vosk tab: /api/vosk and /ws-voice, both relayed to duck-voice (voice/duck_voice.py) on its socket.
//! One JSON request a line, one JSON answer a line; `subscribe` turns the connection into its event stream.

use std::time::Duration;

use axum::Json;
use axum::extract::ws::{CloseFrame, Message, WebSocket};
use axum::extract::{Query, State, WebSocketUpgrade};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;

use crate::App;

const SOCKET: &str = "/run/duck-voice/voice.sock";

async fn call(request: Value, timeout: Duration) -> Value {
    let run = async {
        let mut s = UnixStream::connect(SOCKET).await?;
        s.write_all(format!("{request}\n").as_bytes()).await?;
        let mut line = String::new();
        BufReader::new(s).take(4_000_000).read_line(&mut line).await?;
        Ok::<_, std::io::Error>(line)
    };
    match tokio::time::timeout(timeout, run).await {
        Ok(Ok(line)) => serde_json::from_str(&line).unwrap_or_else(|_| json!({"ok": false, "error": "duck-voice trả lời lạ."})),
        Ok(Err(e)) if e.kind() == std::io::ErrorKind::NotFound => json!({"ok": false, "error": "Vịt chưa cài duck-voice (deploy/voice.sh)."}),
        Ok(Err(e)) => json!({"ok": false, "error": format!("Không nói chuyện được với duck-voice: {e}")}),
        Err(_) => json!({"ok": false, "error": "duck-voice không trả lời."}),
    }
}

pub async fn get(State(app): State<App>, headers: HeaderMap) -> Response {
    if app.auth.session_of(&headers).is_none() {
        return (StatusCode::UNAUTHORIZED, Json(json!({"ok": false, "error": "Hãy đăng nhập lại."}))).into_response();
    }
    let r = call(json!({"method": "status"}), Duration::from_secs(5)).await;
    ([(header::CACHE_CONTROL, "no-store")], Json(r)).into_response()
}

pub async fn post(State(app): State<App>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if let Err(r) = app.auth.check_post(&headers) {
        return r;
    }
    let req = match body.get("action").and_then(Value::as_str) {
        Some("config") if body.get("config").is_some() => json!({"method": "config.set", "config": body["config"]}),
        Some("brain") if body.get("config").is_some() => json!({"method": "brain.config", "config": body["config"]}),
        Some("say") if body.get("text").is_some_and(Value::is_string) => json!({"method": "say", "text": body["text"]}),
        _ => return (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": "Yêu cầu không hợp lệ."}))).into_response(),
    };
    let r = call(req, Duration::from_secs(40)).await;
    let code = if r.get("ok") == Some(&json!(true)) { StatusCode::OK } else { StatusCode::CONFLICT };
    (code, [(header::CACHE_CONTROL, "no-store")], Json(r)).into_response()
}

pub async fn ws(
    State(app): State<App>,
    headers: HeaderMap,
    Query(q): Query<std::collections::HashMap<String, String>>,
    upgrade: WebSocketUpgrade,
) -> Response {
    let authed = app.auth.session_of(&headers).is_some();
    let audio = q.get("audio").map(String::as_str) == Some("1");
    upgrade.on_upgrade(move |socket| relay(socket, authed, audio))
}

async fn close(mut socket: WebSocket, code: u16, reason: &str) {
    let _ = socket.send(Message::Close(Some(CloseFrame { code, reason: reason.to_owned().into() }))).await;
}

/// The page's live feed: duck-voice's events (level, speech, text, wake, brain; pcm with ?audio=1), line for line.
async fn relay(mut socket: WebSocket, authed: bool, audio: bool) {
    if !authed {
        return close(socket, 4401, "login").await;
    }
    let stream = match UnixStream::connect(SOCKET).await {
        Ok(s) => s,
        Err(_) => {
            let _ = socket.send(Message::Text(json!({"t": "error", "error": "Vịt chưa chạy duck-voice (deploy/voice.sh)."}).to_string().into())).await;
            return close(socket, 1011, "no duck-voice").await;
        }
    };
    let (read, mut write) = stream.into_split();
    if write.write_all(format!("{}\n", json!({"method": "subscribe", "audio": audio})).as_bytes()).await.is_err() {
        return close(socket, 1011, "no duck-voice").await;
    }
    let mut lines = BufReader::with_capacity(1 << 20, read).lines();
    loop {
        tokio::select! {
            line = lines.next_line() => match line {
                Ok(Some(l)) => if socket.send(Message::Text(l.into())).await.is_err() { break },
                _ => { close(socket, 1011, "duck-voice closed").await; return; }
            },
            msg = socket.recv() => match msg {
                Some(Ok(Message::Close(_))) | None | Some(Err(_)) => break,
                _ => {} // the page sends nothing useful
            },
        }
    }
}
