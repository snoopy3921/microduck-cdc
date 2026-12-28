//! /api/config: the Config, Servo and Action tabs' settings, through microduck-cdc-config.
//!
//! That tool edits root-owned files (robotd.toml, the camera drop-in, the calibration) and
//! restarts what has to be restarted; duck-web runs as radxa and may call only its `set` verb
//! through sudo, which is the whole of its root access.

use axum::Json;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde_json::{Value, json};
use tokio::io::AsyncWriteExt;
use tokio::process::Command;

use crate::App;

const TOOL: &str = "/usr/local/sbin/microduck-cdc-config";

pub async fn run(verb: &str, change: Option<&Value>) -> Value {
    let mut cmd = if verb == "get" {
        Command::new(TOOL)
    } else {
        let mut c = Command::new("sudo");
        c.args(["-n", TOOL]);
        c
    };
    cmd.arg(verb).stdin(std::process::Stdio::piped()).stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped());
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return json!({"ok": false, "error": format!("Không chạy được phần chỉnh cấu hình: {e}")}),
    };
    if let (Some(mut stdin), Some(change)) = (child.stdin.take(), change) {
        let _ = stdin.write_all(change.to_string().as_bytes()).await;
    }
    match tokio::time::timeout(std::time::Duration::from_secs(130), child.wait_with_output()).await {
        Ok(Ok(out)) => serde_json::from_slice(&out.stdout)
            .unwrap_or_else(|_| json!({"ok": false, "error": format!("Phần chỉnh cấu hình trả lời lạ: {}", String::from_utf8_lossy(&out.stderr).chars().take(200).collect::<String>())})),
        Ok(Err(e)) => json!({"ok": false, "error": format!("Lỗi khi chạy phần chỉnh cấu hình: {e}")}),
        Err(_) => json!({"ok": false, "error": "Phần chỉnh cấu hình chạy quá lâu"}),
    }
}

fn answer(v: Value) -> Response {
    let code = if v.get("ok") == Some(&json!(true)) { StatusCode::OK } else { StatusCode::CONFLICT };
    (code, [(header::CACHE_CONTROL, "no-store")], Json(v)).into_response()
}

pub async fn get(State(app): State<App>, headers: HeaderMap) -> Response {
    if app.auth.session_of(&headers).is_none() {
        return (StatusCode::UNAUTHORIZED, Json(json!({"ok": false, "error": "Hãy đăng nhập lại."}))).into_response();
    }
    answer(run("get", None).await)
}

pub async fn set(State(app): State<App>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if let Err(r) = app.auth.check_post(&headers) {
        return r;
    }
    let (Some(key), Some(value)) = (body.get("key"), body.get("value")) else {
        return (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": "Yêu cầu không hợp lệ."}))).into_response();
    };
    let change = json!({"key": key, "value": value});
    let result = run("set", Some(&change)).await;
    let ok = result.get("ok") == Some(&json!(true));
    tracing::info!(%key, %value, ok, "config set");
    answer(result)
}
