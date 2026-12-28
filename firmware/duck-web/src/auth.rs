//! Optional password, cookie sessions and a CSRF token for every POST.
//!
//! No password file: the page is open (the duck is reached over its LAN or Tailscale), but
//! POSTs still need the CSRF token from /api/session, so another site cannot drive the duck
//! through the browser of someone who has the page open.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;

use axum::Json;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::App;

const COOKIE: &str = "duck_web";

pub struct Auth {
    /// (salt, sha256(salt + password)), both hex
    password: Option<(String, String)>,
    /// session token -> its CSRF token
    sessions: Mutex<HashMap<String, String>>,
    /// the CSRF token when there is no password
    open_csrf: String,
}

fn random_hex() -> String {
    let mut b = [0u8; 16];
    if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
        let _ = std::io::Read::read_exact(&mut f, &mut b);
    }
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn hash(salt: &str, password: &str) -> String {
    Sha256::digest(format!("{salt}{password}")).iter().map(|x| format!("{x:02x}")).collect()
}

impl Auth {
    pub fn load(path: &Path) -> Self {
        let password = std::fs::read_to_string(path).ok().and_then(|s| {
            let (salt, h) = s.trim().split_once(':')?;
            Some((salt.to_string(), h.to_string()))
        });
        if password.is_none() {
            tracing::info!(file = %path.display(), "no password file: the page is open");
        }
        Self { password, sessions: Mutex::new(HashMap::new()), open_csrf: random_hex() }
    }

    /// The CSRF token of the caller's session, or None when it has to log in.
    pub fn session_of(&self, headers: &HeaderMap) -> Option<String> {
        if self.password.is_none() {
            return Some(self.open_csrf.clone());
        }
        let token = headers
            .get_all(header::COOKIE)
            .iter()
            .filter_map(|v| v.to_str().ok())
            .flat_map(|v| v.split(';'))
            .filter_map(|kv| kv.trim().split_once('='))
            .find(|(k, _)| *k == COOKIE)
            .map(|(_, v)| v.to_string())?;
        self.sessions.lock().unwrap().get(&token).cloned()
    }

    /// For POST handlers: a session and its CSRF token in X-CSRF, or the answer to send back.
    pub fn check_post(&self, headers: &HeaderMap) -> Result<(), Response> {
        let Some(csrf) = self.session_of(headers) else {
            return Err((StatusCode::UNAUTHORIZED, Json(json!({"ok": false, "error": "Hãy đăng nhập lại."}))).into_response());
        };
        if headers.get("x-csrf").and_then(|v| v.to_str().ok()) != Some(csrf.as_str()) {
            return Err((StatusCode::FORBIDDEN, Json(json!({"ok": false, "error": "Trang đã cũ, hãy tải lại."}))).into_response());
        }
        Ok(())
    }
}

pub async fn session(State(app): State<App>, headers: HeaderMap) -> Response {
    match app.auth.session_of(&headers) {
        Some(csrf) => Json(json!({"ok": true, "csrf": csrf, "open": app.auth.password.is_none()})).into_response(),
        None => (StatusCode::UNAUTHORIZED, Json(json!({"ok": false, "error": "Cần đăng nhập"}))).into_response(),
    }
}

pub async fn login(State(app): State<App>, Json(body): Json<Value>) -> Response {
    let Some((salt, want)) = app.auth.password.as_ref() else {
        return Json(json!({"ok": true})).into_response();
    };
    let given = body.get("password").and_then(Value::as_str).unwrap_or("");
    if hash(salt, given) != *want {
        tokio::time::sleep(std::time::Duration::from_millis(500)).await; // slow down guessing
        return (StatusCode::UNAUTHORIZED, Json(json!({"ok": false, "error": "Sai mật khẩu"}))).into_response();
    }
    let token = random_hex();
    app.auth.sessions.lock().unwrap().insert(token.clone(), random_hex());
    let cookie = format!("{COOKIE}={token}; Path=/; HttpOnly; SameSite=Strict; Max-Age=2592000");
    ([(header::SET_COOKIE, cookie)], Json(json!({"ok": true}))).into_response()
}
