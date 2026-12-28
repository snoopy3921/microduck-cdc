//! /media-ws: the camera's WebRTC signalling, relayed to mediad's signalling server on the duck itself.
//!
//! mediad runs GStreamer's webrtcsink with its own signalling server (welcome / list / startSession / peer /
//! endSession, JSON text frames). The page talks to it through this same-origin socket, so it needs no second
//! port open to the network and goes through our login. Only signalling passes here: the video itself flows
//! peer to peer, encoded by mediad's hardware encoder, and the detection boxes ride its data channel.

use axum::extract::ws::{CloseFrame, Message, WebSocket};
use axum::extract::{State, WebSocketUpgrade};
use axum::http::HeaderMap;
use axum::response::Response;
use futures_util::{SinkExt, StreamExt};
use tokio_tungstenite::tungstenite::Message as Up;

use crate::App;

pub const SIGNALLING: &str = "ws://127.0.0.1:8443";

pub async fn ws(State(app): State<App>, headers: HeaderMap, upgrade: WebSocketUpgrade) -> Response {
    let authed = app.auth.session_of(&headers).is_some();
    upgrade.on_upgrade(move |socket| relay(socket, authed))
}

async fn close(mut socket: WebSocket, code: u16, reason: &str) {
    let _ = socket.send(Message::Close(Some(CloseFrame { code, reason: reason.to_owned().into() }))).await;
}

async fn relay(socket: WebSocket, authed: bool) {
    if !authed {
        return close(socket, 4401, "login").await;
    }
    let upstream = match tokio::time::timeout(std::time::Duration::from_secs(3), tokio_tungstenite::connect_async(SIGNALLING)).await {
        Ok(Ok((s, _))) => s,
        _ => return close(socket, 4404, "camera off").await, // mediad stopped: the page shows the camera as off
    };
    let (mut up_tx, mut up_rx) = upstream.split();
    let (mut page_tx, mut page_rx) = socket.split();
    loop {
        tokio::select! {
            m = page_rx.next() => match m {
                Some(Ok(Message::Text(t))) => if up_tx.send(Up::Text(t.as_str().into())).await.is_err() { break },
                Some(Ok(Message::Close(_))) | None | Some(Err(_)) => break,
                _ => {}
            },
            m = up_rx.next() => match m {
                Some(Ok(Up::Text(t))) => if page_tx.send(Message::Text(t.as_str().into())).await.is_err() { break },
                Some(Ok(Up::Close(_))) | None | Some(Err(_)) => {
                    let _ = page_tx.send(Message::Close(Some(CloseFrame { code: 1011, reason: "camera closed".into() }))).await;
                    break;
                }
                _ => {}
            },
        }
    }
    let _ = up_tx.close().await;
}
