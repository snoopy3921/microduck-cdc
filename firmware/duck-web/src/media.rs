//! /media-ws: the camera's WebRTC signalling, relayed to mediad's signalling server on the duck itself.
//!
//! mediad runs GStreamer's webrtcsink with its own signalling server (welcome / list / startSession / peer /
//! endSession, JSON text frames). The page talks to it through this same-origin socket, so it needs no second
//! port open to the network and goes through our login. Only signalling passes here: the video itself flows
//! peer to peer, encoded by mediad's hardware encoder.
//!
//! The person boxes come from detectd, not mediad: while a page watches, this socket also subscribes to
//! detectd (`media.detect`, person only, [`SHOW_HZ`]) and sends each look down as a
//! `microduck.detections` frame of its own. detectd looks at the highest rate any subscriber asks, so
//! with Follow on the page sees Follow's own looks; the subscription ends with the page.

use axum::extract::ws::{CloseFrame, Message, WebSocket};
use axum::extract::{State, WebSocketUpgrade};
use axum::http::HeaderMap;
use axum::response::Response;
use duck_ipc_proto as proto;
use futures_util::{SinkExt, StreamExt};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::mpsc;
use tokio_tungstenite::tungstenite::Message as Up;

use crate::App;

pub const SIGNALLING: &str = "ws://127.0.0.1:8443";
pub const DETECTD: &str = "/run/detectd/detect.sock";
/// The page's own looks a second, with Follow off: enough to watch boxes by.
pub const SHOW_HZ: f64 = 15.0;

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
    let (boxes_tx, mut boxes_rx) = mpsc::channel::<String>(4);
    let looks = tokio::spawn(detections(boxes_tx));
    loop {
        tokio::select! {
            Some(b) = boxes_rx.recv() => if page_tx.send(Message::Text(b.into())).await.is_err() { break },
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
    looks.abort(); // its socket closes with it: detectd's end of stream is the unsubscribe
    let _ = up_tx.close().await;
}

/// detectd's looks, one page frame each, until the page goes. No detectd: nothing, the video still plays.
async fn detections(tx: mpsc::Sender<String>) {
    let Ok(Ok(stream)) = tokio::time::timeout(std::time::Duration::from_secs(2), tokio::net::UnixStream::connect(DETECTD)).await else {
        return;
    };
    let (read, mut write) = stream.into_split(); // `write` lives as long as this task: dropping it unsubscribes
    let params = proto::DetectParams { detectors: vec!["person".to_owned()], search_hz: SHOW_HZ, track_hz: SHOW_HZ };
    let req = serde_json::json!({"jsonrpc": "2.0", "id": 1, "method": proto::method::MEDIA_DETECT, "params": params});
    if write.write_all(format!("{req}\n").as_bytes()).await.is_err() {
        return;
    }
    let mut lines = BufReader::new(read).lines();
    while let Ok(Some(line)) = lines.next_line().await {
        let Some(frame) = page_frame(&line) else { continue };
        // a full queue is a slow page: drop this look, the next one is 1/30 s away
        if let Err(mpsc::error::TrySendError::Closed(_)) = tx.try_send(frame) {
            return;
        }
    }
}

/// One `media.detected` line as the page's frame; anything else (the subscription's answer) is `None`.
fn page_frame(line: &str) -> Option<String> {
    let m: serde_json::Value = serde_json::from_str(line).ok()?;
    if m.get("method")?.as_str()? != proto::method::MEDIA_DETECTED {
        return None;
    }
    let seen: proto::ObjectsSeen = serde_json::from_value(m.get("params")?.clone()).ok()?;
    let [width, height] = seen.frame;
    if width == 0 || height == 0 {
        return None; // a detector that is not running: no picture to draw on
    }
    let boxes: Vec<_> = seen
        .objects
        .iter()
        .map(|o| serde_json::json!({"x0": o.box_px[0], "y0": o.box_px[1], "x1": o.box_px[2], "y1": o.box_px[3], "score": o.score, "label": o.label}))
        .collect();
    Some(
        serde_json::json!({"type": "microduck.detections", "source": "detect", "width": width, "height": height,
            "hz": seen.hz, "took_ms": seen.took_ms, "boxes": boxes})
        .to_string(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_look_becomes_the_pages_boxes_and_the_answer_is_skipped() {
        assert_eq!(page_frame(r#"{"jsonrpc":"2.0","id":1,"result":null}"#), None);
        let line = r#"{"jsonrpc":"2.0","method":"media.detected","params":{"objects":[{"label":"person","score":0.8,
            "box_px":[12,958,294,1280],"ray":[0,0],"foot_ray":[0,0]}],"frame":[720,1280],"hz":30,"took_ms":17.5,"age_ms":60}}"#;
        let f: serde_json::Value = serde_json::from_str(&page_frame(&line.replace('\n', "")).unwrap()).unwrap();
        assert_eq!(f["type"], "microduck.detections");
        assert_eq!((f["width"].as_u64(), f["height"].as_u64()), (Some(720), Some(1280)));
        assert_eq!(f["boxes"][0]["y1"], 1280.0);
        assert_eq!(f["boxes"][0]["label"], "person");
    }

    #[test]
    fn a_detector_that_is_not_running_draws_nothing() {
        let line = r#"{"jsonrpc":"2.0","method":"media.detected","params":{"objects":[],"frame":[0,0],"missing":["duck: no"],"hz":2,"took_ms":0}}"#;
        assert_eq!(page_frame(line), None);
    }
}
