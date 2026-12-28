//! /ws: the page's one live channel.
//!
//! Server → page: `hello` once, then `state` 10 times a second, and `result` for every `cmd`.
//! Page → server: `cmd {id, name, args}` and `hb` (ignored; the browser's own ping keeps the
//! socket alive). A page that drove the duck and goes away leaves it stopped, not walking.

use std::time::Duration;

use axum::extract::ws::{Message, WebSocket};
use duck_ipc_proto::method;
use serde_json::{Value, json};
use crate::App;
use crate::robotd::Latest;

const STATE_EVERY: Duration = Duration::from_millis(100);
/// The servo table, for zeroing: 5 a second is enough for its 2-second average.
const SERVO_EVERY: Duration = Duration::from_millis(200);
/// robotd sends 10 states a second; older than this and the duck counts as gone.
const STATE_MAX_AGE: Duration = Duration::from_secs(2);
const HEALTH_MAX_AGE: Duration = Duration::from_secs(5);

pub async fn run(mut socket: WebSocket, app: App) {
    let hello = json!({"t": "hello", "duck": {"label": app.name}});
    if socket.send(Message::Text(hello.to_string().into())).await.is_err() {
        return;
    }
    let mut tick = tokio::time::interval(STATE_EVERY);
    let mut servo_tick = tokio::time::interval(SERVO_EVERY);
    let mut drove = false;
    // each command runs on its own task, so a slow answer never holds up the state stream or the
    // stop button; answers come back here
    let (done_tx, mut done_rx) = tokio::sync::mpsc::unbounded_channel::<Value>();
    // the table goes only to a page that asked (the Servo tab sends {t: "watch", servo: true})
    let mut servo = false;
    // the ToF grid likewise ({t: "watch", tof: true} from the Tổng quan tab); sent when a new frame came
    let mut tof = false;
    let mut tof_seq = Value::Null;
    let mut ticks: u64 = 0;
    loop {
        tokio::select! {
            _ = tick.tick() => {
                let st = compose(&app.state.borrow(), &app.health.borrow());
                if socket.send(Message::Text(st.to_string().into())).await.is_err() { break; }
                ticks += 1;
                // the grid 5 times a second: each frame re-renders the whole overview on a phone
                if tof && ticks % 2 == 0 {
                    let frame = app.tof.borrow().fresh(Duration::from_secs(1)).cloned();
                    let frame = match frame {
                        Some(f) if f.get("seq") != Some(&tof_seq) => { tof_seq = f["seq"].clone(); f }
                        Some(_) => continue,
                        None => json!({"t": "tof", "zones": null}),
                    };
                    if socket.send(Message::Text(frame.to_string().into())).await.is_err() { break; }
                }
            }
            _ = servo_tick.tick(), if servo => {
                let bus = app.bus.borrow().fresh(STATE_MAX_AGE).map(crate::raw::servo_rows);
                if let Some(rows) = bus {
                    if socket.send(Message::Text(rows.to_string().into())).await.is_err() { break; }
                }
            }
            msg = socket.recv() => {
                let Some(Ok(msg)) = msg else { break };
                let Message::Text(text) = msg else { continue };
                let Ok(m) = serde_json::from_str::<Value>(&text) else { continue };
                if m.get("t").and_then(Value::as_str) == Some("watch") {
                    if let Some(want) = m.get("servo").and_then(Value::as_bool) && want != servo {
                        servo = want;
                        app.servo_watchers.send_modify(|n| if want { *n += 1 } else { *n = n.saturating_sub(1) });
                    }
                    if let Some(want) = m.get("tof").and_then(Value::as_bool) && want != tof {
                        tof = want;
                        tof_seq = Value::Null;
                        app.tof_watchers.send_modify(|n| if want { *n += 1 } else { *n = n.saturating_sub(1) });
                    }
                    continue;
                }
                if m.get("t").and_then(Value::as_str) != Some("cmd") { continue; }
                let id = m.get("id").cloned().unwrap_or(Value::Null);
                let name = m.get("name").and_then(Value::as_str).unwrap_or("").to_string();
                let args = m.get("args").cloned().unwrap_or(json!({}));
                if name == "move" { drove = true; }
                let (app, done_tx) = (app.clone(), done_tx.clone());
                tokio::spawn(async move {
                    let answer = match command(&app, &name, &args).await {
                        Ok(data) => json!({"t": "result", "id": id, "ok": true, "data": data}),
                        Err(error) => json!({"t": "result", "id": id, "ok": false, "error": error}),
                    };
                    let _ = done_tx.send(answer);
                });
            }
            Some(answer) = done_rx.recv() => {
                if socket.send(Message::Text(answer.to_string().into())).await.is_err() { break; }
            }
        }
    }
    if servo {
        app.servo_watchers.send_modify(|n| *n = n.saturating_sub(1));
    }
    if tof {
        app.tof_watchers.send_modify(|n| *n = n.saturating_sub(1));
    }
    if drove {
        let _ = app.robotd.call(method::ROBOT_STOP, Value::Null, Duration::from_secs(2)).await;
    }
}

async fn command(app: &App, name: &str, args: &Value) -> Result<Value, String> {
    let r = &app.robotd;
    let wait = Duration::from_secs(5);
    let f = |k: &str| args.get(k).and_then(Value::as_f64).unwrap_or(0.0);
    match name {
        // the stop button: cut torque on all 15 servos
        "relax" => r.call(method::ROBOT_RELAX, Value::Null, wait).await,
        // power the joints and go to the home pose, no policy
        "stand" => r.call(method::ROBOT_INIT, Value::Null, Duration::from_secs(20)).await,
        // the walk policy on: it gets up by itself from any side, then balances
        "walk" => r.call(method::ROBOT_ENABLE, json!({"on": true}), Duration::from_secs(20)).await,
        "skill" => {
            let skill = args.get("name").and_then(Value::as_str).ok_or("thiếu tên động tác")?;
            r.call(method::ROBOT_DO, json!({"skill": skill}), wait).await
        }
        "skills" => r.call(method::ROBOT_SKILLS, Value::Null, wait).await,
        "move" => {
            let (vx, vy, vyaw) = (f("vx"), f("vy"), f("vyaw"));
            if ![vx, vy, vyaw].iter().all(|v| v.is_finite() && v.abs() <= 3.0) {
                return Err("tốc độ không hợp lệ".into());
            }
            r.notify(method::ROBOT_MOVE, json!({"vx": vx, "vy": vy, "vyaw": vyaw})).await.map(|_| Value::Null)
        }
        "stop" => r.call(method::ROBOT_STOP, Value::Null, wait).await,
        _ => Err(format!("không có lệnh {name}")),
    }
}

/// The `state` message the page draws from.
pub fn compose(state: &Latest, health: &Latest) -> Value {
    let at = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0);
    let h = health.fresh(HEALTH_MAX_AGE);
    let cpu = board(h);
    let Some(s) = state.fresh(STATE_MAX_AGE) else {
        return json!({"t": "state", "at": at, "posture": "absent", "estop": {"state": "unavailable"}, "cpu": cpu, "pad": {"known": false}});
    };
    let safety = s.get("safety").cloned().unwrap_or(Value::Null);
    let limp = safety.get("limp").and_then(Value::as_bool).unwrap_or(false);
    let policy = s.get("policy").and_then(Value::as_str).unwrap_or("");
    let speed: f64 = s
        .pointer("/movement/applied")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_f64).map(f64::abs).sum())
        .unwrap_or(0.0);
    let posture = if limp {
        "limp"
    } else {
        match policy {
            "held" | "" => "holding",
            "walk" if speed > 0.01 => "walking",
            "walk" | "stand" => "policy",
            _ => "skill",
        }
    };
    let gravity = safety.get("gravity").cloned().unwrap_or(Value::Null);
    json!({
        "t": "state",
        "at": at,
        "posture": posture,
        "policy": policy,
        "fallen": safety.get("fallen"),
        "joints": s.get("joints"),
        "gravity": gravity,
        "tilt_deg": tilt_deg(&gravity),
        "movement": s.get("movement"),
        "estop": {"state": if limp { "confirmed" } else { "armed" }},
        "battery": battery(h),
        "servos": servos(h),
        "imu": {"status": imu_status(h)},
        "cpu": cpu,
        "pad": {"known": false},
    })
}

/// Angle between the trunk's measured gravity and upright (gravity along trunk -z), degrees.
fn tilt_deg(g: &Value) -> Option<f64> {
    let v: Vec<f64> = g.as_array()?.iter().filter_map(Value::as_f64).collect();
    let [x, y, z] = v[..] else { return None };
    let n = (x * x + y * y + z * z).sqrt();
    (n > 1e-6).then(|| (-z / n).clamp(-1.0, 1.0).acos().to_degrees())
}

fn battery(h: Option<&Value>) -> Value {
    let Some(b) = h.and_then(|h| h.get("battery")).filter(|b| !b.is_null()) else { return Value::Null };
    let pct = b.get("percent").and_then(Value::as_f64);
    json!({
        "volts": b.get("volts"),
        "pct": pct,
        "warn": pct.is_some_and(|p| p < 25.0),
        "red": pct.is_some_and(|p| p < 10.0),
    })
}

fn servos(h: Option<&Value>) -> Value {
    let Some(h) = h else { return Value::Null };
    let missing: Vec<Value> = h.pointer("/bus/missing").and_then(Value::as_array).cloned().unwrap_or_default();
    let hottest = h.get("motors").filter(|m| !m.is_null()).map(|m| json!({"c": m.get("max_c"), "name": m.get("hottest")}));
    json!({"online": 15usize.saturating_sub(missing.len()), "total": 15, "stale": missing, "hottest": hottest})
}

fn imu_status(h: Option<&Value>) -> Option<&'static str> {
    let imu = h?.get("imu").filter(|i| !i.is_null())?;
    let flag = |k: &str| imu.get(k).and_then(Value::as_bool).unwrap_or(false);
    let stale = imu.get("consecutive_stale_blocks").and_then(Value::as_u64).unwrap_or(0);
    Some(if flag("missing") {
        "missing"
    } else if stale > 0 {
        "frozen"
    } else if flag("ready") {
        "ok"
    } else {
        "unverified"
    })
}

/// Board temperature: robotd's when it has one, else the hottest thermal zone.
fn board(h: Option<&Value>) -> Value {
    let c = h.and_then(|h| h.get("cpu_temp_c")).and_then(Value::as_f64).or_else(crate::board::hottest_c);
    let throttled = h
        .and_then(|h| h.pointer("/cpu_throttle/level"))
        .and_then(Value::as_u64)
        .map(|l| l > 0)
        .unwrap_or_else(crate::board::throttled);
    json!({"c": c, "throttled": throttled, "hot": c.is_some_and(|c| c >= 75.0)})
}
