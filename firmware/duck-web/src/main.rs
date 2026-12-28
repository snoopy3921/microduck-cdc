//! duck-web: our web page for the duck.
//!
//! Serves web/ and talks straight to robotd (/run/robotd.sock); nothing of the stock Studio.
//! Runs as radxa (group robot reaches robotd's socket); the few root-only changes go through
//! `sudo -n microduck-cdc-config set`, the same narrow rule the Config tab always used.

mod auth;
mod board;
mod config;
mod diary;
mod guard;
mod media;
mod raw;
mod robotd;
mod tof;
mod voice;
mod ws;

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use axum::Router;
use axum::extract::{State, WebSocketUpgrade};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{any, get};
use clap::Parser;
use tokio::sync::watch;
use tower_http::compression::CompressionLayer;
use tower_http::services::ServeDir;
use tower_http::set_header::SetResponseHeaderLayer;

#[derive(Parser)]
struct Args {
    /// Address to serve on.
    #[arg(long, default_value = "0.0.0.0:8000")]
    listen: SocketAddr,
    /// The page: index.html and its modules.
    #[arg(long, default_value = "/opt/robot/microduck-cdc/web/current/web")]
    web_dir: PathBuf,
    #[arg(long, default_value = "/run/robotd.sock")]
    robotd: PathBuf,
    #[arg(long, default_value = "/run/tofd/tof.sock")]
    tofd: PathBuf,
    /// "salt:sha256(salt+password)" in hex; no file means no password (LAN and Tailscale only).
    #[arg(long, default_value = "/etc/microduck-web/password")]
    password_file: PathBuf,
}

#[derive(Clone)]
pub struct App {
    pub name: String,
    pub robotd: robotd::Robotd,
    pub state: watch::Receiver<robotd::Latest>,
    pub health: watch::Receiver<robotd::Latest>,
    /// robotd's raw `bus` section: the Servo tab's per-servo rows
    pub bus: watch::Receiver<robotd::Latest>,
    /// how many pages watch the servo table; the raw stream runs only while this is above 0
    pub servo_watchers: Arc<watch::Sender<usize>>,
    /// the head ToF's latest frame, streamed from tofd while some page watches it
    pub tof: watch::Receiver<robotd::Latest>,
    pub tof_watchers: Arc<watch::Sender<usize>>,
    pub auth: Arc<auth::Auth>,
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();
    let args = Args::parse();
    let robotd = robotd::Robotd::new(args.robotd.clone());
    let (state_tx, state) = watch::channel(robotd::Latest::default());
    let (health_tx, health) = watch::channel(robotd::Latest::default());
    tokio::spawn(robotd.clone().stream_state(10, state_tx));
    tokio::spawn(robotd.clone().poll_health(health_tx));
    let (bus_tx, bus) = watch::channel(robotd::Latest::default());
    let (watchers_tx, watchers_rx) = watch::channel(0usize);
    tokio::spawn(raw::stream_bus(args.robotd.clone(), bus_tx, watchers_rx));
    let (tof_tx, tof) = watch::channel(robotd::Latest::default());
    let (tof_watch_tx, tof_watch_rx) = watch::channel(0usize);
    tokio::spawn(tof::stream(args.tofd.clone(), tof_tx, tof_watch_rx));
    tokio::spawn(guard::run());
    let name = std::fs::read_to_string("/etc/hostname").map(|s| s.trim().to_string()).unwrap_or_else(|_| "Microduck".into());
    let app = App { name, robotd, state, health, bus, servo_watchers: Arc::new(watchers_tx), tof, tof_watchers: Arc::new(tof_watch_tx), auth: Arc::new(auth::Auth::load(&args.password_file)) };

    let api = Router::new()
        .route("/api/session", get(auth::session))
        .route("/api/login", axum::routing::post(auth::login))
        .route("/api/config", get(config::get).post(config::set))
        // a diary file is up to ~40 000 rows of JSON: gzip makes it a few times smaller over Wi-Fi
        .route("/api/diary", get(diary::get).layer(CompressionLayer::new()))
        .route("/api/vosk", get(voice::get).post(voice::post))
        .route("/ws-voice", any(voice::ws))
        .route("/media-ws", any(media::ws))
        .route("/ws", any(ws_upgrade));
    // index.html and the modules change with every install: always ask again (cheap on a LAN)
    // three.js (1.3 MB) and the duck's meshes (2.9 MB) dominate the first load over the duck's Wi-Fi: serve the .gz
    // next to a file when there is one (meshes.bin.gz), gzip the rest on the fly
    let files = Router::new()
        .fallback_service(ServeDir::new(&args.web_dir).precompressed_gzip())
        .layer(CompressionLayer::new())
        .layer(SetResponseHeaderLayer::overriding(header::CACHE_CONTROL, HeaderValue::from_static("no-cache")));
    let router = api.merge(files).with_state(app);

    let listener = tokio::net::TcpListener::bind(args.listen).await.expect("cannot listen");
    tracing::info!(listen = %args.listen, web = %args.web_dir.display(), "duck-web serving");
    axum::serve(listener, router)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await
        .expect("server failed");
}

async fn ws_upgrade(State(app): State<App>, headers: HeaderMap, upgrade: WebSocketUpgrade) -> Response {
    if app.auth.session_of(&headers).is_none() {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    upgrade.on_upgrade(move |socket| ws::run(socket, app))
}
