//! mediad (microduck-cdc): the camera over WebRTC, with the sensor's whole field of view.
//!
//! Pollen's mediad pins the IMX219 to its 1920x1080 mode, a centre crop that is 44 % of the full
//! picture's width and 59 % of its height. This one asks `imx219_cdc` (firmware/imx219_cdc) for its
//! 2x2 binned 1640x1232 mode, which reads the whole sensor at 30 fps, and has the ISP scale that whole
//! picture down for both of its paths:
//!
//! - the **main path** (`/dev/video0`), at `--width`x`--height` (4:3), goes raw into `webrtcsink`,
//!   whose own signalling server is on `--port` (8443, as before, so duck-web's `/media-ws` relay and
//!   the page are unchanged) and which encodes per viewer with the hardware H.264 encoder;
//! - the **self path** (`/dev/video1`) is left cropped to the whole picture for `detectd`, which asks
//!   its own size of it.
//!
//! GStreamer runs in this process ([`gst`], dlopened), as in Pollen's, because two things need its
//! signals: `encoder-setup`, to make `mpph264enc` encode Constrained Baseline with SPS/PPS on every
//! IDR (its default, High with headers once, is what browsers and webrtcsink's own codec discovery
//! refuse), and `consumer-added`, to turn libnice's UPnP off — it searched for a router to open ports
//! on all through a session and cost 45 % of a core, for nothing on a LAN or Tailscale.
//!
//! A third branch scales the picture to [`METER_W`]x[`METER_H`] at [`METER_HZ`] into an appsink,
//! where [`meter`] reads its mean luma and steers the sensor's exposure and gains with `detectd`'s
//! own [`exposure::step`]: the sensor has no auto exposure, and rkaiq (which does the colour) does
//! not steer it. `/run/mediad/capture.json` says `"active": true` while that runs, which is how
//! `detectd` knows to keep its hands off.
//!
//! What the page needs to show the picture upright travels in the producer's `meta`
//! (`rotate`, `width`, `height`), which the signalling server's `list` hands every viewer.
//!
//! When the pipeline ends, for whatever reason, this exits non-zero and systemd starts it again.

#[allow(dead_code)]
#[path = "../../detectd/src/exposure.rs"]
mod exposure;
mod gst;
#[allow(dead_code)]
#[path = "../../detectd/src/v4l2.rs"]
mod v4l2;

use std::ffi::{CStr, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::sync::atomic::{AtomicUsize, Ordering};

use clap::Parser;

/// The metering picture: small enough to cost nothing, big enough for a mean.
pub const METER_W: u32 = 160;
pub const METER_H: u32 = 120;
/// Metering looks a second: an exposure change shows a frame later, so this settles in a second or two.
pub const METER_HZ: u32 = 5;

#[derive(Parser, Debug)]
#[command(about = "The camera over WebRTC with the sensor's whole field of view")]
struct Cli {
    /// The media controller of the camera pipeline.
    #[arg(long, default_value = "/dev/media0")]
    media: PathBuf,
    /// The sensor's media entity.
    #[arg(long, default_value = "m00_b_imx219 2-0010")]
    sensor_entity: String,
    /// A part of the sensor sub-device's name, to find its controls.
    #[arg(long, default_value = "imx219")]
    sensor_subdev: String,
    /// The sensor mode: imx219_cdc's binned whole picture.
    #[arg(long, default_value_t = 1640)]
    sensor_width: u32,
    #[arg(long, default_value_t = 1232)]
    sensor_height: u32,
    /// The ISP's main path (the stream) and self path (detectd's).
    #[arg(long, default_value = "/dev/video0")]
    main_path: PathBuf,
    #[arg(long, default_value = "/dev/video1")]
    self_path: PathBuf,
    /// The streamed picture, sensor way up: the whole field of view scaled, 4:3 like the sensor.
    #[arg(long, default_value_t = 960)]
    width: u32,
    #[arg(long, default_value_t = 720)]
    height: u32,
    #[arg(long, default_value_t = 30)]
    fps: u32,
    /// How the camera is mounted, degrees clockwise: the page turns the picture back.
    #[arg(long, default_value_t = 0)]
    rotate: u32,
    /// The encoder's target, bits a second.
    #[arg(long, default_value_t = 3_000_000)]
    bitrate: u32,
    /// Where the signalling server listens.
    #[arg(long, default_value = "0.0.0.0")]
    host: String,
    #[arg(long, default_value_t = 8443)]
    port: u16,
    /// Where capture.json and identity.json go.
    #[arg(long, default_value = "/run/mediad")]
    run_dir: PathBuf,
}

fn main() -> ExitCode {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .with_writer(std::io::stderr)
        .init();
    let cli = Cli::parse();
    if ![0, 90, 180, 270].contains(&cli.rotate) {
        tracing::error!(rotate = cli.rotate, "the mount is not a multiple of 90 degrees");
        return ExitCode::from(2);
    }
    write_json(&cli.run_dir.join("identity.json"), &serde_json::json!({
        "service": "mediad", "version": format!("{}-cdc", env!("CARGO_PKG_VERSION")),
        "exe": std::env::current_exe().ok(), "pid": std::process::id(),
    }));
    let capture = cli.run_dir.join("capture.json");
    let error = match run(&cli, &capture) {
        Ok(()) => "the pipeline ended".to_owned(),
        Err(e) => e,
    };
    tracing::error!(%error, "camera stopped");
    write_json(&capture, &serde_json::json!({"active": false, "status": "stopped", "error": error}));
    ExitCode::FAILURE
}

/// What the signal handlers need, alive for the process's life.
struct Ctx {
    gst: gst::Gst,
    fps: u32,
    bitrate: u32,
    viewers: AtomicUsize,
}

fn run(cli: &Cli, capture: &Path) -> Result<(), String> {
    graph(cli)?;
    let controls = v4l2::find_subdev(&cli.sensor_subdev)
        .ok_or_else(|| format!("no sub-device named like {:?}", cli.sensor_subdev))
        .and_then(|p| v4l2::Controls::open(&p).map_err(|e| format!("{}: {e}", p.display())))?;

    // SAFETY: still one thread; GStreamer reads these at init and when MPP encoders open.
    unsafe {
        std::env::set_var("GST_MPP_ENC_MAX_PENDING", "2");
        if std::env::var_os("GST_DEBUG").is_none() {
            std::env::set_var("GST_DEBUG", "1");
        }
        if let Some(cache) = std::env::var_os("CACHE_DIRECTORY") {
            std::env::set_var("GST_REGISTRY", Path::new(&cache).join("registry.bin"));
        }
    }
    let ctx: &'static Ctx = Box::leak(Box::new(Ctx { gst: gst::Gst::load()?, fps: cli.fps, bitrate: cli.bitrate, viewers: AtomicUsize::new(0) }));
    let g = &ctx.gst;
    let pipeline = g.parse_launch(&pipeline(cli))?;
    let ws = g.by_name(pipeline, "ws")?;
    let data = ctx as *const Ctx as *mut c_void;
    // SAFETY: each callback has its signal's exact C signature; ctx lives forever.
    unsafe {
        g.connect(ws, "encoder-setup", encoder_setup as *const c_void, data)?;
        g.connect(ws, "consumer-added", consumer_added as *const c_void, data)?;
        g.connect(ws, "consumer-removed", consumer_removed as *const c_void, data)?;
    }
    let meter_sink = g.by_name(pipeline, "meter")? as usize;
    g.play(pipeline)?;
    tracing::info!(width = cli.width, height = cli.height, fps = cli.fps, rotate = cli.rotate, port = cli.port, "pipeline started");

    let state = serde_json::json!({
        "active": true, "status": "streaming", "width": cli.width, "height": cli.height, "fps": cli.fps,
        "rotate": cli.rotate, "sensor": [cli.sensor_width, cli.sensor_height], "fov": "full",
    });
    let capture = capture.to_owned();
    std::thread::spawn(move || meter(&ctx.gst, meter_sink as gst::Obj, &controls, || write_json(&capture, &state)));
    let end = g.wait_end(pipeline);
    g.stop(pipeline);
    Err(format!("pipeline: {end}"))
}

/// The pipeline, as a launch line.
fn pipeline(cli: &Cli) -> String {
    let (w, h, fps) = (cli.width, cli.height, cli.fps);
    format!(
        "v4l2src device={main} do-timestamp=true ! video/x-raw,format=NV12,width={w},height={h},framerate={fps}/1 ! tee name=t \
         t. ! queue max-size-buffers=2 leaky=downstream \
            ! webrtcsink name=ws run-signalling-server=true signalling-server-host={host} signalling-server-port={port} \
              video-caps=video/x-h264 enable-mitigation-modes=none congestion-control=disabled \
              meta=\"meta,name=(string)duck,kind=(string)microduck,rotate=(int){rotate},width=(int){w},height=(int){h},fov=(string)full\" \
         t. ! queue max-size-buffers=1 leaky=downstream ! videorate drop-only=true max-rate={METER_HZ} \
            ! videoscale ! video/x-raw,format=NV12,width={METER_W},height={METER_H} \
            ! appsink name=meter max-buffers=1 drop=true sync=false",
        main = cli.main_path.display(), host = cli.host, port = cli.port, rotate = cli.rotate,
    )
}

fn text(p: *const c_char) -> String {
    if p.is_null() { String::new() } else { unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned() }
}

/// webrtcsink's `encoder-setup`: Constrained Baseline, SPS/PPS on every IDR, an IDR a second, CBR.
/// FALSE, so webrtcsink's own setup still runs after.
extern "C" fn encoder_setup(_ws: gst::Obj, consumer: *const c_char, pad: *const c_char, encoder: gst::Obj, data: *mut c_void) -> c_int {
    // SAFETY: the Ctx leaked in run.
    let ctx = unsafe { &*(data as *const Ctx) };
    let g = &ctx.gst;
    if g.has_property(encoder, "header-mode") {
        g.set_arg(encoder, "profile", "baseline");
        g.set_arg(encoder, "header-mode", "each-idr");
        g.set_arg(encoder, "gop", &ctx.fps.to_string());
        g.set_arg(encoder, "rc-mode", "cbr");
        g.set_arg(encoder, "bps", &ctx.bitrate.to_string());
        tracing::info!(consumer = %text(consumer), pad = %text(pad), "encoder set up");
    } else {
        tracing::warn!(consumer = %text(consumer), "an encoder that is not MPP's: left as webrtcsink sets it");
    }
    0
}

/// webrtcsink's `consumer-added`: libnice's UPnP off before it starts gathering.
extern "C" fn consumer_added(_ws: gst::Obj, peer: *const c_char, webrtcbin: gst::Obj, data: *mut c_void) {
    // SAFETY: the Ctx leaked in run.
    let ctx = unsafe { &*(data as *const Ctx) };
    let g = &ctx.gst;
    let n = ctx.viewers.fetch_add(1, Ordering::Relaxed) + 1;
    let mut upnp_off = false;
    if let Some(ice) = g.get_object(webrtcbin, "ice-agent") {
        if let Some(agent) = g.get_object(ice, "agent") {
            if g.has_property(agent, "upnp") {
                g.set_bool(agent, "upnp", false);
                upnp_off = true;
            }
            g.unref(agent);
        }
        g.unref(ice);
    }
    tracing::info!(peer = %text(peer), viewers = n, upnp_off, "viewer joined");
}

extern "C" fn consumer_removed(_ws: gst::Obj, peer: *const c_char, _webrtcbin: gst::Obj, data: *mut c_void) {
    // SAFETY: the Ctx leaked in run.
    let ctx = unsafe { &*(data as *const Ctx) };
    let n = ctx.viewers.fetch_sub(1, Ordering::Relaxed).saturating_sub(1);
    tracing::info!(peer = %text(peer), viewers = n, "viewer left");
}

/// The sensor in its whole-picture mode and the ISP scaling all of it, for both paths.
fn graph(cli: &Cli) -> Result<(), String> {
    let (sw, sh) = (cli.sensor_width, cli.sensor_height);
    for spec in [
        format!("\"{}\":0[fmt:SRGGB10_1X10/{sw}x{sh}]", cli.sensor_entity),
        format!("\"rkisp-isp-subdev\":0[fmt:SRGGB10_1X10/{sw}x{sh} crop:(0,0)/{sw}x{sh}]"),
        format!("\"rkisp-isp-subdev\":2[fmt:YUYV8_2X8/{sw}x{sh} crop:(0,0)/{sw}x{sh}]"),
    ] {
        run_tool("media-ctl", &["-d", &cli.media.to_string_lossy(), "--set-v4l2", &spec])?;
    }
    let got = run_tool("media-ctl", &["-d", &cli.media.to_string_lossy(), "--get-v4l2", &format!("\"{}\":0", cli.sensor_entity)])?;
    if !got.contains(&format!("{sw}x{sh}")) {
        return Err(format!("the camera driver has no {sw}x{sh} mode (is imx219_cdc loaded?): {}", got.trim()));
    }
    for node in [&cli.main_path, &cli.self_path] {
        let crop = format!("target=crop,left=0,top=0,width={sw},height={sh}");
        run_tool("v4l2-ctl", &["-d", &node.to_string_lossy(), "--set-selection", &crop])?;
    }
    tracing::info!(sensor = %format!("{sw}x{sh}"), "camera set to its whole picture");
    Ok(())
}

fn run_tool(tool: &str, args: &[&str]) -> Result<String, String> {
    let out = Command::new(tool).args(args).output().map_err(|e| format!("{tool}: {e}"))?;
    if !out.status.success() {
        return Err(format!("{tool} {}: {}", args.join(" "), String::from_utf8_lossy(&out.stderr).trim()));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// Read metering pictures for good, steering exposure; `started` once the first arrives.
fn meter(g: &gst::Gst, sink: gst::Obj, controls: &v4l2::Controls, started: impl FnOnce()) {
    let luma_len = (METER_W * METER_H) as usize;
    let read_setting = || -> Option<exposure::Setting> {
        Some((controls.get(exposure::EXPOSURE).ok()?, controls.get(exposure::ANALOGUE_GAIN).ok()?, controls.get(exposure::DIGITAL_GAIN).ok()?))
    };
    let mut setting = read_setting().unwrap_or((1000, 256, 256));
    let mut started = Some(started);
    let mut looks: u64 = 0;
    let mut quiet = 0u32;
    loop {
        let Some(mean) = g.pull(sink, 2_000_000_000, |d| mean_luma(&d[..luma_len.min(d.len())])) else {
            quiet += 1;
            if quiet == 5 {
                tracing::warn!("no metering picture for 10 s");
            }
            continue;
        };
        quiet = 0;
        if let Some(f) = started.take() {
            f();
            tracing::info!(?setting, "picture arriving");
        }
        looks += 1;
        if let Some(next) = exposure::step(mean, setting) {
            let ok = controls.set(exposure::EXPOSURE, next.0).is_ok()
                & controls.set(exposure::ANALOGUE_GAIN, next.1).is_ok()
                & controls.set(exposure::DIGITAL_GAIN, next.2).is_ok();
            setting = if ok { next } else { read_setting().unwrap_or(next) };
            tracing::debug!(mean, ?setting, "exposure");
        }
        if looks.is_multiple_of(METER_HZ as u64 * 60) {
            tracing::info!(mean = mean.round(), ?setting, "exposure a minute on");
        }
    }
}

fn mean_luma(luma: &[u8]) -> f64 {
    luma.iter().map(|&v| v as u64).sum::<u64>() as f64 / luma.len().max(1) as f64
}

/// Written whole and renamed, so a reader never sees half of it.
fn write_json(path: &Path, value: &serde_json::Value) {
    let tmp = path.with_extension("json.tmp");
    let res = std::fs::write(&tmp, value.to_string()).and_then(|()| std::fs::rename(&tmp, path));
    if let Err(e) = res {
        tracing::warn!(path = %path.display(), %e, "could not write");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pipeline_streams_the_whole_picture_raw_and_meters_it() {
        let text = pipeline(&Cli::parse_from(["mediad", "--rotate", "90"]));
        assert!(text.starts_with("v4l2src device=/dev/video0 "), "{text}");
        assert!(text.contains("width=960,height=720,framerate=30/1"), "{text}");
        assert!(text.contains("webrtcsink name=ws") && text.contains("video-caps=video/x-h264"), "{text}");
        assert!(!text.contains("mpph264enc"), "webrtcsink makes the encoder, encoder-setup sets it: {text}");
        assert!(text.contains("signalling-server-port=8443"), "{text}");
        assert!(text.contains("meta=\"meta,name=(string)duck,kind=(string)microduck,rotate=(int)90,"), "{text}");
        assert!(text.contains("appsink name=meter"), "{text}");
    }

    #[test]
    fn the_mean_is_of_the_luma_plane() {
        assert_eq!(mean_luma(&[0, 100, 200]), 100.0);
        assert_eq!(mean_luma(&[]), 0.0);
    }
}
