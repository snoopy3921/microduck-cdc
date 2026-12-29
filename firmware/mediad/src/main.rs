//! mediad (microduck-cdc): the camera over WebRTC, with the sensor's whole field of view.
//!
//! Pollen's mediad pins the IMX219 to its 1920x1080 mode, a centre crop that is 44 % of the full
//! picture's width and 59 % of its height. This one asks `imx219_cdc` (firmware/imx219_cdc) for its
//! 2x2 binned 1640x1232 mode, which reads the whole sensor at 30 fps, and has the ISP scale that whole
//! picture down for both of its paths:
//!
//! - the **main path** (`/dev/video0`), at `--width`x`--height` (4:3), goes to the hardware H.264
//!   encoder and `webrtcsink`, whose own signalling server is on `--port` (8443, as before, so
//!   duck-web's `/media-ws` relay and the page are unchanged);
//! - the **self path** (`/dev/video1`) is left cropped to the whole picture for `detectd`, which asks
//!   its own size of it.
//!
//! The pipeline is `gst-launch-1.0`'s, run as a child: GStreamer stays a runtime dependency of the
//! duck (its plugins are installed there), never a build one. A third branch scales the picture to
//! [`METER_W`]x[`METER_H`] at [`METER_HZ`] and writes it to fd 3, where [`meter`] reads its mean
//! luma and steers the sensor's exposure and gains with `detectd`'s own [`exposure::step`] — the
//! sensor has no auto exposure of its own and nothing else steers it. `/run/mediad/capture.json`
//! says `"active": true` while that runs, which is how `detectd` knows to keep its hands off.
//!
//! What the page needs to show the picture upright travels in the producer's `meta`
//! (`rotate`, `width`, `height`), which the signalling server's `list` hands every viewer.
//!
//! When the pipeline ends, for whatever reason, this exits non-zero and systemd starts it again.

#[allow(dead_code)]
#[path = "../../detectd/src/exposure.rs"]
mod exposure;
#[allow(dead_code)]
#[path = "../../detectd/src/v4l2.rs"]
mod v4l2;

use std::fs::File;
use std::io::Read;
use std::os::fd::{FromRawFd, RawFd};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use clap::Parser;

/// The metering picture: small enough to cost nothing, big enough for a mean.
pub const METER_W: u32 = 160;
pub const METER_H: u32 = 120;
/// Metering looks a second: an exposure change shows a frame later, so this settles in a second or two.
pub const METER_HZ: u32 = 5;
/// The fd the metering branch writes to, in the child.
const METER_FD: RawFd = 3;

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

fn run(cli: &Cli, capture: &Path) -> Result<(), String> {
    graph(cli)?;
    let controls = v4l2::find_subdev(&cli.sensor_subdev)
        .ok_or_else(|| format!("no sub-device named like {:?}", cli.sensor_subdev))
        .and_then(|p| v4l2::Controls::open(&p).map_err(|e| format!("{}: {e}", p.display())))?;

    let mut fds = [0 as RawFd; 2];
    // SAFETY: a valid two-int out-array.
    if unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) } != 0 {
        return Err(format!("pipe: {}", std::io::Error::last_os_error()));
    }
    let (read_fd, write_fd) = (fds[0], fds[1]);
    let mut cmd = Command::new("gst-launch-1.0");
    cmd.arg("-q").args(pipeline(cli));
    cmd.env("GST_MPP_ENC_MAX_PENDING", "2");
    if std::env::var_os("GST_DEBUG").is_none() {
        cmd.env("GST_DEBUG", "1");
    }
    if let Some(cache) = std::env::var_os("CACHE_DIRECTORY") {
        cmd.env("GST_REGISTRY", Path::new(&cache).join("registry.bin"));
    }
    // SAFETY: only async-signal-safe calls between fork and exec.
    unsafe {
        cmd.pre_exec(move || {
            if libc::dup2(write_fd, METER_FD) < 0 {
                return Err(std::io::Error::last_os_error());
            }
            libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
            Ok(())
        });
    }
    let mut child = cmd.spawn().map_err(|e| format!("gst-launch-1.0: {e}"))?;
    // SAFETY: ours alone from here; the write end lives on only in the child.
    unsafe { libc::close(write_fd) };
    let meter_in = unsafe { File::from_raw_fd(read_fd) };
    tracing::info!(width = cli.width, height = cli.height, fps = cli.fps, rotate = cli.rotate, port = cli.port, pid = child.id(), "pipeline started");

    let state = serde_json::json!({
        "active": true, "status": "streaming", "width": cli.width, "height": cli.height, "fps": cli.fps,
        "rotate": cli.rotate, "sensor": [cli.sensor_width, cli.sensor_height], "fov": "full",
    });
    let capture = capture.to_owned();
    let metering = std::thread::spawn(move || meter(meter_in, &controls, || write_json(&capture, &state)));
    let status = child.wait().map_err(|e| format!("waiting for gst-launch-1.0: {e}"))?;
    let _ = metering.join();
    Err(format!("gst-launch-1.0 ended: {status}"))
}

/// The pipeline, as `gst-launch-1.0`'s arguments.
fn pipeline(cli: &Cli) -> Vec<String> {
    let (w, h, fps) = (cli.width, cli.height, cli.fps);
    let meta = format!("meta=meta,name=(string)duck,kind=(string)microduck,rotate=(int){},width=(int){w},height=(int){h},fov=(string)full", cli.rotate);
    let text = format!(
        "v4l2src device={main} do-timestamp=true ! video/x-raw,format=NV12,width={w},height={h},framerate={fps}/1 ! tee name=t \
         t. ! queue max-size-buffers=2 leaky=downstream \
            ! mpph264enc profile=baseline header-mode=each-idr gop={fps} rc-mode=cbr bps={bps} \
            ! h264parse config-interval=-1 ! video/x-h264,stream-format=byte-stream,alignment=au \
            ! webrtcsink name=ws run-signalling-server=true signalling-server-host={host} signalling-server-port={port} \
              enable-mitigation-modes=none congestion-control=disabled \
         t. ! queue max-size-buffers=1 leaky=downstream ! videorate drop-only=true max-rate={METER_HZ} \
            ! videoscale ! video/x-raw,format=NV12,width={METER_W},height={METER_H} ! fdsink fd={METER_FD} sync=false",
        main = cli.main_path.display(), bps = cli.bitrate, host = cli.host, port = cli.port,
    );
    let mut args: Vec<String> = text.split_whitespace().map(str::to_owned).collect();
    // `meta` holds no spaces, but goes in as one argument after webrtcsink's own.
    let at = args.iter().position(|a| a == "congestion-control=disabled").expect("in the text above") + 1;
    args.insert(at, meta);
    args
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

/// Read metering pictures until the pipeline goes, steering exposure; `started` once the first arrives.
fn meter(mut input: File, controls: &v4l2::Controls, started: impl FnOnce()) {
    let frame_len = (METER_W * METER_H * 3 / 2) as usize;
    let luma_len = (METER_W * METER_H) as usize;
    let mut frame = vec![0u8; frame_len];
    let read_setting = || -> Option<exposure::Setting> {
        Some((controls.get(exposure::EXPOSURE).ok()?, controls.get(exposure::ANALOGUE_GAIN).ok()?, controls.get(exposure::DIGITAL_GAIN).ok()?))
    };
    let mut setting = read_setting().unwrap_or((1000, 256, 256));
    let mut started = Some(started);
    let mut looks: u64 = 0;
    while input.read_exact(&mut frame).is_ok() {
        if let Some(f) = started.take() {
            f();
            tracing::info!(?setting, "picture arriving");
        }
        looks += 1;
        let mean = mean_luma(&frame[..luma_len]);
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

    fn cli() -> Cli {
        Cli::parse_from(["mediad", "--rotate", "90"])
    }

    #[test]
    fn the_pipeline_streams_the_whole_picture_and_meters_it_on_fd_3() {
        let args = pipeline(&cli());
        let text = args.join(" ");
        assert!(text.starts_with("v4l2src device=/dev/video0 "), "{text}");
        assert!(text.contains("width=960,height=720,framerate=30/1"), "{text}");
        assert!(text.contains("mpph264enc profile=baseline header-mode=each-idr gop=30"), "{text}");
        assert!(text.contains("signalling-server-port=8443"), "{text}");
        assert!(text.contains("fdsink fd=3"), "{text}");
        let meta = args.iter().find(|a| a.starts_with("meta=")).unwrap();
        assert!(meta.contains("kind=(string)microduck") && meta.contains("rotate=(int)90"), "{meta}");
        assert!(!meta.contains(' '));
        let ws = args.iter().position(|a| a.starts_with("webrtcsink")).unwrap();
        let at = args.iter().position(|a| a.starts_with("meta=")).unwrap();
        let next_bang = args[ws..].iter().position(|a| a == "t.").unwrap() + ws;
        assert!(at > ws && at < next_bang, "meta belongs to webrtcsink");
    }

    #[test]
    fn the_mean_is_of_the_luma_plane() {
        assert_eq!(mean_luma(&[0, 100, 200]), 100.0);
        assert_eq!(mean_luma(&[]), 0.0);
    }
}
