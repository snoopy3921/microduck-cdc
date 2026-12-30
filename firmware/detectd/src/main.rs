//! `detectd`: the person detector on the ISP's second output.
//!
//! `mediad` (Pollen's, no source here) detects on its 1280×720 video frames: each look it turns,
//! converts and shrinks the whole frame on the CPU before the model sees 320×320 of it, ~39 ms a
//! look of which the NPU is a small part (600 → 900 MHz bought 1.3 ms). The RK3566's ISP has a
//! second output, the *self path*, that scales in hardware: asked for 320×180 NV12 it delivers
//! exactly the model's picture, alongside `mediad`'s main path, at 30 fps, for nothing.
//!
//! So this reads the self path, letterboxes it upright (a quarter turn and a colour conversion of
//! 57 600 pixels), runs the person model on the NPU and answers `media.detect` on its own socket
//! the way `mediad` does — `robotd`'s follower only changes `[follow] socket`. Each answer also
//! says how old its picture was (`age_ms`, from the driver's timestamp), which `mediad` cannot.
//!
//! The camera runs only while someone is subscribed. While `mediad` is not capturing, this does
//! the exposure `mediad` would ([`exposure`]).

mod exposure;
mod look;
mod rknn;
mod v4l2;

use std::io::{BufRead, BufReader, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use clap::Parser;
use duck_ipc_proto as proto;
use robotd_params::{CameraIntrinsics, Params};

#[derive(Parser, Debug)]
#[command(version, about)]
struct Cli {
    /// Where to answer `media.detect`.
    #[arg(long, default_value = "/run/detectd/detect.sock")]
    socket: PathBuf,
    /// The file `mediad` reads: `[person_detector]` and `[media] intrinsics`.
    #[arg(long, default_value = "/etc/robot/robotd.toml")]
    config: PathBuf,
    /// The ISP's self path.
    #[arg(long, default_value = "/dev/video1")]
    device: PathBuf,
    /// The picture asked of the ISP, sensor way up: the model's side wide.
    #[arg(long, default_value_t = 320)]
    width: u32,
    /// Its height; by default the camera intrinsics' shape (they record the delivered frame), so 240
    /// for our mediad's whole 4:3 picture and 180 for Pollen's 16:9 crop.
    #[arg(long)]
    height: Option<u32>,
    /// Run this many looks at 4 Hz, print each answer, and exit: no socket.
    #[arg(long)]
    probe: Option<u32>,
    /// With --probe, write the last model input here as a PPM.
    #[arg(long)]
    dump: Option<PathBuf>,
    /// With --probe, write every look's model input into this directory as `NNNN.ppm`.
    #[arg(long)]
    dump_dir: Option<PathBuf>,
    /// Run the model on every `.ppm` model input in this directory, print each answer, and exit.
    #[arg(long)]
    replay: Option<PathBuf>,
    /// The `.rknn` to run, in place of `[person_detector]`'s.
    #[arg(long)]
    model: Option<PathBuf>,
    /// The confidence a box needs, in place of `[person_detector]`'s: it belongs to the model,
    /// and a model of our own quantises its scores its own way.
    #[arg(long)]
    threshold: Option<f32>,
    /// A person re-ID `.rknn` (128x256 RGB in, one vector out): some looks then say what each
    /// person looks like. Without it, or if it will not load, none do.
    #[arg(long)]
    reid: Option<PathBuf>,
}

/// How often one person's looks are taken, several people's, and of how many at most: ~7 ms each.
const LOOKS_ALONE: Duration = Duration::from_millis(250);
const LOOKS_SEVERAL: Duration = Duration::from_millis(100);
const LOOKS_MOST: usize = 4;

/// The re-ID model and when it last ran.
struct Reid {
    model: rknn::Model,
    last: Option<Instant>,
}

impl Reid {
    fn load(path: &Path) -> Result<Self, String> {
        let model = rknn::Model::load(path)?;
        if model.side != 256 || model.out_shapes.len() != 1 {
            return Err(format!("{}: a 256 high input and one output wanted", path.display()));
        }
        Ok(Self { model, last: None })
    }

    /// Each box's looks when it is time for some, else nothing for all of them.
    fn looks(&mut self, input: &[u8], side: usize, dets: &[look::Det]) -> Vec<Vec<i8>> {
        let mut out = vec![Vec::new(); dets.len()];
        let every = if dets.len() > 1 { LOOKS_SEVERAL } else { LOOKS_ALONE };
        if dets.is_empty() || self.last.is_some_and(|t| t.elapsed() < every) {
            return out;
        }
        self.last = Some(Instant::now());
        for (out, d) in out.iter_mut().zip(dets).take(LOOKS_MOST) {
            let Some(mut rgb) = look::crop(input, side, &d.b, 128, 256) else { continue };
            match self.model.infer(&mut rgb) {
                Ok(v) => {
                    let max = v[0].iter().fold(0.0f32, |m, x| m.max(x.abs()));
                    if max > 0.0 {
                        *out = v[0].iter().map(|x| (x / max * 127.0).round() as i8).collect();
                    }
                }
                Err(e) => tracing::warn!(error = %e, "re-ID failed"),
            }
        }
        out
    }
}

/// What a look needs that does not change between looks.
struct Setup {
    model: rknn::Model,
    head: look::Head,
    threshold: f32,
    intr: CameraIntrinsics,
    reid: Option<Reid>,
}

fn setup(cli: &Cli) -> Result<Setup, String> {
    let params = match std::fs::read_to_string(&cli.config) {
        Ok(text) => Params::parse(&text).map(|(p, _)| p).map_err(|e| format!("{}: {e}", cli.config.display()))?,
        Err(e) => {
            tracing::warn!(config = %cli.config.display(), error = %e, "no config, running on defaults");
            Params::default()
        }
    };
    let kind = robotd_params::detector_kind(Some("person")).ok_or("this build has no person detector")?;
    let model = match &cli.model {
        Some(m) => m.clone(),
        None => params
            .person_detector
            .models_for(kind)
            .into_iter()
            .find(|p| p.extension().is_some_and(|e| e == "rknn"))
            .ok_or("no .rknn person model configured")?,
    };
    let threshold = cli.threshold.unwrap_or_else(|| params.person_detector.threshold(kind));
    // The IMX219 is the alpha family's camera; a per-robot solve overrides it, as in mediad.
    let intr = params.media.intrinsics.clone().unwrap_or_else(|| {
        if v4l2::find_subdev("imx219").is_some() { CameraIntrinsics::alpha() } else { CameraIntrinsics::beta() }
    });
    let model = rknn::Model::load(&model)?;
    let head = look::Head::from_shapes(&model.out_shapes)?;
    tracing::info!(threshold, fx = intr.fx, head = if matches!(head, look::Head::Cut { .. }) { "cut" } else { "whole" }, "ready");
    let reid = cli.reid.as_ref().and_then(|p| Reid::load(p).inspect_err(|e| tracing::warn!(error = %e, "no re-ID")).ok());
    Ok(Setup { model, head, threshold, intr, reid })
}

/// The self path's height for `--width`: `--height`, or the intrinsics' shape, even.
fn picture_height(cli: &Cli, intr: &CameraIntrinsics) -> u32 {
    cli.height.unwrap_or_else(|| ((cli.width as f64 * intr.height as f64 / intr.width as f64 / 2.0).round() as u32 * 2).max(2))
}

/// A camera with its exposure loop.
struct Camera {
    cap: v4l2::Capture,
    lb: look::Letterbox,
    controls: Option<v4l2::Controls>,
    setting: Option<exposure::Setting>,
    frames: u64,
    mediad: bool,
    mediad_checked: Instant,
}

impl Camera {
    fn open(cli: &Cli, side: usize, intr: &CameraIntrinsics) -> Result<Self, String> {
        let cap = v4l2::Capture::start(&cli.device, cli.width, picture_height(cli, intr), 4).map_err(|e| format!("{}: {e}", cli.device.display()))?;
        let controls = v4l2::find_subdev("imx219").and_then(|p| v4l2::Controls::open(&p).ok());
        let setting = controls.as_ref().and_then(|c| {
            Some((c.get(exposure::EXPOSURE).ok()?, c.get(exposure::ANALOGUE_GAIN).ok()?, c.get(exposure::DIGITAL_GAIN).ok()?))
        });
        tracing::info!(width = cap.width, height = cap.height, stride = cap.stride, ?setting, "camera on");
        let lb = look::Letterbox::new(cap.width, cap.height, side);
        Ok(Self { cap, lb, controls, setting, frames: 0, mediad: exposure::mediad_capturing(), mediad_checked: Instant::now() })
    }

    /// Wait up to `timeout` for a picture into `frame`; steer exposure on every third.
    fn grab(&mut self, timeout: Duration, frame: &mut v4l2::Frame) -> Result<bool, String> {
        let got = self.cap.grab(timeout.as_millis().min(1000) as i32, frame).map_err(|e| format!("capture: {e}"))?;
        if !got {
            return Ok(false);
        }
        self.frames += 1;
        if self.mediad_checked.elapsed() > Duration::from_secs(1) {
            let was = self.mediad;
            self.mediad = exposure::mediad_capturing();
            self.mediad_checked = Instant::now();
            if self.mediad != was {
                tracing::info!(mediad_capturing = self.mediad, "exposure is {}", if self.mediad { "mediad's" } else { "ours" });
            }
            if self.mediad && let Some(c) = &self.controls {
                // Follow what mediad sets, to start from it when it stops.
                self.setting = (|| Some((c.get(exposure::EXPOSURE).ok()?, c.get(exposure::ANALOGUE_GAIN).ok()?, c.get(exposure::DIGITAL_GAIN).ok()?)))();
            }
        }
        if !self.mediad && self.frames.is_multiple_of(3) && let (Some(c), Some(now)) = (&self.controls, self.setting) {
            let mean = look::mean_luma(&frame.data, self.cap.stride, self.cap.width, self.cap.height);
            if let Some(next) = exposure::step(mean, now) {
                let ok = c.set(exposure::EXPOSURE, next.0).is_ok()
                    & c.set(exposure::ANALOGUE_GAIN, next.1).is_ok()
                    & c.set(exposure::DIGITAL_GAIN, next.2).is_ok();
                if ok {
                    self.setting = Some(next);
                }
            }
        }
        Ok(true)
    }
}

/// The model on one prepared input: boxes in input pixels.
fn detect(s: &mut Setup, input: &mut [u8]) -> Result<Vec<look::Det>, String> {
    let side = s.model.side;
    let quant: Option<Vec<(i32, f32)>> = s.model.out_quant.iter().copied().collect();
    Ok(match (&s.head, quant) {
        (look::Head::Cut { scales }, Some(q)) => {
            let outs = s.model.infer_int8(input)?;
            look::decode_cut_int8(&outs, &q, scales, side, s.threshold, 0.45, 20)
        }
        (look::Head::Cut { scales }, None) => look::decode_cut(&s.model.infer(input)?, scales, side, s.threshold, 0.45, 20),
        (look::Head::Whole { anchors }, _) => look::decode(&s.model.infer(input)?[0], *anchors, side, s.threshold, 0.45, 20),
    })
}

/// Every `.ppm` model input in `dir` through the model: one line each.
fn replay(s: &mut Setup, dir: &Path) -> Result<(), String> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "ppm"))
        .collect();
    files.sort();
    let side = s.model.side;
    let header = format!("P6\n{side} {side}\n255\n");
    let mut total = 0.0;
    for f in &files {
        let bytes = std::fs::read(f).map_err(|e| format!("{}: {e}", f.display()))?;
        let Some(body) = bytes.strip_prefix(header.as_bytes()) else {
            return Err(format!("{}: not a {side}x{side} P6", f.display()));
        };
        let mut input = body.to_vec();
        let t = Instant::now();
        let dets = detect(s, &mut input)?;
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        total += ms;
        println!(
            "{} {ms:5.1} ms {}",
            f.file_name().unwrap_or_default().to_string_lossy(),
            dets.iter().map(|d| format!("{:.3} [{:.1} {:.1} {:.1} {:.1}]", d.score, d.b[0], d.b[1], d.b[2], d.b[3])).collect::<Vec<_>>().join(" ")
        );
    }
    println!("mean {:.1} ms over {}", total / files.len().max(1) as f64, files.len());
    Ok(())
}

fn write_ppm(path: &Path, side: usize, rgb: &[u8]) -> Result<(), String> {
    let mut f = std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    write!(f, "P6\n{side} {side}\n255\n").map_err(|e| e.to_string())?;
    f.write_all(rgb).map_err(|e| e.to_string())
}

/// One look at `frame`: the answer, and how long the work took.
fn look_at(s: &mut Setup, cam: &Camera, frame: &v4l2::Frame, input: &mut Vec<u8>) -> Result<(Vec<proto::SeenObject>, f64), String> {
    let t = Instant::now();
    let side = s.model.side;
    input.resize(side * side * 3, 0);
    look::to_input(&frame.data, cam.cap.stride, &cam.lb, input);
    let prep = t.elapsed();
    let dets = detect(s, input)?;
    let [_, fh] = look::upright_frame(&s.intr).map(|v| v as f64);
    let looks = match &mut s.reid {
        Some(r) => r.looks(input, side, &dets),
        None => vec![Vec::new(); dets.len()],
    };
    let objects = dets
        .iter()
        .zip(looks)
        .map(|(d, looks)| {
            let b = look::to_upright(&d.b, &cam.lb, &s.intr);
            let mid = (b[0] + b[2]) / 2.0;
            proto::SeenObject {
                label: "person".to_owned(),
                score: d.score,
                box_px: b,
                ray: look::ray(&s.intr, mid, (b[1] + b[3]) / 2.0),
                foot_ray: look::ray(&s.intr, mid, b[3]),
                clipped: b[3] >= fh * 0.985,
                looks,
            }
        })
        .collect();
    tracing::debug!(prep_ms = prep.as_secs_f64() * 1e3, total_ms = t.elapsed().as_secs_f64() * 1e3, "look");
    Ok((objects, t.elapsed().as_secs_f64() * 1000.0))
}

/// One subscriber: where to write, and what it asked for.
struct Sub {
    id: u64,
    out: UnixStream,
    params: proto::DetectParams,
}

#[derive(Default)]
struct Subs {
    list: Vec<Sub>,
    next: u64,
}

type Shared = Arc<(Mutex<Subs>, Condvar)>;

fn serve(listener: UnixListener, shared: Shared) {
    for stream in listener.incoming().flatten() {
        let shared = shared.clone();
        std::thread::spawn(move || client(stream, shared));
    }
}

fn client(stream: UnixStream, shared: Shared) {
    let Ok(mut out) = stream.try_clone() else { return };
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    if reader.read_line(&mut line).unwrap_or(0) == 0 {
        return;
    }
    let req: proto::Request = match serde_json::from_str(&line) {
        Ok(r) => r,
        Err(e) => {
            let _ = writeln!(out, "{}", serde_json::json!({"jsonrpc": "2.0", "id": null, "error": {"code": -32700, "message": e.to_string()}}));
            return;
        }
    };
    if req.method != proto::method::MEDIA_DETECT {
        let _ = writeln!(
            out,
            "{}",
            serde_json::json!({"jsonrpc": "2.0", "id": req.id, "error": {"code": proto::code::METHOD_NOT_FOUND, "message": format!("detectd answers {} only", proto::method::MEDIA_DETECT)}})
        );
        return;
    }
    let params: proto::DetectParams = match req.params.map(serde_json::from_value).transpose() {
        Ok(p) => p.unwrap_or_default(),
        Err(e) => {
            let _ = writeln!(out, "{}", serde_json::json!({"jsonrpc": "2.0", "id": req.id, "error": {"code": -32602, "message": e.to_string()}}));
            return;
        }
    };
    if writeln!(out, "{}", serde_json::json!({"jsonrpc": "2.0", "id": req.id, "result": null})).is_err() {
        return;
    }
    let _ = out.set_write_timeout(Some(Duration::from_millis(200)));
    let id = {
        let (lock, wake) = &*shared;
        let mut subs = lock.lock().unwrap();
        let id = subs.next;
        subs.next += 1;
        tracing::info!(id, detectors = ?params.detectors, search_hz = params.search_hz, track_hz = params.track_hz, "subscribed");
        subs.list.push(Sub { id, out, params });
        wake.notify_all();
        id
    };
    // Anything further is ignored; the end of the stream is the unsubscribe.
    while reader.read_line(&mut line).map(|n| n > 0).unwrap_or(false) {
        line.clear();
    }
    let (lock, _) = &*shared;
    lock.lock().unwrap().list.retain(|s| s.id != id);
    tracing::info!(id, "unsubscribed");
}

/// How long after a sighting the tracking rate holds.
const TRACK_HOLD: Duration = Duration::from_secs(1);

fn looker(cli: &Cli, mut s: Setup, shared: Shared) {
    let mut frame = v4l2::Frame { data: Vec::new(), at_ns: 0, sequence: 0 };
    let mut input = Vec::new();
    loop {
        {
            let (lock, wake) = &*shared;
            let mut subs = lock.lock().unwrap();
            while subs.list.is_empty() {
                subs = wake.wait(subs).unwrap();
            }
        }
        let mut cam = match Camera::open(cli, s.model.side, &s.intr) {
            Ok(c) => c,
            Err(e) => {
                tracing::warn!(error = %e, "camera will not start");
                broadcast(&shared, |p| missing_answer(p, &format!("person: camera: {e}")));
                std::thread::sleep(Duration::from_secs(2));
                continue;
            }
        };
        let mut seen_at: Option<Instant> = None;
        let mut last_look = Instant::now() - Duration::from_secs(10);
        let mut last_seq = None;
        loop {
            let hz = {
                let (lock, _) = &*shared;
                let subs = lock.lock().unwrap();
                if subs.list.is_empty() {
                    break;
                }
                let tracking = seen_at.is_some_and(|t| t.elapsed() < TRACK_HOLD);
                subs.list
                    .iter()
                    .map(|x| if tracking { x.params.track_hz } else { x.params.search_hz })
                    .fold(0.5f64, f64::max)
                    .min(30.0)
            };
            let due = last_look + Duration::from_secs_f64(1.0 / hz);
            // Keep the camera drained (and exposure steered) until the look is due and a picture
            // newer than the last look's is in hand.
            let mut failed = None;
            loop {
                let now = Instant::now();
                let wait = if now >= due { Duration::from_millis(200) } else { due - now };
                match cam.grab(wait, &mut frame) {
                    Ok(_) => {}
                    Err(e) => {
                        failed = Some(e);
                        break;
                    }
                }
                if Instant::now() >= due && !frame.data.is_empty() && last_seq != Some(frame.sequence) {
                    break;
                }
            }
            if let Some(e) = failed {
                tracing::warn!(error = %e, "camera stopped; reopening");
                break;
            }
            last_look = Instant::now();
            last_seq = Some(frame.sequence);
            let (objects, took_ms) = match look_at(&mut s, &cam, &frame, &mut input) {
                Ok(x) => x,
                Err(e) => {
                    tracing::warn!(error = %e, "look failed");
                    continue;
                }
            };
            if !objects.is_empty() {
                seen_at = Some(Instant::now());
            }
            let age_ms = cam.cap.monotonic.then(|| (v4l2::monotonic_ns() - frame.at_ns) as f64 / 1e6);
            let frame_size = look::upright_frame(&s.intr);
            broadcast(&shared, |p| {
                let missing: Vec<String> = p
                    .detectors
                    .iter()
                    .filter(|d| d.as_str() != "person")
                    .map(|d| format!("{d}: detectd runs the person model only"))
                    .collect();
                let wanted = p.detectors.iter().any(|d| d == "person");
                proto::ObjectsSeen {
                    objects: if wanted { objects.clone() } else { Vec::new() },
                    frame: frame_size,
                    missing,
                    hz,
                    took_ms,
                    age_ms,
                }
            });
        }
        drop(cam);
        tracing::info!("camera off");
    }
}

fn missing_answer(p: &proto::DetectParams, why: &str) -> proto::ObjectsSeen {
    proto::ObjectsSeen { missing: vec![why.to_owned()], hz: p.search_hz, ..Default::default() }
}

/// Send each subscriber its answer; drop the ones that no longer read.
fn broadcast(shared: &Shared, answer: impl Fn(&proto::DetectParams) -> proto::ObjectsSeen) {
    let (lock, _) = &**shared;
    let mut subs = lock.lock().unwrap();
    subs.list.retain_mut(|sub| {
        let msg = serde_json::json!({"jsonrpc": "2.0", "method": proto::method::MEDIA_DETECTED, "params": answer(&sub.params)});
        writeln!(sub.out, "{msg}").is_ok()
    });
}

fn probe(cli: &Cli, mut s: Setup, looks: u32) -> Result<(), String> {
    let mut cam = Camera::open(cli, s.model.side, &s.intr)?;
    let mut frame = v4l2::Frame { data: Vec::new(), at_ns: 0, sequence: 0 };
    let mut input = Vec::new();
    for i in 0..looks {
        let until = Instant::now() + Duration::from_millis(250);
        while Instant::now() < until || frame.data.is_empty() {
            cam.grab(Duration::from_millis(200), &mut frame)?;
        }
        let (objects, took) = look_at(&mut s, &cam, &frame, &mut input)?;
        if let Some(dir) = &cli.dump_dir {
            std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
            write_ppm(&dir.join(format!("{i:04}.ppm")), s.model.side, &input)?;
        }
        let age = (v4l2::monotonic_ns() - frame.at_ns) as f64 / 1e6;
        let luma = look::mean_luma(&frame.data, cam.cap.stride, cam.cap.width, cam.cap.height);
        println!(
            "{i:3} took {took:5.1} ms  age {age:5.1} ms  luma {luma:5.1}  setting {:?}  {}",
            cam.setting,
            objects.iter().map(|o| format!("person {:.2} box [{:.0} {:.0} {:.0} {:.0}] foot [{:.3} {:.3}]{}", o.score, o.box_px[0], o.box_px[1], o.box_px[2], o.box_px[3], o.foot_ray[0], o.foot_ray[1], if o.clipped { " clipped" } else if o.looks.is_empty() { "" } else { " looks" })).collect::<Vec<_>>().join("; ")
        );
    }
    if std::env::var_os("DETECTD_PERF").is_some() {
        println!("{}", s.model.perf_detail());
    }
    if let Some(path) = &cli.dump {
        write_ppm(path, s.model.side, &input)?;
    }
    Ok(())
}

fn bind(path: &Path) -> std::io::Result<UnixListener> {
    let _ = std::fs::remove_file(path);
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let l = UnixListener::bind(path)?;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o666))?;
    Ok(l)
}

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .with_writer(std::io::stderr)
        .init();
    let cli = Cli::parse();
    let mut s = match setup(&cli) {
        Ok(s) => s,
        Err(e) => {
            tracing::error!(error = %e, "cannot start");
            std::process::exit(1);
        }
    };
    if let Some(dir) = &cli.replay {
        if let Err(e) = replay(&mut s, dir) {
            eprintln!("replay: {e}");
            std::process::exit(1);
        }
        return;
    }
    if let Some(n) = cli.probe {
        if let Err(e) = probe(&cli, s, n) {
            eprintln!("probe: {e}");
            std::process::exit(1);
        }
        return;
    }
    let listener = match bind(&cli.socket) {
        Ok(l) => l,
        Err(e) => {
            tracing::error!(socket = %cli.socket.display(), error = %e, "cannot listen");
            std::process::exit(1);
        }
    };
    tracing::info!(socket = %cli.socket.display(), "answering media.detect");
    let shared: Shared = Arc::new((Mutex::new(Subs::default()), Condvar::new()));
    let s2 = shared.clone();
    std::thread::spawn(move || serve(listener, s2));
    looker(&cli, s, shared);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_self_path_takes_the_intrinsics_shape_unless_told() {
        let full = CameraIntrinsics { width: 960, height: 720, ..CameraIntrinsics::alpha() };
        let cli = Cli::parse_from(["detectd"]);
        assert_eq!(picture_height(&cli, &full), 240);
        assert_eq!(picture_height(&cli, &CameraIntrinsics::alpha()), 180);
        assert_eq!(picture_height(&Cli::parse_from(["detectd", "--height", "200"]), &full), 200);
    }
}
