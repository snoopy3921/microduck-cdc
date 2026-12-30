//! Following: another duck or a person, with the head always and with the legs while walking.
//!
//! **It is laser tracking with boxes for a dot.** `mediad`'s `media.detect` runs the neural
//! detectors and sends every box as two camera rays — its centre, and the middle of its bottom
//! edge, where a thing standing on the floor touches it. The foot ray meets the floor at the
//! target's place ([`crate::laser::project`], the laser's projection), which is what the legs walk
//! to and what odometry carries while the target is out of sight; the centre ray, stood up at that
//! place, is what the head looks at. A target is a place, not a pixel, for the laser's reasons.
//!
//! **It locks on.** With several people in the picture, the one being followed stays the one being
//! followed: each look, the box that continues the target is the one of its label nearest to where
//! the target was, within `gate_m` (widened by how long it has been unseen, since a person walks).
//! Nobody else is considered until the target has been out of sight for `memory_ms`; only then is a
//! new one taken. That is [`choose`], and it is pure so it can be tested without a robot.
//!
//! **Ducks make a line.** Without a lock, the target taken is the nearest — weighted hard towards
//! straight ahead — so a duck takes the duck in front of it rather than the one beside or behind.
//! Several ducks doing it each follow the one ahead, and stop `duck_stop_m` short: queue leu leu.
//! Nothing is said between them; a pair facing each other will meet and stop, which is the honest
//! limit of following with a camera.
//!
//! **A person box on a duck is the duck.** COCO's person class calls a distant duck a person, so a
//! person target runs the duck detector too and a person box mostly covered by a duck box
//! (`duck_veto`) is dropped before anything else sees it.
//!
//! **A foot below the picture is nearer than it looks.** Close up — a person at 30 cm fills the
//! frame — the box's bottom edge is the frame's, and the foot ray lands at the far edge of what the
//! camera sees of the floor: an upper bound on the distance. So a clipped target is turned to but
//! not walked at, which is the safe side of not knowing.
//!
//! **It is tracked, not smoothed.** The place is a constant-velocity Kalman filter on the floor
//! ([`Track`]): each look updates it with a noise that is small across the line of sight and
//! grows with distance along it (a foot ray's range error goes with the square of the range).
//! The head and the trunk aim at where it will be `lead_ms` from now on its velocity, which is
//! what makes up for the picture's age and the walk policy's slow head: a person crossing at
//! 1 m/s is otherwise 15-25° behind, more than the 20° each side of the picture's middle.
//!
//! **It is kept in the middle of the picture,** not on the lens axis: the head looks through
//! the picture's centre ray, which on this lens is 6° off the axis — on the axis the target had
//! 25° on one side before it left the picture and 13° on the other.
//!
//! **The ToF measures how far.** When the head ToF has the target in its beams (the box's
//! middle across, its height above the floor), that distance replaces the foot ray's: close up
//! the foot is below the picture and the foot ray only an upper bound. With a distance it can
//! trust, the robot backs off a target closer than its stop distance (`vx_back_max`).
//!
//! **Head and trunk are a cascade.** The head is the fast inner loop: it keeps the target in the
//! middle of the picture. The policy's head goes only part of the way it is told (walk7hg2 on the
//! duck: about 40 %), so what is missing is integrated into the command (`k_head`, [`TRIM_MAX`]),
//! and the turn the trunk makes meanwhile is taken off it. The trunk is the slow outer loop: it
//! turns at `k_yaw` times the angle the head has to hold, which brings that angle back to zero,
//! plus `turn_lead` times the rate the target itself goes round the robot — without that, a
//! person crossing is only followed once the head is already far off. Once the head is `pull_deg`
//! off ahead the legs stop walking and turn harder (`vyaw_pull`), until it is back in the middle.
//!
//! **It goes round things** (`avoid`). What the head ToF sees standing on the floor and is not
//! the target is remembered for a few seconds, in the world, and the trunk heads for the clear
//! direction nearest the target's ([`Obstacles::steer`]) while the head stays on the target; with
//! none clear it stops and keeps facing. The ToF looks where the head looks, 22° each side: what
//! was never in front of the head — beside a detour, behind when backing off — is not known.
//!
//! **It shares the robot** exactly as the laser does (`main.rs` arbitrates, after the laser and
//! soccer): a deflected client stick has the legs, a client head pose has the head. While the robot
//! is not walking, the twist goes nowhere and only the head follows.

use crate::follow_id::{self, Identity, Rules};
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use arc_swap::{ArcSwap, ArcSwapOption};
use duck_ipc_proto as proto;
use kinematics::head::HeadFk;
use robotd_params::FollowParams;

use crate::laser::{Pose, floor_z, imu_quat, in_trunk, project};
use robotd_params::CameraIntrinsics;

/// How fast the reader thread retries a `mediad` that is not answering.
const RECONNECT: Duration = Duration::from_secs(2);

/// How often the reader wakes when nothing arrives — to notice following being switched off, or
/// the params changing.
const WAKE: Duration = Duration::from_millis(300);

/// How often `[follow]` is checked for edits.
const RELOAD: Duration = Duration::from_secs(1);

/// A look older than this is not news: `mediad` answers every look, even with nothing, so a silence
/// this long is a stalled connection. Two and a half looks at the default `search_hz` of 2, plus the
/// time two models take.
const LOOK_STALE: Duration = Duration::from_millis(1500);

/// How fast a target may walk away, m/s, for widening the gate while it is unseen. A brisk walk.
const TARGET_SPEED: f64 = 1.2;

/// How much a bearing off straight ahead counts against a candidate, per radian, when nothing is
/// locked. At 2, a duck 45° to the side has to be less than ~0.6 the distance of one dead ahead to
/// be taken — which is what makes ducks line up behind the one in front.
const BEARING_COST: f64 = 2.0;

/// The head's gaze height when the centre ray cannot be stood up at the foot, metres above the
/// floor: about a duck's head.
const DEFAULT_LOOK_Z: f64 = 0.15;

/// Request id for the subscription. Any number; `mediad` echoes it.
const SUBSCRIBE_ID: u64 = 1;

/// Time constant the gaze height is smoothed with, seconds. The place is the Kalman filter's;
/// the height only says where on the target to look, and a box's top jitters.
const LOOK_Z_TAU: f64 = 0.15;

/// The share of a box's width, about its middle, whose ToF beams measure it: the edges are the
/// background as often as the target.
const TOF_SPAN: f64 = 0.6;

/// How many beams must agree before the ToF is the distance.
const TOF_MIN_BEAMS: usize = 2;

/// The ToF's range noise for the filter, metres.
const TOF_SIGMA_M: f64 = 0.05;

/// A ToF frame and a picture this close in time are the same moment: one ToF period (15 Hz).
const TOF_MATCH: Duration = Duration::from_millis(70);

/// A ToF frame is what the sensor gathered over the period before it was read: its middle.
const TOF_HALF_PERIOD: Duration = Duration::from_millis(33);

/// Returns further apart along the line of sight than this are two things, metres.
const TOF_GAP_M: f64 = 0.25;

/// A thing in the person's box that reaches this high is the person, metres; what stands lower
/// has to be about where the person is, or it is something in front of them.
const TOF_TALL_M: f64 = 0.45;

/// How long the ToF's distance outranks the foot ray's, and the foot ray's noise meanwhile,
/// metres: the foot of a box jumps by metres when something covers the feet.
const RANGED_FOR: Duration = Duration::from_millis(1000);
const RANGED_FOOT_SIGMA_M: f64 = 0.8;

/// A ToF distance this fresh is one never to walk closer than, whatever the track says.
const RANGED_NOW: Duration = Duration::from_millis(300);

/// Within this of the stop distance it neither walks nor backs, metres: no dithering on the line.
const BACK_BAND_M: f64 = 0.06;

/// Backing off is this much quicker to full speed than walking up: a person coming closer at a
/// slow walk is otherwise only outpaced once they are nearly on it.
const BACK_GAIN: f64 = 2.5;

/// Standing at the stop distance, the trunk turns to the target once it is the first of these far
/// off ahead, radians, and until it is within the second: it keeps facing, without dithering.
const FACE_BAND: [f64; 2] = [0.22, 0.08];

/// Pulling the head back to the middle (`[follow] pull_deg`): turn rate per radian left, 1/s — flat
/// out until about 40° are left, then easing off, for the legs answer ~0.25 s late — and how near
/// ahead it is done, radians.
const PULL_GAIN: f64 = 3.0;
const PULL_DONE: f64 = 0.17;

/// Over how long the trunk's turn rate is averaged, seconds: a gait sways it at about 2 Hz.
const TURN_WINDOW: Duration = Duration::from_millis(300);

/// The most the head is told beyond (or short of) the angle that looks at the target, radians,
/// `[pitch, yaw]`. Down is kept small: the head is heavy and out in front.
const TRIM_MAX: [f64; 2] = [0.25, 0.5];

/// The largest miss the trim integrates, radians: a new target far to the side is the command's
/// to reach, not the trim's to wind up on.
const TRIM_MISS_MAX: f64 = 0.4;

/// A target not seen for this long is still aimed at, but nothing is learned from the miss, and
/// its velocity is not trusted to turn the trunk.
const LOOK_FRESH: Duration = Duration::from_millis(300);

/// Fastest turn on the target's own motion, rad/s: past this it is noise, or right in front.
const LEAD_TURN_MAX: f64 = 1.0;

/// Where in the box the head looks, as a share of its height from the top: 0.5 is its middle.
/// 2026-12-29 (user: "nhìn vào cỡ khoảng 65:35 từ trên xuống của bbox"): below the middle, so the
/// picture keeps more of the floor in front — the obstacles on the way — and less of the ceiling.
const AIM_FROM_TOP: f64 = 0.65;

/// Returns between these heights above the floor are in the duck's way, metres: lower is the floor
/// seen from a swaying head, higher it walks under.
const OBSTACLE_HEIGHT: [f64; 2] = [0.06, 0.40];

/// How far away an obstacle is remembered from, metres.
const OBSTACLE_RANGE_M: f64 = 1.5;

/// How long an obstacle is remembered after it was seen, about what passing it takes.
const OBSTACLE_MEMORY: Duration = Duration::from_millis(3000);

/// Returns this near the target are the target, metres.
const TARGET_RADIUS_M: f64 = 0.35;

/// An obstacle is this many returns within [`OBSTACLE_CLUSTER_M`] of each other: one alone is noise.
const OBSTACLE_POINTS: usize = 4;
const OBSTACLE_CLUSTER_M: f64 = 0.10;

/// Half the width the duck needs, with room for its sway, metres.
const HALF_WIDTH_M: f64 = 0.17;

/// A direction is clear when nothing stands in it for this far, metres (less if the target is
/// nearer), and forward speed fades from full at the second to nothing at the first.
const CLEAR_M: f64 = 0.70;
const SLOW_M: [f64; 2] = [0.18, 0.50];

/// The directions tried, radians either side of straight ahead, and their step.
const STEER_MAX: f64 = 1.2;
const STEER_STEP: f64 = 0.0873;

/// Standing, the walk policy does not step for a small turn (walk7i in sim: nothing at 0.2 rad/s,
/// 0.26 at 0.4, all of it from 0.6): at least this, rad/s, below this speed.
const SPOT_TURN: f64 = 0.6;
const CREEP_MPS: f64 = 0.05;

/// What changing over to the other side of an obstacle costs, radians: once round one side, stay.
const SWITCH_COST: f64 = 1.0;

/// Speed share where the path leaves what the ToF is looking at by more than its half view.
const UNSEEN_SPEED: f64 = 0.6;
const TOF_HALF_VIEW: f64 = 0.39;

/// One answer from `mediad`, stamped on arrival.
struct Sighting {
    seen: proto::ObjectsSeen,
    at: Instant,
    /// Bumped per arrival, so the loop projects each look once.
    seq: u64,
}

/// What the reader thread and the loop share.
struct Shared {
    active: AtomicBool,
    latest: ArcSwapOption<Sighting>,
    /// The camera side, as a line for `robot.state`.
    camera: ArcSwap<String>,
    params: ArcSwap<FollowParams>,
    seq: AtomicU64,
    /// The newest ToF frame while following with `[follow] tof` on.
    tof: ArcSwapOption<TofFrame>,
}

/// One ToF frame: each zone's slant range in metres, or `None` where the sensor had nothing it
/// stands by.
struct TofFrame {
    ranges: [Option<f64>; 64],
    at: Instant,
}

/// Something a look found, on the floor.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Candidate {
    pub label: String,
    /// World x/y of its foot.
    pub at: [f64; 2],
    /// World height of the point the head looks at ([`AIM_FROM_TOP`] down its box), for the head.
    pub look_z: f64,
    /// Its foot is below the picture: `at` is the farthest it can be.
    pub clipped: bool,
    /// Its foot ray meets no floor within `max_range_m`: far off, or something covers the feet.
    /// `at` is only its direction, at that range; it is followed on the track's or the ToF's
    /// distance, and not taken up without one.
    pub far: bool,
    /// World x/y of the camera when the picture was taken: where the line of sight starts.
    pub origin: [f64; 2],
    /// The world bearings, from `origin`, of the middle [`TOF_SPAN`] of its box across —
    /// `[right, left]`, radians. `None` without the box's edges.
    pub span: Option<[f64; 2]>,
    /// Its distance by the ToF, metres, when the ToF had it.
    pub tof_m: Option<f64>,
    /// Degrees the aim point is off the middle of the picture, `[right, down]`.
    pub off_centre_deg: [f64; 2],
    /// What the person looks like, when this look could tell.
    pub looks: Option<Vec<f32>>,
}

/// The target being followed.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Locked {
    pub label: String,
    pub track: Track,
    pub look_z: f64,
    /// Its distance is not known: the foot below the picture and no ToF on it.
    pub clipped: bool,
    pub seen: Instant,
    /// When the ToF last had it, and where in the world.
    pub ranged: Option<(Instant, [f64; 2])>,
}

impl Locked {
    /// Whether the ToF had it within `for_` before `at`.
    fn ranged_within(&self, at: Instant, for_: Duration) -> bool {
        self.ranged.is_some_and(|(t, _)| at.saturating_duration_since(t) < for_)
    }
}

/// The target's place and velocity on the floor, world x/y: a constant-velocity Kalman filter,
/// at the time of the picture it was last updated with.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Track {
    /// `[x, y, vx, vy]`.
    x: [f64; 4],
    p: [[f64; 4]; 4],
    t: Instant,
}

/// A person does not run past this, m/s: a velocity the filter makes faster is noise.
const MAX_SPEED: f64 = 2.5;

/// How far ahead a place is carried on its velocity at most, seconds: past this the velocity of
/// a target not seen is a guess.
const COAST_S: f64 = 0.6;

/// A new target's velocity is not known: this much, m/s, either way.
const NEW_SPEED_SIGMA: f64 = 1.0;

impl Track {
    pub(crate) fn new(at: [f64; 2], r: [[f64; 2]; 2], t: Instant) -> Self {
        let v = NEW_SPEED_SIGMA * NEW_SPEED_SIGMA;
        Self {
            x: [at[0], at[1], 0.0, 0.0],
            p: [
                [r[0][0], r[0][1], 0.0, 0.0],
                [r[1][0], r[1][1], 0.0, 0.0],
                [0.0, 0.0, v, 0.0],
                [0.0, 0.0, 0.0, v],
            ],
            t,
        }
    }

    /// Carried forward to `t` on its velocity, the uncertainty growing with `accel` (white
    /// acceleration, m/s²). An earlier `t` is ignored: looks arrive in order.
    #[allow(clippy::needless_range_loop)] // a matrix product reads clearer indexed
    pub(crate) fn predict(&mut self, t: Instant, accel: f64) {
        let dt = t.saturating_duration_since(self.t).as_secs_f64();
        if dt <= 0.0 {
            return;
        }
        self.t = t;
        self.x[0] += self.x[2] * dt;
        self.x[1] += self.x[3] * dt;
        // P = F P Fᵀ + Q, F = [[I, dt I], [0, I]], written out.
        let p = self.p;
        let mut n = [[0.0; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                let fp = |r: usize, c: usize| if r < 2 { p[r][c] + dt * p[r + 2][c] } else { p[r][c] };
                n[i][j] = if j < 2 { fp(i, j) + dt * fp(i, j + 2) } else { fp(i, j) };
            }
        }
        let q = accel * accel;
        let (q00, q02, q22) = (q * dt.powi(4) / 4.0, q * dt.powi(3) / 2.0, q * dt * dt);
        for a in 0..2 {
            n[a][a] += q00;
            n[a][a + 2] += q02;
            n[a + 2][a] += q02;
            n[a + 2][a + 2] += q22;
        }
        self.p = n;
    }

    /// A look's place `z` with noise `r`.
    pub(crate) fn update(&mut self, z: [f64; 2], r: [[f64; 2]; 2]) {
        let p = self.p;
        let s = [[p[0][0] + r[0][0], p[0][1] + r[0][1]], [p[1][0] + r[1][0], p[1][1] + r[1][1]]];
        let det = s[0][0] * s[1][1] - s[0][1] * s[1][0];
        if det.abs() < 1e-12 {
            return;
        }
        let si = [[s[1][1] / det, -s[0][1] / det], [-s[1][0] / det, s[0][0] / det]];
        // K = P Hᵀ S⁻¹: P's first two columns times S⁻¹.
        let mut k = [[0.0; 2]; 4];
        for (i, row) in k.iter_mut().enumerate() {
            for (j, kij) in row.iter_mut().enumerate() {
                *kij = p[i][0] * si[0][j] + p[i][1] * si[1][j];
            }
        }
        let y = [z[0] - self.x[0], z[1] - self.x[1]];
        for (i, row) in k.iter().enumerate() {
            self.x[i] += row[0] * y[0] + row[1] * y[1];
        }
        // P = (I - K H) P: subtract K times P's first two rows.
        let mut n = p;
        for (i, row) in k.iter().enumerate() {
            for j in 0..4 {
                n[i][j] -= row[0] * p[0][j] + row[1] * p[1][j];
            }
        }
        self.p = n;
        let speed = self.x[2].hypot(self.x[3]);
        if speed > MAX_SPEED {
            self.x[2] *= MAX_SPEED / speed;
            self.x[3] *= MAX_SPEED / speed;
        }
    }

    /// Where it is at `t`, carried on its velocity for at most [`COAST_S`].
    pub(crate) fn at(&self, t: Instant) -> [f64; 2] {
        let dt = t.saturating_duration_since(self.t).as_secs_f64().min(COAST_S);
        [self.x[0] + self.x[2] * dt, self.x[1] + self.x[3] * dt]
    }

    pub(crate) fn velocity(&self) -> [f64; 2] {
        [self.x[2], self.x[3]]
    }
}

/// A look's noise at `z`, seen from `origin`: `range_sigma` along the line of sight, and across
/// it a bearing's worth — a degree and a bit, plus a person's sway.
pub(crate) fn noise(origin: [f64; 2], z: [f64; 2], range_sigma: f64) -> [[f64; 2]; 2] {
    let (dx, dy) = (z[0] - origin[0], z[1] - origin[1]);
    let d = dx.hypot(dy).max(0.05);
    let (ux, uy) = (dx / d, dy / d);
    let across = 0.03 + 0.025 * d;
    let (a, b) = (range_sigma * range_sigma, across * across);
    [[a * ux * ux + b * uy * uy, (a - b) * ux * uy], [(a - b) * ux * uy, a * uy * uy + b * ux * ux]]
}

/// How far off a foot ray's range is likely to be, metres: a pixel's angle grows into range with
/// the square of the distance over the camera's height.
fn foot_range_sigma(d: f64, clipped: bool) -> f64 {
    if clipped { 1.0 } else { 0.03 + 0.05 * d * d }
}

/// What following asks of the loop this tick.
#[derive(Debug, Clone, PartialEq)]
pub struct Drive {
    /// A head pose that looks at the target, when `[follow] head` is on and there is one.
    pub head: Option<[f64; 4]>,
    /// A twist after it, when `[follow] walk` is on and there is one.
    pub twist: Option<[f64; 3]>,
    /// It has just locked on to a person: say so.
    pub locked: bool,
    /// The block for `robot.state`. The loop sets `head`/`walk` once it knows which it took.
    pub state: proto::FollowState,
}

pub struct Follow {
    shared: Arc<Shared>,
    fk: HeadFk,
    tof: kinematics::tof::Reprojector,
    /// The camera, for the picture's middle and a box's edges as rays.
    camera: CameraIntrinsics,
    /// The ray through the middle of the picture: what the head looks through.
    centre: [f64; 2],
    target: Option<Locked>,
    /// The last sighting projected, by [`Sighting::seq`].
    projected: u64,
    /// The newest look's view of the target: degrees off the picture's middle and the ToF's
    /// distance — for `robot.state`, to see how well it is kept centred.
    last_look: Option<([f64; 2], Option<f64>)>,
    /// The floor's height when odometry has none yet — see [`floor_z`].
    trunk_height: f64,
    /// The poses of the last [`POSE_HISTORY`], newest last: a look is projected with the pose of
    /// when its picture was taken.
    poses: std::collections::VecDeque<(Instant, Pose)>,
    /// What the head is told beyond the angle needed, `[pitch, yaw]`: the inner loop's integral.
    trim: [f64; 2],
    /// The last tick, for the integral's step.
    ticked: Option<Instant>,
    /// Turning to face the target at the stop distance ([`FACE_BAND`]).
    facing: bool,
    /// Pulling the head back to the middle, from `pull_deg` off until [`PULL_DONE`].
    pulling: bool,
    obstacles: Obstacles,
    /// The ToF frames of the last [`POSE_HISTORY`], newest last: a picture is matched with the
    /// frame of its own moment.
    frames: std::collections::VecDeque<Arc<TofFrame>>,
    /// Who is followed, with `[follow] id_look_s`; and how alike the target and the likest other
    /// were on the last look that could tell.
    who: Identity,
    alike: [Option<f64>; 2],
}

/// How far back poses are kept: the oldest picture a look can answer for (inference, the camera
/// and a stall or two).
const POSE_HISTORY: Duration = Duration::from_millis(600);

/// The pose nearest `at` in `poses`, or `current` with none.
fn pose_at(poses: &std::collections::VecDeque<(Instant, Pose)>, at: Instant, current: &Pose) -> Pose {
    poses
        .iter()
        .min_by_key(|(t, _)| if *t > at { *t - at } else { at - *t })
        .map(|(_, p)| *p)
        .unwrap_or(*current)
}

impl Follow {
    /// Start the reader thread. It holds no connection while following is off.
    pub fn spawn(params: FollowParams, config: PathBuf, camera: CameraIntrinsics) -> Self {
        let follow = Self::new(params, camera);
        let shared = follow.shared.clone();
        if std::thread::Builder::new()
            .name("follow-reader".into())
            .spawn(move || read(&shared, &config))
            .is_err()
        {
            tracing::warn!("cannot spawn the follow reader; no following");
        }
        let shared = follow.shared.clone();
        if std::thread::Builder::new()
            .name("follow-tof".into())
            .spawn(move || read_tof(&shared))
            .is_err()
        {
            tracing::warn!("cannot spawn the follow ToF reader; distances from the camera only");
        }
        follow
    }

    /// No reader behind it: looks are whatever is put in the slot. For the tests.
    fn new(params: FollowParams, camera: CameraIntrinsics) -> Self {
        Self {
            tof: kinematics::tof::Reprojector::alpha(),
            centre: camera.centre_ray(),
            camera,
            shared: Arc::new(Shared {
                active: AtomicBool::new(params.enabled),
                latest: ArcSwapOption::empty(),
                camera: ArcSwap::from_pointee("starting".to_owned()),
                params: ArcSwap::from_pointee(params),
                seq: AtomicU64::new(0),
                tof: ArcSwapOption::empty(),
            }),
            fk: HeadFk::alpha(),
            target: None,
            projected: 0,
            last_look: None,
            trunk_height: kinematics::Model::alpha().trunk_height_m(),
            poses: std::collections::VecDeque::new(),
            trim: [0.0; 2],
            ticked: None,
            facing: false,
            pulling: false,
            obstacles: Obstacles::default(),
            frames: std::collections::VecDeque::new(),
            who: Identity::default(),
            alike: [None; 2],
        }
    }

    /// The head is not the follower's this tick (a client has it, or no policy is driving the
    /// servos): what the head misses then says nothing, so the trim starts over.
    pub fn release_head(&mut self) {
        self.trim = [0.0; 2];
    }

    /// The trunk's turn rate, rad/s, over the last [`TURN_WINDOW`].
    fn turn_rate(&self, now: Instant) -> f64 {
        let Some((t1, newest)) = self.poses.back() else {
            return 0.0;
        };
        let Some((t0, oldest)) = self
            .poses
            .iter()
            .find(|(t, _)| now.saturating_duration_since(*t) <= TURN_WINDOW)
        else {
            return 0.0;
        };
        let dt = t1.saturating_duration_since(*t0).as_secs_f64();
        // Over a couple of ticks the difference is mostly noise.
        if dt < 0.1 {
            return 0.0;
        }
        wrap(newest.yaw - oldest.yaw) / dt
    }

    pub fn active(&self) -> bool {
        self.shared.active.load(Ordering::Relaxed)
    }

    /// One tick. Never blocks; `None` while following is off.
    pub fn tick(&mut self, pose: &Pose, neck_pitch: f64, now: Instant) -> Option<Drive> {
        let dt = self
            .ticked
            .replace(now)
            .map_or(0.0, |t| now.saturating_duration_since(t).as_secs_f64().min(0.1));
        if !self.active() {
            self.target = None;
            self.trim = [0.0; 2];
            self.facing = false;
            self.pulling = false;
            self.who = Identity::default();
            return None;
        }
        let params = self.shared.params.load_full();
        let rules = (params.id_look_s > 0.0).then(|| Rules {
            look: Duration::from_secs_f64(params.id_look_s),
            wait: Duration::from_secs_f64(params.id_wait_s),
            same: params.id_same,
        });
        let mut locked = false;
        if let Some(rules) = &rules
            && self.who.tick(now, rules)
        {
            self.target = None;
        }
        self.poses.push_back((now, *pose));
        while self
            .poses
            .front()
            .is_some_and(|(t, _)| now.saturating_duration_since(*t) > POSE_HISTORY)
        {
            self.poses.pop_front();
        }
        if let Some(frame) = self.shared.tof.load_full()
            && self.frames.back().is_none_or(|f| f.at != frame.at)
        {
            self.frames.push_back(frame);
        }
        while self
            .frames
            .front()
            .is_some_and(|f| now.saturating_duration_since(f.at) > POSE_HISTORY)
        {
            self.frames.pop_front();
        }
        let sighting = self.shared.latest.load_full();
        let fresh = sighting
            .as_ref()
            .filter(|s| now.saturating_duration_since(s.at) < LOOK_STALE);

        let memory = Duration::from_millis(params.memory_ms);
        if self
            .target
            .as_ref()
            .is_some_and(|t| now.saturating_duration_since(t.seen) >= memory)
        {
            self.target = None;
        }

        if let Some(s) = fresh
            && s.seq != self.projected
        {
            self.projected = s.seq;
            // The picture is older than its answer: inference plus the camera's own delay.
            let age = match s.seen.age_ms {
                Some(age) => age.max(0.0),
                None => s.seen.took_ms.max(0.0) + params.frame_delay_ms,
            }
            .min(500.0);
            let taken = s
                .at
                .checked_sub(Duration::from_secs_f64(age / 1000.0))
                .unwrap_or(s.at);
            let then = pose_at(&self.poses, taken, pose);
            let floor = floor_z(&then, self.trunk_height) + params.floor_offset_m;
            let mut found = candidates(&self.fk, &self.camera, &s.seen.objects, &then, floor, &params);
            let mut predicted = self.target.as_ref().map(|t| {
                let mut t = t.clone();
                t.track.predict(taken, params.accel_mps2);
                t
            });
            // The ToF frame of the picture's moment, its returns placed with the pose of its own.
            let gap = |f: &TofFrame| if f.at > taken { f.at - taken } else { taken - f.at };
            let matched = self
                .frames
                .iter()
                .min_by_key(|f| gap(f))
                .filter(|f| params.tof && gap(f) <= TOF_MATCH)
                .map(|f| (f.at, tof_hits(&self.tof, &f.ranges, &pose_at(&self.poses, f.at, pose))));
            if let Some((_, hits)) = &matched {
                for c in &mut found {
                    // Where to expect it: on the track while the ToF had it lately, else at its feet.
                    let from = |p: [f64; 2]| (p[0] - c.origin[0]).hypot(p[1] - c.origin[1]);
                    let expected = match &predicted {
                        Some(t) if t.label == c.label && t.ranged_within(taken, RANGED_FOR) => Some(from(t.track.at(taken))),
                        _ => (!c.clipped && !c.far).then(|| from(c.at)),
                    };
                    c.tof_m = tof_distance(hits, c, expected);
                }
            }
            let mut person = None;
            let mut pick = choose(predicted.as_ref(), &found, &then, &params, s.at);
            if let Some(rules) = &rules {
                let same: Vec<Option<f64>> = found
                    .iter()
                    .map(|c| c.looks.as_ref().filter(|_| c.label == "person" && self.who.known()).and_then(|l| self.who.same(l)))
                    .collect();
                if same.iter().any(Option::is_some) {
                    if let Some(i) = self.who.rival(pick, &same, rules) {
                        pick = Some(i);
                        predicted = None;
                    }
                    if pick.is_some_and(|i| self.who.stranger(s.at, same[i], rules)) {
                        pick = None;
                    }
                    let other = same.iter().enumerate().filter(|(i, _)| Some(*i) != pick).filter_map(|(_, s)| *s);
                    self.alike = [pick.and_then(|i| same[i]), other.max_by(f64::total_cmp)];
                }
                if let Some(c) = pick.map(|i| &found[i]).filter(|c| c.label == "person") {
                    locked = self.who.saw(s.at, c.looks.clone(), found.len() == 1, rules);
                }
            }
            if let Some(i) = pick {
                let c = &found[i];
                // The ToF's distance along the camera's bearing, when it had it.
                let (z, range_sigma) = match c.tof_m {
                    Some(d) => {
                        let (dx, dy) = (c.at[0] - c.origin[0], c.at[1] - c.origin[1]);
                        let n = dx.hypot(dy).max(1e-6);
                        ([c.origin[0] + d * dx / n, c.origin[1] + d * dy / n], TOF_SIGMA_M)
                    }
                    // Only its direction is new: at the distance the track has.
                    None if c.far && predicted.is_some() => {
                        let at = predicted.as_ref().map_or(c.at, |t| t.track.at(taken));
                        let (dx, dy) = (c.at[0] - c.origin[0], c.at[1] - c.origin[1]);
                        let n = dx.hypot(dy).max(1e-6);
                        let d = (at[0] - c.origin[0]).hypot(at[1] - c.origin[1]);
                        ([c.origin[0] + d * dx / n, c.origin[1] + d * dy / n], RANGED_FOOT_SIGMA_M)
                    }
                    None => {
                        let d = (c.at[0] - c.origin[0]).hypot(c.at[1] - c.origin[1]);
                        let foot = foot_range_sigma(d, c.clipped);
                        let ranged = predicted.as_ref().is_some_and(|t| t.ranged_within(taken, RANGED_FOR));
                        (c.at, if ranged { foot.max(RANGED_FOOT_SIGMA_M) } else { foot })
                    }
                };
                let r = noise(c.origin, z, range_sigma);
                let ranged = c.tof_m.map(|_| (taken, z));
                let clipped = c.clipped
                    && c.tof_m.is_none()
                    && !predicted.as_ref().is_some_and(|t| t.ranged_within(taken, RANGED_FOR));
                person = Some(c.clone());
                let next = match predicted.filter(|t| t.label == c.label) {
                    Some(mut t) => {
                        t.track.update(z, r);
                        let k = smoothing(s.at.saturating_duration_since(t.seen), LOOK_Z_TAU);
                        t.look_z += k * (c.look_z - t.look_z);
                        t.clipped = clipped;
                        t.seen = s.at;
                        t.ranged = ranged.or(t.ranged);
                        t
                    }
                    None => {
                        tracing::info!(label = %c.label, at = ?z, tof = ?c.tof_m, "follow: locked on");
                        Locked {
                            label: c.label.clone(),
                            track: Track::new(z, r, taken),
                            look_z: c.look_z,
                            clipped,
                            seen: s.at,
                            ranged,
                        }
                    }
                };
                self.last_look = Some((c.off_centre_deg, c.tof_m));
                self.target = Some(next);
            } else {
                self.last_look = None;
            }
            // Everything else the matched frame saw stands in the way.
            if params.avoid
                && let Some(target) = &self.target
                && let Some((at, hits)) = matched
                && self.obstacles.frame != Some(at)
            {
                let place = target.track.at(at);
                let others: Vec<Hit> = hits
                    .into_iter()
                    .filter(|h| !person.as_ref().is_some_and(|c| is_target(h, c)))
                    .collect();
                self.obstacles.see(&others, at, then.odom, place);
                if let Some((t, place)) = target.ranged
                    && t == taken
                {
                    self.obstacles.clear(place);
                }
            }
        }

        let mut state = proto::FollowState {
            camera: self.shared.camera.load().as_ref().clone(),
            seen: fresh.map(|s| counts(&s.seen)).unwrap_or_default(),
            id: rules.map(|_| self.who.state(now).to_owned()),
            id_same: rules.and(self.alike[0]),
            id_other: rules.and(self.alike[1]),
            ..Default::default()
        };
        let Some(target) = self.target.clone() else {
            self.last_look = None;
            self.trim = [0.0; 2];
            self.facing = false;
            self.pulling = false;
            self.obstacles.heading = None;
            return Some(Drive {
                head: None,
                twist: None,
                locked,
                state,
            });
        };

        // Where it will be once the head and the legs get there: the picture's age is already in
        // the track (it is at its picture's time), the walk policy's head lag is `lead_ms`.
        let aim = target.track.at(now + Duration::from_secs_f64(params.lead_ms / 1000.0));
        // In the robot's heading frame: walking is planar, and the trunk's pitch is not a
        // direction to walk in.
        let (c, s) = (pose.yaw.cos(), pose.yaw.sin());
        let heading = |w: [f64; 2]| [w[0] * c + w[1] * s, -w[0] * s + w[1] * c];
        let (wx, wy) = (aim[0] - pose.odom[0], aim[1] - pose.odom[1]);
        let ahead = heading([wx, wy]);
        let stop = params.stop_for(&target.label);
        // The distance to keep is kept from where the ToF has it now, if that is nearer.
        let ahead = match target.ranged {
            Some((t, at)) if now.saturating_duration_since(t) < RANGED_NOW => {
                let near = (at[0] - pose.odom[0]).hypot(at[1] - pose.odom[1]);
                let k = (near / ahead[0].hypot(ahead[1]).max(1e-6)).min(1.0);
                [ahead[0] * k, ahead[1] * k]
            }
            _ => ahead,
        };
        state.target = Some(target.label.clone());
        state.target_m = Some(ahead);
        state.stop_m = Some(stop);
        state.clipped = target.clipped;
        state.age_ms = Some(now.saturating_duration_since(target.seen).as_millis() as u64);
        state.velocity_mps = Some(heading(target.track.velocity()));
        if let Some((off, tof)) = self.last_look {
            state.off_centre_deg = Some(off);
            state.tof_m = tof;
        }

        // The place it is at now: what the head should already be on, and what the trunk faces.
        let here = target.track.at(now);
        let (hx, hy) = (here[0] - pose.odom[0], here[1] - pose.odom[1]);
        let fresh_look = now.saturating_duration_since(target.seen) < LOOK_FRESH;

        let head = params.head.then(|| {
            // Solved about the neck where it really is (the policy holds it, the command hardly
            // moves it), as absolute angles.
            let look = |x: f64, y: f64| {
                let rel = [x, y, target.look_z - pose.odom[2]];
                self.fk
                    .look_through(in_trunk(pose, rel), pose.head[0], self.centre)
                    .joints
            };
            // What the head misses the target by, integrated; the command carries it from then on.
            let on = look(hx, hy);
            if fresh_look {
                for (trim, (joint, max)) in self.trim.iter_mut().zip([1, 2].into_iter().zip(TRIM_MAX)) {
                    let miss = (on[joint] - pose.head[joint]).clamp(-TRIM_MISS_MAX, TRIM_MISS_MAX);
                    *trim = (*trim + params.k_head * dt * miss).clamp(-max, max);
                }
            }
            // Where it will be once the head gets there, less what the trunk turns until then.
            let (ts, tc) = (-self.turn_rate(now) * params.lead_ms / 1000.0).sin_cos();
            let goal = look(wx * tc - wy * ts, wx * ts + wy * tc);
            // The policy takes the head as offsets from its home pose, not as joint angles.
            let home = head_home();
            [
                neck_pitch,
                goal[1] - home[1] + self.trim[0],
                goal[2] - home[2] + self.trim[1],
                0.0,
            ]
        });
        state.head_trim_deg = head.map(|_| self.trim.map(f64::to_degrees));
        let ahead_now = heading([hx, hy]);
        let bearing = ahead_now[1].atan2(ahead_now[0]);
        self.facing = bearing.abs() > FACE_BAND[usize::from(self.facing)];
        // From where the head is or has to be, whichever is further: the real one lags its command.
        let off = bearing.abs().max((pose.head[2] - head_home()[2]).abs());
        self.pulling = params.pull_deg > 0.0
            && if self.pulling { bearing.abs() > PULL_DONE } else { off > params.pull_deg.to_radians() && bearing.abs() > PULL_DONE };
        let going = if fresh_look {
            sweep([hx, hy], target.track.velocity())
        } else {
            0.0
        };
        let turn = (params.k_yaw * bearing + params.turn_lead * going)
            .clamp(-params.vyaw_max, params.vyaw_max);
        let mut twist = params
            .walk
            .then(|| walk_after(ahead, turn, self.facing, stop, target.clipped, &params));
        if self.pulling
            && let Some([vx, _, turn]) = twist.as_mut()
        {
            // On the spot: walking, the policy gives about half the turn it is told.
            *vx = vx.min(0.0);
            *turn = (PULL_GAIN * bearing).clamp(-params.vyaw_pull, params.vyaw_pull);
            *turn = turn.signum() * turn.abs().max(SPOT_TURN.min(params.vyaw_pull));
        }
        if params.avoid {
            self.obstacles.forget(now);
            if let Some([vx, _, turn]) = twist.as_mut()
                && *vx > 0.0
            {
                let left = (ahead_now[0].hypot(ahead_now[1]) - stop).max(0.0);
                let way = self.obstacles.steer(pose, bearing, left);
                state.avoiding_deg = way.map(|w| w.heading.map_or(f64::NAN, f64::to_degrees)).filter(|d| d.is_finite());
                state.blocked = way.is_some_and(|w| w.heading.is_none());
                if let Some(way) = way {
                    let seen = way.heading.is_none_or(|h| (h - pose.head[2]).abs() < TOF_HALF_VIEW);
                    *vx *= if way.heading.is_none() { 0.0 } else { way.speed * if seen { 1.0 } else { UNSEEN_SPEED } };
                    // Blocked: keep facing the target, whose turn is already in `turn`.
                    if let Some(heading) = way.heading {
                        *turn = (params.k_yaw * heading).clamp(-params.vyaw_max, params.vyaw_max);
                    }
                    if *vx < CREEP_MPS && way.heading.is_some_and(|h| h.abs() > FACE_BAND[1]) {
                        *turn = turn.signum() * turn.abs().max(SPOT_TURN.min(params.vyaw_max));
                    }
                }
            } else {
                self.obstacles.heading = None;
            }
        }
        // Still being looked over: the head looks, the legs wait.
        if rules.is_some() && target.label == "person" && self.who.looking(now).is_some() {
            twist = None;
        }
        state.twist = twist;
        Some(Drive { head, twist, locked, state })
    }
}

/// The share of the way to a new look the target moves, `dt` after the last: an exponential
/// filter with time constant `tau` seconds, whatever the rate of looks.
pub(crate) fn smoothing(dt: Duration, tau: f64) -> f64 {
    if tau <= 0.0 {
        return 1.0;
    }
    1.0 - (-dt.as_secs_f64() / tau).exp()
}

/// How many of each label a look found.
fn counts(seen: &proto::ObjectsSeen) -> std::collections::BTreeMap<String, u32> {
    let mut counts = std::collections::BTreeMap::new();
    for object in &seen.objects {
        *counts.entry(object.label.clone()).or_insert(0) += 1;
    }
    counts
}

/// How much of `inner`'s area `outer` covers, 0–1.
fn coverage(inner: [f64; 4], outer: [f64; 4]) -> f64 {
    let w = (inner[2].min(outer[2]) - inner[0].max(outer[0])).max(0.0);
    let h = (inner[3].min(outer[3]) - inner[1].max(outer[1])).max(0.0);
    let area = (inner[2] - inner[0]) * (inner[3] - inner[1]);
    if area > 0.0 { w * h / area } else { 0.0 }
}

/// What a look found that may be followed, on the floor: the target's labels only, person boxes
/// that are really ducks dropped, and anything whose foot does not land on the floor within
/// `max_range_m` dropped.
pub(crate) fn candidates(
    fk: &HeadFk,
    intr: &CameraIntrinsics,
    objects: &[proto::SeenObject],
    pose: &Pose,
    floor: f64,
    params: &FollowParams,
) -> Vec<Candidate> {
    let ducks: Vec<[f64; 4]> = objects
        .iter()
        .filter(|o| o.label == "duck")
        .map(|o| o.box_px)
        .collect();
    objects
        .iter()
        .filter(|o| params.target.accepts(&o.label))
        .filter(|o| {
            o.label != "person"
                || params.duck_veto == 0.0
                || !ducks
                    .iter()
                    .any(|d| coverage(o.box_px, *d) >= params.duck_veto)
        })
        .filter_map(|o| {
            let (origin, dir) = camera_in_world(fk, pose, o.foot_ray);
            let foot = project(fk, o.foot_ray, pose, floor, params.max_range_m);
            let flat = dir[0].hypot(dir[1]).max(1e-6);
            let at = foot.unwrap_or([0, 1].map(|i| origin[i] + params.max_range_m * dir[i] / flat));
            let [x0, y0, x1, y1] = o.box_px;
            let (mid, half) = ((x0 + x1) / 2.0, (x1 - x0) / 2.0 * TOF_SPAN);
            let v = (y0 + y1) / 2.0;
            let bearing = |u: f64| {
                let (_, dir) = camera_in_world(fk, pose, intr.upright_ray(u, v));
                dir[1].atan2(dir[0])
            };
            let span = (x1 > x0).then(|| [bearing(mid + half), bearing(mid - half)]);
            let centre = intr.centre_ray();
            let aim = if y1 > y0 { intr.upright_ray((x0 + x1) / 2.0, y0 + AIM_FROM_TOP * (y1 - y0)) } else { o.ray };
            let off = |a: f64, b: f64| (a.atan() - b.atan()).to_degrees();
            Some(Candidate {
                label: o.label.clone(),
                at,
                look_z: look_height(fk, aim, pose, at).unwrap_or(floor + DEFAULT_LOOK_Z),
                clipped: o.clipped,
                far: foot.is_none(),
                origin: [origin[0], origin[1]],
                span,
                tof_m: None,
                off_centre_deg: [off(aim[0], centre[0]), off(aim[1], centre[1])],
                looks: follow_id::unit(&o.looks),
            })
        })
        .collect()
}

/// The camera's world position and a cv2 ray's world direction, at `pose`.
fn camera_in_world(fk: &HeadFk, pose: &Pose, ray: [f64; 2]) -> ([f64; 3], [f64; 3]) {
    let camera = fk.camera_in_trunk_cv2(pose.head);
    let attitude = imu_quat(pose.imu);
    let dir = attitude.rotate(camera.quat.rotate([ray[0], ray[1], 1.0]));
    let offset = attitude.rotate(camera.pos);
    ([pose.odom[0] + offset[0], pose.odom[1] + offset[1], pose.odom[2] + offset[2]], dir)
}

/// A ToF hit in the world: x/y, and its height above the floor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Hit {
    pub at: [f64; 2],
    pub height: f64,
}

/// A ToF frame's returns that stand above the floor, in the world, at `pose` (the frame is
/// fresh: its pose is the current one).
fn tof_hits(rp: &kinematics::tof::Reprojector, ranges: &[Option<f64>; 64], pose: &Pose) -> Vec<Hit> {
    let attitude = imu_quat(pose.imu);
    let gravity = attitude.conjugate().rotate([0.0, 0.0, -1.0]);
    let posture = kinematics::tof::Posture {
        gravity,
        trunk_height_m: (pose.odom[2] > 0.05).then_some(pose.odom[2]),
    };
    rp.project(ranges, pose.head, &posture)
        .iter()
        .filter_map(|z| match *z {
            kinematics::tof::Zone::Hit { point, height, .. } => {
                let w = attitude.rotate(point);
                Some(Hit { at: [pose.odom[0] + w[0], pose.odom[1] + w[1]], height })
            }
            _ => None,
        })
        .collect()
}

/// Where a return lies seen from the camera of `c`'s picture: its distance, and how far across the
/// measured middle of `c`'s box, 0-1 (outside that beyond it). `None` without the box's edges.
fn in_box(h: &Hit, c: &Candidate) -> Option<(f64, f64)> {
    let [right, left] = c.span?;
    let (dx, dy) = (h.at[0] - c.origin[0], h.at[1] - c.origin[1]);
    let width = wrap(left - right).max(1e-6);
    Some((dx.hypot(dy), wrap(dy.atan2(dx) - right) / width))
}

/// The target's distance from the camera by the ToF. The beams in the middle of its box across,
/// between ankle and head height, are sorted into things by the gaps between them; the target is
/// the one of at least [`TOF_MIN_BEAMS`] that is about `expected` away or stands as tall as only
/// a person does ([`TOF_TALL_M`]) — not a box on the floor in front, nor the wall behind. Without
/// anything expected it is the nearest. The median of its nearer half is its front.
pub(crate) fn tof_distance(hits: &[Hit], c: &Candidate, expected: Option<f64>) -> Option<f64> {
    let mut d: Vec<(f64, f64)> = hits
        .iter()
        .filter(|h| (0.05..=2.0).contains(&h.height))
        .filter_map(|h| in_box(h, c).map(|(d, x)| (d, x, h.height)))
        .filter(|(_, x, _)| (0.0..=1.0).contains(x))
        .map(|(d, _, height)| (d, height))
        .collect();
    d.sort_by(|a, b| a.0.total_cmp(&b.0));
    d.chunk_by(|a, b| b.0 - a.0 < TOF_GAP_M)
        .filter(|thing| thing.len() >= TOF_MIN_BEAMS)
        .filter_map(|thing| {
            let near = &thing[..thing.len().div_ceil(2)];
            let at = near[near.len() / 2].0;
            let Some(e) = expected else { return Some((at, at)) };
            let off = (at - e).abs();
            let tall = thing.iter().any(|(_, height)| *height > TOF_TALL_M) && at < e;
            (tall || off < 0.3 + 0.3 * e).then_some((at, off))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(at, _)| at)
}

/// Whether a return is the target of the picture: within its box, edges included, and at its
/// distance.
fn is_target(h: &Hit, c: &Candidate) -> bool {
    let edge = (1.0 / TOF_SPAN - 1.0) / 2.0 + 0.1;
    let (Some(t), Some((d, x))) = (c.tof_m, in_box(h, c)) else { return false };
    (-edge..=1.0 + edge).contains(&x) && (d - t).abs() < TARGET_RADIUS_M
}

/// The world height at which the centre ray passes above the foot at `at` — where the head
/// should look. `None` for a ray that does not go that way.
fn look_height(fk: &HeadFk, ray: [f64; 2], pose: &Pose, at: [f64; 2]) -> Option<f64> {
    let camera = fk.camera_in_trunk_cv2(pose.head);
    let attitude = imu_quat(pose.imu);
    let dir = attitude.rotate(camera.quat.rotate([ray[0], ray[1], 1.0]));
    let offset = attitude.rotate(camera.pos);
    let origin = [
        pose.odom[0] + offset[0],
        pose.odom[1] + offset[1],
        pose.odom[2] + offset[2],
    ];
    let reach = (at[0] - origin[0]).hypot(at[1] - origin[1]);
    let planar = dir[0].hypot(dir[1]);
    (planar > 1e-6).then(|| origin[2] + dir[2] * reach / planar)
}

/// Which candidate continues the target, or — with none locked — which to take.
///
/// Locked: the nearest of the same label within the gate, or `None` (the target is out of sight
/// and stays locked until the memory runs out). Unlocked: the cheapest by distance, with a bearing
/// off straight ahead counting against it — the one in front.
pub(crate) fn choose(
    target: Option<&Locked>,
    found: &[Candidate],
    pose: &Pose,
    params: &FollowParams,
    now: Instant,
) -> Option<usize> {
    if let Some(target) = target {
        let unseen = now.saturating_duration_since(target.seen).as_secs_f64();
        let gate = params.gate_m + TARGET_SPEED * unseen;
        return found
            .iter()
            .enumerate()
            .filter(|(_, c)| c.label == target.label)
            .filter_map(|(i, c)| {
                // Across the line of sight the picture is exact; along it a foot ray is not, and a
                // box whose feet are covered would otherwise be somebody else.
                let at = target.track.at(now);
                let (ux, uy) = (c.at[0] - c.origin[0], c.at[1] - c.origin[1]);
                let d = ux.hypot(uy).max(1e-6);
                let (ex, ey) = (at[0] - c.at[0], at[1] - c.at[1]);
                let along = ((ex * ux + ey * uy) / d).abs();
                let across = ((ex * uy - ey * ux) / d).abs();
                let slack = (2.0 * foot_range_sigma(d, c.clipped)).min(1.5);
                // Across, at the distance the track has it: a covered foot's own is anywhere.
                let across = if c.far {
                    let r = (at[0] - c.origin[0]).hypot(at[1] - c.origin[1]);
                    r * (across / d).min(1.0)
                } else {
                    across
                };
                (across <= gate && (c.far || along <= gate + slack)).then_some((i, across + 0.3 * along))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _)| i);
    }
    let here = [pose.odom[0], pose.odom[1]];
    found
        .iter()
        .enumerate()
        .filter(|(_, c)| !c.far || c.tof_m.is_some())
        .map(|(i, c)| {
            let (dx, dy) = (c.at[0] - here[0], c.at[1] - here[1]);
            let bearing = (dy.atan2(dx) - pose.yaw + std::f64::consts::PI)
                .rem_euclid(std::f64::consts::TAU)
                - std::f64::consts::PI;
            (i, dx.hypot(dy) * (1.0 + BEARING_COST * bearing.abs()))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(i, _)| i)
}

/// An angle brought into ±π.
fn wrap(a: f64) -> f64 {
    a.sin().atan2(a.cos())
}

/// How fast a target at `rel` (metres from the robot) moving at `v` goes round it, rad/s.
fn sweep(rel: [f64; 2], v: [f64; 2]) -> f64 {
    let d2 = (rel[0] * rel[0] + rel[1] * rel[1]).max(0.04);
    ((rel[0] * v[1] - rel[1] * v[0]) / d2).clamp(-LEAD_TURN_MAX, LEAD_TURN_MAX)
}

/// The home pose's `[neck_pitch, head_pitch, head_yaw, head_roll]`, which head commands are
/// offsets from.
fn head_home() -> [f64; 4] {
    crate::mapping::head_joints_of(&duck_control::deployment::home())
}

/// What stands on the floor around the duck, from the ToF: returns in the world, kept a while.
#[derive(Default)]
struct Obstacles {
    points: std::collections::VecDeque<(Instant, [f64; 2])>,
    /// The ToF frame last taken in.
    frame: Option<Instant>,
    /// The way round chosen last, radians in the world: kept to, so it does not dither.
    heading: Option<f64>,
}

/// The way past an obstacle.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Way {
    /// Where to head, radians off straight ahead; `None` with no direction clear.
    heading: Option<f64>,
    /// The share of the speed to go at, 0-1.
    speed: f64,
}

impl Obstacles {
    /// Take in one ToF frame's returns, leaving out the target at `target`.
    fn see(&mut self, hits: &[Hit], at: Instant, robot: [f64; 3], target: [f64; 2]) {
        self.frame = Some(at);
        let near = |a: [f64; 2], b: [f64; 2], d: f64| (a[0] - b[0]).hypot(a[1] - b[1]) < d;
        self.points.extend(
            hits.iter()
                .filter(|h| (OBSTACLE_HEIGHT[0]..=OBSTACLE_HEIGHT[1]).contains(&h.height))
                .filter(|h| near(h.at, [robot[0], robot[1]], OBSTACLE_RANGE_M))
                .filter(|h| !near(h.at, target, TARGET_RADIUS_M))
                .map(|h| (at, h.at)),
        );
    }

    /// The target stands at `at`: whatever was remembered there was them.
    fn clear(&mut self, at: [f64; 2]) {
        self.points
            .retain(|(_, p)| (p[0] - at[0]).hypot(p[1] - at[1]) >= TARGET_RADIUS_M);
    }

    fn forget(&mut self, now: Instant) {
        while self
            .points
            .front()
            .is_some_and(|(t, _)| now.saturating_duration_since(*t) > OBSTACLE_MEMORY)
        {
            self.points.pop_front();
        }
    }

    /// The way to a target `bearing` off ahead with `left` metres to go: `None` when nothing is in
    /// the way and it can be walked to as it is.
    fn steer(&mut self, pose: &Pose, bearing: f64, left: f64) -> Option<Way> {
        let (s, c) = pose.yaw.sin_cos();
        let all: Vec<[f64; 2]> = self
            .points
            .iter()
            .map(|(_, p)| {
                let (x, y) = (p[0] - pose.odom[0], p[1] - pose.odom[1]);
                [x * c + y * s, y * c - x * s]
            })
            .collect();
        let solid: Vec<[f64; 2]> = all
            .iter()
            .filter(|p| {
                let near = |q: &&[f64; 2]| (p[0] - q[0]).hypot(p[1] - q[1]) < OBSTACLE_CLUSTER_M;
                all.iter().filter(near).take(OBSTACLE_POINTS).count() >= OBSTACLE_POINTS
            })
            .copied()
            .collect();
        // How far the duck can walk in direction `h` before it touches something.
        let clear = |h: f64| {
            let (s, c) = h.sin_cos();
            solid
                .iter()
                .filter(|p| (p[1] * c - p[0] * s).abs() < HALF_WIDTH_M)
                .map(|p| p[0] * c + p[1] * s)
                .filter(|d| *d > 0.0)
                .fold(f64::INFINITY, f64::min)
        };
        let need = left.min(CLEAR_M);
        let last = self.heading.map(|h| wrap(h - pose.yaw));
        if clear(bearing) >= need && clear(0.0) >= need.min(SLOW_M[1]) {
            self.heading = None;
            return None;
        }
        let steps = (STEER_MAX / STEER_STEP).round() as i32;
        let heading = (-steps..=steps)
            .map(|i| f64::from(i) * STEER_STEP)
            .filter(|h| clear(*h) >= need)
            .map(|h| {
                let keep = last.map_or(0.0, |l| {
                    let over = (h - bearing) * (l - bearing) < 0.0;
                    0.3 * (h - l).abs() + if over { SWITCH_COST } else { 0.0 }
                });
                (h, (h - bearing).abs() + keep)
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(h, _)| h);
        self.heading = heading.map(|h| h + pose.yaw);
        let speed = ((clear(0.0) - SLOW_M[0]) / (SLOW_M[1] - SLOW_M[0])).clamp(0.0, 1.0);
        Some(Way { heading, speed })
    }
}

/// The twist that keeps `stop_m` from a target at `ahead` (+x ahead, +y left, metres).
///
/// `turn` is the outer loop's turn rate, used at the stop distance only while `facing` the target
/// has to be regained. Walk in proportion to the distance left past
/// `stop_m`, scaled by how squarely it is faced — a target behind the shoulder is turned to before
/// it is walked to. Never closer when the target's distance is not known (`clipped`: its foot
/// below the picture and no ToF on it): it is then only an upper bound. Closer than `stop_m` by
/// more than [`BACK_BAND_M`], with the distance known and the target ahead, it backs off.
fn walk_after(
    ahead: [f64; 2],
    turn: f64,
    facing: bool,
    stop_m: f64,
    clipped: bool,
    p: &FollowParams,
) -> [f64; 3] {
    let distance = ahead[0].hypot(ahead[1]);
    let bearing = ahead[1].atan2(ahead[0]);
    if distance <= stop_m {
        // There: keep facing it, so the head comes back to the middle.
        let turn = if facing { turn.signum() * turn.abs().max(SPOT_TURN.min(p.vyaw_max)) } else { 0.0 };
        let back = !clipped && distance < stop_m - BACK_BAND_M && bearing.abs() < 0.6;
        let vx = if back { -(BACK_GAIN * p.k_dist * (stop_m - distance)).min(p.vx_back_max) } else { 0.0 };
        return [vx, 0.0, turn];
    }
    let squarely = bearing.cos().max(0.0);
    let vx = if clipped {
        0.0
    } else {
        (p.k_dist * (distance - stop_m) * squarely).clamp(0.0, p.vx_max)
    };
    [vx, 0.0, turn]
}

/// The ToF reader: while following is on with `[follow] tof`, hold a `tof.stream` subscription
/// and leave the newest frame in the slot; otherwise no connection.
fn read_tof(shared: &Shared) {
    loop {
        let on = || shared.active.load(Ordering::Relaxed) && shared.params.load().tof;
        if !on() {
            shared.tof.store(None);
            std::thread::sleep(WAKE);
            continue;
        }
        let socket = shared.params.load().tof_socket.clone();
        if let Err(why) = stream_tof(&socket, shared, &on) {
            tracing::debug!(why, "follow: the ToF stream ended");
        }
        shared.tof.store(None);
        if on() {
            std::thread::sleep(RECONNECT);
        }
    }
}

/// One `tof.stream` subscription, until following stops or the stream does.
fn stream_tof(socket: &Path, shared: &Shared, on: &dyn Fn() -> bool) -> Result<(), String> {
    let stream = UnixStream::connect(socket).map_err(|e| format!("connect: {e}"))?;
    stream.set_read_timeout(Some(WAKE)).map_err(|e| format!("socket: {e}"))?;
    let mut writer = stream.try_clone().map_err(|e| format!("clone: {e}"))?;
    let request = proto::Request::call(proto::Id::Number(SUBSCRIBE_ID), &proto::Call::TofStream);
    let line = serde_json::to_string(&request).map_err(|e| format!("encode: {e}"))?;
    writer
        .write_all(format!("{line}\n").as_bytes())
        .map_err(|e| format!("subscribe: {e}"))?;
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    while on() {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => return Err("tofd closed the stream".to_owned()),
            Ok(_) => {}
            Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => continue,
            Err(e) => return Err(format!("read: {e}")),
        }
        let Some(frame) = serde_json::from_str::<proto::Request>(&line)
            .ok()
            .and_then(|r| r.as_tof_frame())
        else {
            continue;
        };
        if frame.distance_mm.len() != 64 || frame.status.len() != 64 {
            continue;
        }
        let mut ranges = [None; 64];
        for (slot, (mm, status)) in ranges.iter_mut().zip(frame.distance_mm.iter().zip(&frame.status)) {
            // ST's target status: 5 valid, 6 and 9 valid with a wrapped or merged target.
            if matches!(status, 5 | 6 | 9) && *mm > 0 {
                *slot = Some(f64::from(*mm) / 1000.0);
            }
        }
        // When the sensor saw it: the frame says when it was read, on this machine's clock.
        let read = match frame.t_ns {
            0 => Duration::ZERO,
            t => Duration::from_nanos(proto::clock::monotonic_ns().saturating_sub(t)).min(POSE_HISTORY),
        };
        let at = Instant::now().checked_sub(read + TOF_HALF_PERIOD).unwrap_or_else(Instant::now);
        shared.tof.store(Some(Arc::new(TofFrame { ranges, at })));
    }
    Ok(())
}

/// The reader: while following is on, hold a `media.detect` subscription and leave the newest look
/// in the slot. Also where `[follow]` is re-read, since this thread is awake anyway.
fn read(shared: &Shared, config: &Path) {
    let mut stamp = robotd_params::config_stamp(config);
    let mut checked = Instant::now();
    loop {
        reload(shared, config, &mut stamp, &mut checked);
        if !shared.active.load(Ordering::Relaxed) {
            shared.latest.store(None);
            shared.camera.store(Arc::new("off".to_owned()));
            std::thread::sleep(WAKE);
            continue;
        }
        let why = subscribe(shared, config, &mut stamp, &mut checked);
        shared.latest.store(None);
        tracing::info!(why, "follow: the subscription ended");
        let retune = why.starts_with("retuning");
        shared.camera.store(Arc::new(why));
        if shared.active.load(Ordering::Relaxed) && !retune {
            std::thread::sleep(RECONNECT);
        }
    }
}

/// Pick up edits to `[follow]`. A file that will not load keeps the params running and says so.
fn reload(
    shared: &Shared,
    config: &Path,
    stamp: &mut robotd_params::ConfigStamp,
    checked: &mut Instant,
) -> bool {
    if checked.elapsed() < RELOAD {
        return false;
    }
    *checked = Instant::now();
    let now = robotd_params::config_stamp(config);
    if now == *stamp {
        return false;
    }
    *stamp = now;
    match robotd_params::Params::load(config, false) {
        Ok(params) if params.follow != **shared.params.load() => {
            tracing::warn!(follow = ?params.follow, "follow: [follow] changed, applying");
            // `enabled` is the boot state, and an edit to it is somebody switching following —
            // so it switches now, as `[laser] enabled` does.
            if params.follow.enabled != shared.params.load().enabled {
                shared
                    .active
                    .store(params.follow.enabled, Ordering::Relaxed);
            }
            shared.params.store(Arc::new(params.follow));
            true
        }
        Ok(_) => false,
        Err(error) => {
            tracing::warn!(error = %error, "follow: the config will not load; keeping the running [follow]");
            false
        }
    }
}

/// One subscription, from the request to whatever ended it — returned as the line to show.
fn subscribe(
    shared: &Shared,
    config: &Path,
    stamp: &mut robotd_params::ConfigStamp,
    checked: &mut Instant,
) -> String {
    let params = shared.params.load_full();
    let detect = params.detect();
    let socket = &params.socket;
    let stream = match UnixStream::connect(socket) {
        Ok(stream) => stream,
        Err(e) => return format!("mediad is not answering on {}: {e}", socket.display()),
    };
    if let Err(e) = stream.set_read_timeout(Some(WAKE)) {
        return format!("socket: {e}");
    }
    let mut writer = match stream.try_clone() {
        Ok(w) => w,
        Err(e) => return format!("socket: {e}"),
    };
    let request = serde_json::json!({
        "jsonrpc": "2.0",
        "id": SUBSCRIBE_ID,
        "method": proto::method::MEDIA_DETECT,
        "params": detect,
    });
    if let Err(e) = writer.write_all(format!("{request}\n").as_bytes()) {
        return format!("subscribe: {e}");
    }

    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    let mut answered = false;
    loop {
        if !shared.active.load(Ordering::Relaxed) {
            return "off".to_owned();
        }
        if reload(shared, config, stamp, checked) && shared.params.load().detect() != detect {
            return "retuning: [follow] changed".to_owned();
        }
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => return "mediad closed the subscription".to_owned(),
            Ok(_) => {}
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                continue;
            }
            Err(e) => return format!("read: {e}"),
        }
        if !answered {
            answered = true;
            if let Ok(response) = serde_json::from_str::<proto::Response>(&line)
                && let Some(error) = response.error
            {
                // An older mediad does not know the method: the install consequence to name.
                return if error.code == proto::code::METHOD_NOT_FOUND {
                    "this mediad has no media.detect — update the robot".to_owned()
                } else {
                    format!("mediad refused: {}", error.message)
                };
            }
            shared.camera.store(Arc::new(format!(
                "looking for {} at {:.0}–{:.0} Hz",
                detect.detectors.join(" and "),
                detect.search_hz,
                detect.track_hz
            )));
            continue;
        }
        let Ok(note) = serde_json::from_str::<proto::Request>(&line) else {
            continue;
        };
        if note.method != proto::method::MEDIA_DETECTED {
            continue;
        }
        let Some(Ok(seen)) = note
            .params
            .map(serde_json::from_value::<proto::ObjectsSeen>)
        else {
            continue;
        };
        // What is missing is the line to read first: "the person model is not installed" is why a
        // robot following people never moves.
        let line = if seen.missing.is_empty() {
            format!(
                "looking at {:.0} Hz, {:.0} ms a look",
                seen.hz, seen.took_ms
            )
        } else {
            format!(
                "looking at {:.0} Hz; not running: {}",
                seen.hz,
                seen.missing.join("; ")
            )
        };
        shared.camera.store(Arc::new(line));
        let seq = shared.seq.fetch_add(1, Ordering::Relaxed) + 1;
        shared.latest.store(Some(Arc::new(Sighting {
            seen,
            at: Instant::now(),
            seq,
        })));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params() -> FollowParams {
        FollowParams {
            enabled: true,
            ..Default::default()
        }
    }

    /// [`walk_after`] with the turn of a target standing still at `ahead`.
    fn walk(ahead: [f64; 2], stop_m: f64, clipped: bool, p: &FollowParams) -> [f64; 3] {
        let bearing = ahead[1].atan2(ahead[0]);
        let turn = (p.k_yaw * bearing).clamp(-p.vyaw_max, p.vyaw_max);
        walk_after(ahead, turn, bearing.abs() > FACE_BAND[0], stop_m, clipped, p)
    }

    /// Standing upright at the origin, heading +x, odometry at the trained trunk height.
    fn standing() -> Pose {
        Pose {
            head: [0.0; 4],
            imu: [1.0, 0.0, 0.0, 0.0],
            odom: [0.0, 0.0, kinematics::Model::alpha().trunk_height_m()],
            yaw: 0.0,
        }
    }

    fn candidate(label: &str, at: [f64; 2]) -> Candidate {
        Candidate {
            label: label.into(),
            at,
            look_z: 0.5,
            clipped: false,
            far: false,
            origin: [0.0, 0.0],
            span: None,
            tof_m: None,
            off_centre_deg: [0.0, 0.0],
            looks: None,
        }
    }

    fn locked(label: &str, at: [f64; 2], seen: Instant) -> Locked {
        Locked {
            label: label.into(),
            track: Track::new(at, noise([0.0, 0.0], at, 0.05), seen),
            look_z: 0.5,
            clipped: false,
            seen,
            ranged: None,
        }
    }

    fn object(label: &str, box_px: [f64; 4], foot_ray: [f64; 2]) -> proto::SeenObject {
        proto::SeenObject {
            label: label.into(),
            score: 0.8,
            box_px,
            ray: [foot_ray[0], foot_ray[1] - 0.2],
            foot_ray,
            clipped: false,
            looks: Vec::new(),
        }
    }

    fn push(f: &Follow, objects: Vec<proto::SeenObject>) {
        let seq = f.shared.seq.fetch_add(1, Ordering::Relaxed) + 1;
        f.shared.latest.store(Some(Arc::new(Sighting {
            seen: proto::ObjectsSeen {
                objects,
                frame: [720, 1280],
                ..Default::default()
            },
            at: Instant::now(),
            seq,
        })));
    }

    /// **Locked on is locked on.** Two people in view, the robot following the one on the left:
    /// a nearer one appearing on the right does not take over, and the left one, having moved a
    /// little, is still the one.
    #[test]
    fn smoothing_is_as_calm_at_30_looks_a_second_as_at_8() {
        // What is left of a step after one second of looks, at each rate.
        let left = |hz: f64| (1.0 - smoothing(Duration::from_secs_f64(1.0 / hz), 0.12)).powf(hz);
        assert!((left(8.0) - left(30.0)).abs() < 1e-9);
        assert!((left(30.0) - (-1.0f64 / 0.12).exp()).abs() < 1e-9);
        assert_eq!(smoothing(Duration::from_millis(33), 0.0), 1.0);
    }

    #[test]
    fn a_locked_target_is_kept_over_a_nearer_stranger() {
        let now = Instant::now();
        let target = locked("person", [1.0, 0.5], now);
        let found = [
            candidate("person", [0.5, -0.3]), // nearer, and dead ahead-ish
            candidate("person", [1.1, 0.45]), // the target, moved 11 cm
        ];
        let pick = choose(Some(&target), &found, &standing(), &params(), now);
        assert_eq!(pick, Some(1));
    }

    /// Out of sight, the target stays locked rather than being swapped for whoever is visible —
    /// the memory decides when it is let go, not the next look.
    #[test]
    fn a_target_out_of_sight_is_not_replaced() {
        let now = Instant::now();
        let target = locked("person", [1.0, 0.5], now);
        let found = [candidate("person", [2.5, -1.0])];
        assert_eq!(
            choose(Some(&target), &found, &standing(), &params(), now),
            None
        );
        // Nor by a duck standing where the person was: the label is part of who it is.
        let found = [candidate("duck", [1.0, 0.5])];
        assert_eq!(
            choose(Some(&target), &found, &standing(), &params(), now),
            None
        );
    }

    /// The gate widens with time unseen: somebody walking behind a chair for a second comes out
    /// further on and is still the one.
    #[test]
    fn the_gate_widens_while_the_target_is_unseen() {
        let now = Instant::now();
        let target = locked("person", [1.0, 0.0], now);
        let found = [candidate("person", [2.0, 0.0])];
        assert_eq!(
            choose(Some(&target), &found, &standing(), &params(), now),
            None
        );
        let later = now + Duration::from_millis(1000);
        assert_eq!(
            choose(Some(&target), &found, &standing(), &params(), later),
            Some(0)
        );
    }

    /// **Queue leu leu.** With nothing locked, a duck takes the duck ahead of it, not a nearer one
    /// off to the side — which is how several ducks end up in a line rather than in a knot.
    #[test]
    fn unlocked_the_one_in_front_is_taken() {
        let found = [
            candidate("duck", [0.3, 0.35]), // 0.46 m, 49° to the left
            candidate("duck", [0.6, 0.02]), // 0.6 m, dead ahead
        ];
        let pick = choose(None, &found, &standing(), &params(), Instant::now());
        assert_eq!(pick, Some(1));
        // Turned to face the left one, it is the one ahead.
        let turned = Pose {
            yaw: 0.86,
            ..standing()
        };
        let pick = choose(None, &found, &turned, &params(), Instant::now());
        assert_eq!(pick, Some(0));
    }

    /// A "person" the duck detector says is a duck is not a candidate; a real person behind a
    /// duck — a large box the duck's covers a corner of — still is.
    #[test]
    fn a_person_box_on_a_duck_is_the_duck() {
        let fk = HeadFk::alpha();
        let pose = standing();
        let floor = floor_z(&pose, kinematics::Model::alpha().trunk_height_m());
        let duck = object("duck", [100.0, 400.0, 200.0, 560.0], [0.0, 0.3]);
        let fake = object("person", [98.0, 395.0, 205.0, 562.0], [0.0, 0.3]);
        let real = object("person", [300.0, 0.0, 700.0, 900.0], [0.1, 0.25]);
        let p = FollowParams {
            target: robotd_params::FollowTarget::Person,
            ..params()
        };
        let found = candidates(&fk, &CameraIntrinsics::alpha(), &[duck, fake, real], &pose, floor, &p);
        assert_eq!(found.len(), 1, "{found:?}");
        assert_eq!(found[0].label, "person");
    }

    /// The whole tick: a duck seen ahead and to the right is locked on, looked at and turned to
    /// on the right — the signs that matter on a robot.
    #[test]
    fn a_duck_on_the_right_is_turned_to_on_the_right() {
        let mut f = Follow::new(params(), CameraIntrinsics::alpha());
        push(
            &f,
            vec![object("duck", [500.0, 600.0, 600.0, 700.0], [0.3, 0.3])],
        );
        let drive = f.tick(&standing(), 0.0, Instant::now()).expect("active");
        assert_eq!(drive.state.target.as_deref(), Some("duck"));
        let [x, y] = drive.state.target_m.expect("on the floor");
        assert!(x > 0.2 && y < -0.05, "ahead and right: {x},{y}");
        let twist = drive.twist.expect("walking");
        assert!(twist[2] < 0.0, "turn right: {twist:?}");
        let head = drive.head.expect("looking");
        assert!(head[2] < 0.0, "head yaw right: {head:?}");
    }

    /// Close enough is a stop, and a target whose foot is below the picture is turned to but never
    /// walked at: its distance is only an upper bound.
    #[test]
    fn close_or_clipped_does_not_walk_closer() {
        let p = params();
        assert_eq!(walk([0.25, 0.0], 0.30, false, &p), [0.0, 0.0, 0.0]);
        let [vx, _, _] = walk([1.0, 0.0], 0.30, false, &p);
        assert!(vx > 0.0);
        let [vx, _, vyaw] = walk([1.0, 0.4], 0.30, true, &p);
        assert_eq!(vx, 0.0, "clipped: no closer");
        assert!(vyaw > 0.0, "but still turns to it");
    }

    /// A target unseen for `memory_ms` is let go, and the robot given back.
    #[test]
    fn a_lost_target_is_let_go_after_the_memory() {
        let mut f = Follow::new(
            FollowParams {
                memory_ms: 50,
                ..params()
            },
            CameraIntrinsics::alpha(),
        );
        push(
            &f,
            vec![object("person", [100.0, 0.0, 400.0, 900.0], [0.0, 0.3])],
        );
        assert!(
            f.tick(&standing(), 0.0, Instant::now())
                .unwrap()
                .twist
                .is_some()
        );
        let later = Instant::now() + Duration::from_millis(60);
        let drive = f.tick(&standing(), 0.0, later).unwrap();
        assert_eq!(drive.twist, None);
        assert_eq!(drive.state.target, None);
    }

    /// A Gaussian from a fixed seed: the same noise every run.
    struct Noise(u64);
    impl Noise {
        fn uniform(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        }
        fn gauss(&mut self) -> f64 {
            let (a, b) = (self.uniform(), self.uniform());
            (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
        }
        /// A sample with covariance `r`.
        fn sample(&mut self, r: [[f64; 2]; 2]) -> [f64; 2] {
            let l00 = r[0][0].sqrt();
            let l10 = r[1][0] / l00;
            let l11 = (r[1][1] - l10 * l10).max(0.0).sqrt();
            let (g0, g1) = (self.gauss(), self.gauss());
            [l00 * g0, l10 * g0 + l11 * g1]
        }
    }

    /// The aim's bearing error, degrees rms and worst, for a person walking `path(t)` seen at 30
    /// looks a second through pictures 60 ms old: the Kalman filter with `lead` against the
    /// old exponential smoothing (0.12 s) aiming at the place itself.
    fn aim_errors(path: &dyn Fn(f64) -> [f64; 2], accel: f64, lead: f64) -> ([f64; 2], [f64; 2]) {
        let t0 = Instant::now();
        let at = |t: f64| t0 + Duration::from_secs_f64(t);
        let bearing = |p: [f64; 2]| p[1].atan2(p[0]);
        let mut rng = Noise(7);
        let mut track: Option<Track> = None;
        let mut smooth: Option<[f64; 2]> = None;
        let (mut kalman, mut old) = (Vec::new(), Vec::new());
        let k = smoothing(Duration::from_secs_f64(1.0 / 30.0), 0.12);
        for i in 0..300 {
            let now = 1.0 + i as f64 / 30.0;
            let taken = now - 0.06;
            let truth = path(taken);
            let d = truth[0].hypot(truth[1]);
            let r = noise([0.0, 0.0], truth, foot_range_sigma(d, false));
            let e = rng.sample(r);
            let z = [truth[0] + e[0], truth[1] + e[1]];
            match track.as_mut() {
                None => track = Some(Track::new(z, r, at(taken))),
                Some(t) => {
                    t.predict(at(taken), accel);
                    t.update(z, r);
                }
            }
            let s = smooth.get_or_insert(z);
            *s = [s[0] + k * (z[0] - s[0]), s[1] + k * (z[1] - s[1])];
            if now < 2.0 {
                continue; // a second to lock on and learn the pace
            }
            // Where the head will be looking once it gets there: `lead` from now.
            let goal = bearing(path(now + lead));
            let aim = track.as_ref().unwrap().at(at(now + lead));
            kalman.push((bearing(aim) - goal).to_degrees());
            old.push((bearing(*s) - goal).to_degrees());
        }
        let stats = |v: &[f64]| {
            let rms = (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64).sqrt();
            [rms, v.iter().fold(0.0f64, |m, x| m.max(x.abs()))]
        };
        (stats(&kalman), stats(&old))
    }

    /// **The point of the filter.** A person crossing 1 m/s, 1.5 m in front: smoothing aims
    /// 12-17° behind where the head arrives, the Kalman filter with the lead within a few
    /// degrees — well inside the ±19° each side of the picture's middle. And a person standing
    /// still is not made to jitter much by the velocity it estimates.
    #[test]
    fn the_filter_keeps_up_with_a_person_crossing_and_stays_calm_on_one_standing() {
        let p = FollowParams::default();
        let lead = p.lead_ms / 1000.0;
        let crossing = |t: f64| [1.5, -2.0 + 1.0 * t];
        let (kalman, old) = aim_errors(&crossing, p.accel_mps2, lead);
        eprintln!("crossing: kalman rms {:.1} max {:.1} | smoothed rms {:.1} max {:.1}", kalman[0], kalman[1], old[0], old[1]);
        // Worst case: as they pass in front, where the bearing turns fastest.
        assert!(old[1] > 12.0, "the old way lags: {old:?}");
        assert!(kalman[1] < 6.0, "{kalman:?}");
        let standing = |_: f64| [1.5, 0.3];
        let (kalman, _) = aim_errors(&standing, p.accel_mps2, lead);
        eprintln!("standing: kalman rms {:.1} max {:.1}", kalman[0], kalman[1]);
        assert!(kalman[0] < 2.5 && kalman[1] < 6.0, "{kalman:?}");
        // Walking away and coming back: along the line of sight, the bearing is easy.
        let away = |t: f64| [0.8 * t, 0.2];
        let (kalman, _) = aim_errors(&away, p.accel_mps2, lead);
        assert!(kalman[0] < 2.0, "{kalman:?}");
    }

    /// The tuning sweep behind the defaults: `cargo test -p robotd tuning_sweep -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn tuning_sweep() {
        let crossing = |t: f64| [1.5, -2.0 + 1.0 * t];
        let near = |t: f64| [0.8, -1.3 + 0.7 * t];
        let standing = |_: f64| [1.5, 0.3];
        // Back and forth across, 1.07 m/s, turning on the spot every 1.5 s.
        let zigzag = |t: f64| {
            let ph = (t / 3.0).rem_euclid(1.0);
            [1.5, -0.8 + 1.6 * if ph < 0.5 { 2.0 * ph } else { 2.0 - 2.0 * ph }]
        };
        for accel in [0.5, 1.0, 1.5, 2.0, 3.0, 5.0] {
            for lead in [0.0, 0.15, 0.25, 0.35] {
                let (c, oc) = aim_errors(&crossing, accel, lead);
                let (n, _) = aim_errors(&near, accel, lead);
                let (s, os) = aim_errors(&standing, accel, lead);
                let (z, oz) = aim_errors(&zigzag, accel, lead);
                eprintln!("accel {accel:.1} lead {lead:.2}: crossing {:.1}/{:.1} near {:.1}/{:.1} standing {:.1}/{:.1} zigzag {:.1}/{:.1} | old crossing {:.1}/{:.1} standing {:.1}/{:.1} zigzag {:.1}/{:.1}", c[0], c[1], n[0], n[1], s[0], s[1], z[0], z[1], oc[0], oc[1], os[0], os[1], oz[0], oz[1]);
            }
        }
    }

    /// The filter learns a steady walk's velocity and carries the place on it, but not forever.
    #[test]
    fn a_steady_walk_is_carried_on_its_velocity_for_a_while() {
        let t0 = Instant::now();
        let r = noise([0.0, 0.0], [1.0, 0.0], 0.02);
        let mut t = Track::new([1.0, 0.0], r, t0);
        for i in 1..=30 {
            let at = t0 + Duration::from_millis(33 * i);
            t.predict(at, 1.5);
            t.update([1.0, 0.033 * i as f64], r);
        }
        let v = t.velocity();
        assert!((v[1] - 1.0).abs() < 0.15 && v[0].abs() < 0.1, "{v:?}");
        let last = t0 + Duration::from_millis(990);
        let ahead = t.at(last + Duration::from_millis(300));
        assert!((ahead[1] - (t.x[1] + 0.3 * v[1])).abs() < 1e-9);
        // Unseen for seconds, it does not run off: COAST_S at most.
        let far = t.at(last + Duration::from_secs(5));
        assert!((far[1] - (t.x[1] + COAST_S * v[1])).abs() < 1e-9);
    }

    /// The ToF's distance: the nearer half of the beams in the middle of the box, above the
    /// floor — not the wall behind, not a chair beside, not the floor.
    #[test]
    fn the_tof_measures_the_target_not_the_wall_behind_or_a_chair_beside() {
        let mut c = candidate("person", [2.0, 0.0]);
        c.span = Some([-0.1, 0.1]);
        let hit = |x: f64, y: f64, height: f64| Hit { at: [x, y], height };
        let hits = [
            hit(0.62, 0.0, 0.5),  // the person
            hit(0.60, 0.02, 0.9), // the person
            hit(0.65, -0.03, 1.2), // the person
            hit(2.5, 0.05, 0.8),  // the wall behind, between their legs
            hit(0.3, 0.3, 0.4),   // a chair to the left, outside the box's middle
            hit(0.4, 0.0, 0.01),  // the floor
        ];
        let d = tof_distance(&hits, &c, None).expect("in the beams");
        assert!((0.59..=0.63).contains(&d), "{d}");
        assert_eq!(tof_distance(&hits[3..], &c, None), None, "the wall alone is one beam: not enough");
        c.span = None;
        assert_eq!(tof_distance(&hits, &c, None), None);
    }

    /// Too close with the distance known, it backs off; with only an upper bound, it does not.
    /// At the stop distance it keeps facing the target, so the head comes back to the middle.
    #[test]
    fn too_close_backs_off_when_the_distance_is_known() {
        let p = FollowParams::default();
        let [vx, _, _] = walk([0.15, 0.0], 0.30, false, &p);
        assert!(vx < 0.0 && vx >= -p.vx_back_max, "{vx}");
        assert_eq!(walk([0.15, 0.0], 0.30, true, &p)[0], 0.0, "clipped: no distance to trust");
        assert_eq!(walk([0.27, 0.0], 0.30, false, &p), [0.0, 0.0, 0.0], "inside the band: still");
        let [vx, _, vyaw] = walk([0.25, 0.08], 0.30, false, &p);
        assert_eq!(vx, 0.0);
        assert!(vyaw > 0.0, "keeps facing it");
        let no_back = FollowParams { vx_back_max: 0.0, ..p };
        assert_eq!(walk([0.15, 0.0], 0.30, false, &no_back)[0], 0.0);
    }

    /// The head puts the target in the middle of the picture, not on the lens axis: a target
    /// seen through the centre ray is where the head already looks, and the state says it is
    /// 0° off the middle.
    #[test]
    fn the_target_is_kept_in_the_middle_of_the_picture() {
        let intr = CameraIntrinsics::alpha();
        let centre = intr.centre_ray();
        assert!(centre[0].atan().to_degrees().abs() > 4.0, "this lens is off centre: {centre:?}");
        let fk = HeadFk::alpha();
        let pose = standing();
        let floor = floor_z(&pose, kinematics::Model::alpha().trunk_height_m());
        let mut box_px = [310.0, 300.0, 410.0, 980.0]; // a person in the middle across
        let mut o = object("person", box_px, intr.upright_ray(360.0, 980.0));
        o.ray = intr.upright_ray(360.0, 640.0);
        let found = candidates(&fk, &intr, &[o.clone()], &pose, floor, &params());
        assert!(found[0].off_centre_deg[0].abs() < 0.2, "{:?}", found[0].off_centre_deg);
        // Down the box: AIM_FROM_TOP of its height, below its middle (y 640).
        let aim_y = 300.0 + AIM_FROM_TOP * 680.0;
        let down = (intr.upright_ray(360.0, aim_y)[1].atan() - centre[1].atan()).to_degrees();
        assert!((found[0].off_centre_deg[1] - down).abs() < 0.01, "{:?} vs {down}", found[0].off_centre_deg);
        assert!(aim_y > 640.0 + 50.0);
        box_px[0] += 200.0;
        box_px[2] += 200.0;
        o.box_px = box_px;
        o.ray = intr.upright_ray(560.0, 640.0);
        let found = candidates(&fk, &intr, &[o], &pose, floor, &params());
        assert!(found[0].off_centre_deg[0] > 8.0, "right of the middle: {:?}", found[0].off_centre_deg);
    }

    /// **The cascade.** A duck whose head goes 45 % of the way it is told, 0.4 s late, and whose
    /// trunk turns 0.3 s late with a gait's sway on it, following a person: the picture comes
    /// back to them, and the trunk turns until the head looks straight ahead.
    fn follow_loop(p: FollowParams, person: &dyn Fn(f64) -> f64) -> (Vec<f64>, Vec<f64>) {
        let home = head_home();
        let mut f = Follow::new(p, CameraIntrinsics::alpha());
        let t0 = Instant::now();
        let dt = 0.02;
        let mut pose = Pose { head: home, ..standing() };
        let (mut heads, mut turns) = (vec![0.0; 14], vec![0.0; 7]);
        let (mut rate, mut misses, mut held) = (0.0, Vec::new(), Vec::new());
        for i in 0..600 {
            let t = i as f64 * dt;
            let now = t0 + Duration::from_secs_f64(t);
            let at = |t: f64| [1.5 * person(t).cos(), 1.5 * person(t).sin()];
            let (a, b) = (at(t), at(t + 0.01));
            let mut track = Track::new(a, [[0.01, 0.0], [0.0, 0.01]], now);
            track.x[2] = (b[0] - a[0]) / 0.01;
            track.x[3] = (b[1] - a[1]) / 0.01;
            f.target = Some(Locked { label: "person".into(), track, look_z: 0.4, clipped: false, seen: now, ranged: None });
            let drive = f.tick(&pose, 0.0, now).unwrap();
            heads.push(drive.head.unwrap()[2]);
            turns.push(drive.twist.unwrap()[2]);
            pose.head[2] += dt / 0.12 * (0.45 * heads[heads.len() - 14] - pose.head[2]);
            rate += dt / 0.16 * (turns[turns.len() - 7] - rate);
            pose.yaw += dt * (rate + 0.3 * (std::f64::consts::TAU * 1.8 * t).sin());
            pose.imu = [(pose.yaw / 2.0).cos(), 0.0, 0.0, (pose.yaw / 2.0).sin()];
            let rel = [a[0], a[1], 0.4 - pose.odom[2]];
            let on = f.fk.look_through(in_trunk(&pose, rel), pose.head[0], f.centre).joints;
            misses.push((on[2] - pose.head[2]).to_degrees());
            held.push((person(t) - pose.yaw).to_degrees());
        }
        (misses, held)
    }

    #[test]
    fn the_head_centres_the_person_and_the_trunk_brings_the_head_back() {
        let rms = |v: &[f64]| (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64).sqrt();
        let p = || FollowParams { vyaw_max: 1.5, ..params() };
        let open = || FollowParams { k_head: 0.0, turn_lead: 0.0, ..p() };
        for (name, person, limit) in [
            ("aside", (&|_| 0.8) as &dyn Fn(f64) -> f64, 5.0),
            ("crossing", &|t: f64| 0.6 * (t - 1.0).max(0.0), 7.0),
        ] {
            let (miss, held) = follow_loop(p(), person);
            let (old, old_held) = follow_loop(open(), person);
            eprintln!("{name}: picture miss {:.1} (without {:.1}), person off ahead {:.1} (without {:.1}) deg rms",
                rms(&miss[250..]), rms(&old[250..]), rms(&held[250..]), rms(&old_held[250..]));
            assert!(rms(&miss[250..]) < limit, "{name}: {}", rms(&miss[250..]));
            assert!(rms(&held[250..]) < 10.0, "{name}: {}", rms(&held[250..]));
        }
    }

    /// **Past `pull_deg` the legs pull the head back to the middle**: sooner there than without, no
    /// swinging past; short of it nothing changes.
    #[test]
    fn a_head_far_off_is_pulled_back_to_the_middle() {
        let pull = || FollowParams { vyaw_max: 1.5, pull_deg: 80.0, vyaw_pull: 2.0, ..params() };
        let none = || FollowParams { pull_deg: 0.0, ..pull() };
        for deg in [60.0f64, 90.0, 110.0, -110.0] {
            let at = move |_: f64| deg.to_radians();
            let (_, held) = follow_loop(pull(), &at);
            let (_, old) = follow_loop(none(), &at);
            let there = |v: &[f64]| v.iter().position(|x| x.abs() < 15.0).unwrap() as f64 * 0.02;
            let past = |v: &[f64]| v.iter().map(|x| -x * deg.signum()).fold(0.0, f64::max);
            eprintln!("{deg}: within 15 deg after {:.2} s (without {:.2}), past the middle {:.1} (without {:.1}) deg",
                there(&held), there(&old), past(&held), past(&old));
            if deg.abs() < 80.0 {
                assert_eq!(held, old);
            } else {
                assert!(there(&held) < there(&old));
            }
            assert!(past(&held) < 15.0);
            assert!(held[300..].iter().all(|x| x.abs() < 15.0));
        }
        // Someone circling the duck.
        for rate in [0.6, 1.0, 1.4] {
            let round = move |t: f64| rate * t;
            let far = |v: Vec<f64>| v[100..].iter().fold(0.0f64, |m, x| m.max(x.abs()));
            eprintln!("circling at {rate} rad/s: furthest off {:.0} (without {:.0}) deg",
                far(follow_loop(pull(), &round).1), far(follow_loop(none(), &round).1));
        }
    }

    /// Head commands are offsets from home: a target the head already looks at from its home
    /// pose asks for no more than nothing.
    #[test]
    fn a_target_already_looked_at_asks_the_head_for_nothing() {
        let mut f = Follow::new(params(), CameraIntrinsics::alpha());
        let pose = Pose { head: head_home(), ..standing() };
        let cam = f.fk.camera_in_trunk_cv2(pose.head);
        let ray = cam.quat.rotate([f.centre[0], f.centre[1], 1.0]);
        let at: [f64; 3] = std::array::from_fn(|i| cam.pos[i] + 1.5 * ray[i]);
        let now = Instant::now();
        f.target = Some(Locked {
            label: "person".into(),
            track: Track::new([at[0], at[1]], [[0.01, 0.0], [0.0, 0.01]], now),
            look_z: at[2] + pose.odom[2],
            clipped: false,
            seen: now,
            ranged: None,
        });
        let head = f.tick(&pose, 0.0, now).unwrap().head.unwrap();
        assert!(head[1].abs() < 0.02 && head[2].abs() < 0.02, "{head:?}");
    }

    /// A post standing on the floor: centre, radius, height.
    type Post = ([f64; 2], f64, f64);

    /// What a run of [`past`] came to.
    #[derive(Debug)]
    struct Run {
        /// The closest the duck's middle came to a post's face, metres.
        closest: f64,
        /// The closest it came to the person's face.
        person: f64,
        /// Where it ended.
        end: [f64; 2],
        /// Seconds spent going round something, and standing with nowhere to go.
        round: f64,
        blocked: f64,
        /// How often the target was dropped.
        lost: usize,
    }

    /// Where a camera ray lands in the upright picture: [`CameraIntrinsics::upright_ray`] undone.
    fn pixel(intr: &CameraIntrinsics, ray: [f64; 2]) -> [f64; 2] {
        let mut px = intr.upright_size().map(|n| f64::from(n) / 2.0);
        for _ in 0..40 {
            let got = intr.upright_ray(px[0], px[1]);
            px = std::array::from_fn(|i| px[i] + 0.7 * intr.fx * (ray[i] - got[i]));
        }
        px
    }

    /// The person as the detector boxes them at `pose`: cut off by the picture's edges, their feet
    /// covered by a post in front. `None` out of the picture.
    fn boxed(intr: &CameraIntrinsics, pose: &Pose, person: [f64; 2], posts: &[Post]) -> Option<proto::SeenObject> {
        let fk = HeadFk::alpha();
        let camera = fk.camera_in_trunk_cv2(pose.head);
        let attitude = imu_quat(pose.imu);
        let (o, _) = camera_in_world(&fk, pose, [0.0, 0.0]);
        let ray = |p: [f64; 3]| {
            let v = attitude.conjugate().rotate(std::array::from_fn(|i| p[i] - o[i]));
            let v = camera.quat.conjugate().rotate(v);
            (v[2] > 0.05).then(|| [v[0] / v[2], v[1] / v[2]])
        };
        let (dx, dy) = (person[0] - o[0], person[1] - o[1]);
        let d = dx.hypot(dy);
        let mut foot = 0.0f64;
        for (at, radius, height) in posts {
            let (x, y) = (at[0] - o[0], at[1] - o[1]);
            let (along, off) = ((x * dx + y * dy) / d, (x * dy - y * dx).abs() / d);
            if along > 0.0 && along < d && off < *radius {
                foot = foot.max(o[2] + (height - o[2]) * d / along);
            }
        }
        let side = |s: f64, z: f64| ray([person[0] - 0.12 * s * dy / d, person[1] + 0.12 * s * dx / d, z]);
        let [left, right, top, low] = [side(1.0, 0.3)?, side(-1.0, 0.3)?, side(0.0, 1.7)?, side(0.0, foot)?];
        let [w, h] = intr.upright_size().map(f64::from);
        // The lens model folds far outside the picture: only near it is a pixel worth asking for.
        let edge = |r: [f64; 2]| pixel(intr, [r[0].clamp(-0.55, 0.55), r[1].clamp(-0.9, 0.9)]);
        let (x0, x1) = (edge([left[0], 0.0])[0].max(0.0), edge([right[0], 0.0])[0].min(w));
        let (y0, y1) = (edge([0.0, top[1]])[1].max(0.0), edge([0.0, low[1]])[1]);
        if x1 - x0 < 20.0 || y0 >= h || y1 <= 0.0 {
            return None;
        }
        let bottom = y1.min(h - 1.0);
        let mut seen = object("person", [x0, y0, x1, bottom], intr.upright_ray((x0 + x1) / 2.0, bottom));
        seen.clipped = y1 >= h - 1.0;
        Some(seen)
    }

    /// Follow a person walking `path` past posts for 40 s, everything as it comes on the duck: the
    /// picture and the ToF each late, each from the pose of its own moment.
    fn past(path: &dyn Fn(f64) -> [f64; 2], posts: &[Post], avoid: bool) -> Run {
        let mut f = Follow::new(FollowParams { avoid, vyaw_max: 1.5, person_stop_m: 0.4, vx_max: 0.3, vx_back_max: 0.25, ..params() }, CameraIntrinsics::alpha());
        let rp = kinematics::tof::Reprojector::alpha();
        let (t0, dt) = (Instant::now(), 0.02);
        let mut pose = Pose { head: head_home(), ..standing() };
        let (mut v, mut w) = (0.0, 0.0);
        let mut run = Run { closest: f64::INFINITY, person: f64::INFINITY, end: [0.0; 2], round: 0.0, blocked: 0.0, lost: 0 };
        let mut frames = std::collections::VecDeque::new();
        let mut looks = std::collections::VecDeque::new();
        let mut noise = Noise(11);
        let mut held = false;
        for i in 0..2000 {
            let t = i as f64 * dt;
            let now = t0 + Duration::from_secs_f64(t);
            let person = path(t);
            if i % 3 == 0 {
                let sensor = rp.sensor_in_trunk(pose.head);
                let turn = imu_quat(pose.imu);
                let o = turn.rotate(sensor.pos);
                let o = [o[0] + pose.odom[0], o[1] + pose.odom[1], o[2] + pose.odom[2]];
                let ranges = std::array::from_fn(|k| {
                    let d = turn.rotate(sensor.quat.rotate(rp.beams()[k]));
                    let mut r = if d[2] < 0.0 { -o[2] / d[2] } else { 9.0 };
                    let flat = d[0].hypot(d[1]);
                    for (at, radius, height) in posts.iter().copied().chain([(person, 0.12, 1.7)]) {
                        let (x, y) = (at[0] - o[0], at[1] - o[1]);
                        let along = (x * d[0] + y * d[1]) / flat;
                        let off = (x * d[1] - y * d[0]).abs() / flat;
                        let hit = (along - (radius * radius - off * off).max(0.0).sqrt()) / flat;
                        if along > 0.0 && off < radius && (0.0..=height).contains(&(o[2] + hit * d[2])) {
                            r = r.min(hit);
                        }
                    }
                    (r < 3.5).then_some(r * (1.0 + 0.02 * noise.gauss()))
                });
                frames.push_back((i + 3, Arc::new(TofFrame { ranges, at: now })));
            }
            if i % 2 == 0 {
                looks.push_back((i + 4, boxed(&CameraIntrinsics::alpha(), &pose, person, posts)));
            }
            while frames.front().is_some_and(|(due, _)| *due <= i) {
                f.shared.tof.store(frames.pop_front().map(|(_, frame)| frame));
            }
            while looks.front().is_some_and(|(due, _)| *due <= i) {
                let seq = f.shared.seq.fetch_add(1, Ordering::Relaxed) + 1;
                f.shared.latest.store(Some(Arc::new(Sighting {
                    seen: proto::ObjectsSeen {
                        objects: looks.pop_front().unwrap().1.into_iter().collect(),
                        age_ms: Some(80.0),
                        ..Default::default()
                    },
                    at: now,
                    seq,
                })));
            }
            let drive = f.tick(&pose, 0.0, now).unwrap();
            let (head, twist) = (drive.head.unwrap_or([0.0; 4]), drive.twist.unwrap_or([0.0; 3]));
            run.round += if drive.state.avoiding_deg.is_some() { dt } else { 0.0 };
            run.blocked += if drive.state.blocked { dt } else { 0.0 };
            run.lost += usize::from(held && drive.head.is_none());
            held = drive.head.is_some();
            let home = head_home();
            pose.head[1] += dt / 0.28 * (home[1] + 0.4 * head[1] - pose.head[1]);
            pose.head[2] += dt / 0.28 * (0.8 * head[2] - pose.head[2]);
            // No step for a small turn on the spot, as walk7i.
            let turn = if twist[0].abs() < 0.03 && twist[2].abs() < 0.3 { 0.0 } else { twist[2] };
            v += dt / 0.3 * (0.75 * twist[0] - v);
            w += dt / 0.3 * (turn - w);
            pose.yaw += dt * w;
            pose.odom[0] += dt * v * pose.yaw.cos();
            pose.odom[1] += dt * v * pose.yaw.sin();
            pose.imu = [(pose.yaw / 2.0).cos(), 0.0, 0.0, (pose.yaw / 2.0).sin()];
            let from = |at: [f64; 2]| (at[0] - pose.odom[0]).hypot(at[1] - pose.odom[1]);
            for (at, radius, _) in posts {
                run.closest = run.closest.min(from(*at) - radius);
            }
            run.person = run.person.min(from(person) - 0.12);
            run.end = [pose.odom[0], pose.odom[1]];
        }
        run
    }

    /// **It goes round a chair leg to the person** — and would have walked into it otherwise.
    #[test]
    fn a_post_in_the_way_is_walked_round() {
        let still = |_: f64| [2.0, 0.0];
        for post in [([0.9, 0.0], 0.05, 0.4), ([0.9, 0.08], 0.05, 1.0), ([1.0, -0.05], 0.12, 0.3)] {
            let without = past(&still, &[post], false);
            let run = past(&still, &[post], true);
            eprintln!("{post:?}: {run:.2?}\n   without: {without:.2?}");
            assert!(without.closest < 0.10, "without avoiding it walks into {post:?}");
            assert!(run.closest > 0.10, "{post:?}: {run:?}");
            assert!((run.end[0] - 2.0).hypot(run.end[1]) < 0.65, "{post:?}: {run:?}");
        }
    }

    /// A wall between it and the person: it does not walk into it.
    #[test]
    fn a_wall_is_not_walked_into() {
        let wall: Vec<Post> = (-12..=12).map(|i| ([0.9, f64::from(i) * 0.08], 0.05, 0.3)).collect();
        let run = past(&|_| [2.0, 0.0], &wall, true);
        eprintln!("wall: {run:.2?}");
        assert!(run.closest > 0.10, "{run:?}");
    }

    /// **The person is not an obstacle** (2026-12-30: 57 s of 140 spent going round something, mostly
    /// their legs): standing, walking off and coming close, on an open floor nothing is gone
    /// round, and the distance is kept.
    #[test]
    fn the_person_is_followed_and_not_gone_round() {
        let paths: [(&str, &dyn Fn(f64) -> [f64; 2]); 3] = [
            ("standing", &|_| [1.2, 0.2]),
            ("strolling", &|t| [1.0 + 0.15 * t, 0.5 * (0.4 * t).sin()]),
            ("pacing", &|t| [1.3 + 0.4 * (0.5 * t).sin(), 0.6 * (0.3 * t).sin()]),
        ];
        for (name, path) in paths {
            let run = past(path, &[], true);
            eprintln!("{name}: {run:.2?}");
            assert!(run.round + run.blocked < 1.0, "{name}: {run:?}");
            assert!(run.person > 0.18, "{name}: {run:?}");
        }
    }

    /// A box lying in front of the person is not the person: the distance is theirs.
    #[test]
    fn a_box_in_front_of_the_person_is_not_them() {
        let mut c = candidate("person", [1.5, 0.0]);
        c.span = Some([-0.2, 0.2]);
        let hit = |x: f64, y: f64, height: f64| Hit { at: [x, y], height };
        let hits = [
            hit(0.60, 0.0, 0.10),
            hit(0.61, 0.03, 0.20),
            hit(1.40, 0.05, 0.50),
            hit(1.42, -0.05, 0.70),
            hit(3.0, 0.1, 0.60),
            hit(3.0, -0.1, 0.60),
        ];
        assert_eq!(tof_distance(&hits, &c, Some(1.5)).map(|d| (d * 10.0).round()), Some(14.0));
        c.tof_m = Some(1.4);
        assert!(is_target(&hits[2], &c) && !is_target(&hits[0], &c));
        // Their feet covered, the foot ray says 3 m: tall as they are, they are still them.
        assert_eq!(tof_distance(&hits[..4], &c, Some(3.0)).map(|d| (d * 10.0).round()), Some(14.0));
    }

    /// With `id_look_s`, a person is looked at that long with the legs still, then locked on to
    /// once, and walked to.
    #[test]
    fn a_person_is_looked_at_before_being_followed() {
        let mut f = Follow::new(FollowParams { id_look_s: 3.0, ..params() }, CameraIntrinsics::alpha());
        let t0 = Instant::now();
        let mut called = Vec::new();
        for i in 0..50u64 {
            let t = i as f64 / 10.0;
            let now = t0 + Duration::from_secs_f64(t);
            let mut o = object("person", [100.0, 0.0, 400.0, 900.0], [0.0, 0.3]);
            o.looks = vec![100, 20, 3];
            f.shared.latest.store(Some(Arc::new(Sighting {
                seen: proto::ObjectsSeen { objects: vec![o], ..Default::default() },
                at: now,
                seq: i + 1,
            })));
            let drive = f.tick(&standing(), 0.0, now).unwrap();
            assert!(drive.head.is_some());
            assert_eq!(drive.twist.is_some(), t >= 3.0, "{t}: {:?}", drive.state);
            if drive.locked {
                called.push(t);
            }
        }
        assert_eq!(called, [3.0]);
    }

    /// Off is off.
    #[test]
    fn switched_off_asks_for_nothing() {
        let mut f = Follow::new(FollowParams::default(), CameraIntrinsics::alpha());
        push(&f, vec![object("duck", [0.0; 4], [0.0, 0.3])]);
        assert_eq!(f.tick(&standing(), 0.0, Instant::now()), None);
    }
}
