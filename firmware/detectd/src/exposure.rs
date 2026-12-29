//! Auto exposure for when `detectd` is the camera's only reader.
//!
//! The sensor has none of its own and Rockchip's 3A server does not steer it: `mediad` meters its
//! frames and writes exposure and gains itself. With `mediad`'s capture asleep nobody does, and
//! the picture stays wherever it was left — on the duck, a mean luma of 4. So while `mediad` is
//! not capturing, this loop does `mediad`'s job on the small picture; while it is, it keeps its
//! hands off, because two loops on one sensor fight.

/// IMX219 control ids (`v4l2-ctl -d /dev/v4l-subdev3 -l`).
pub const EXPOSURE: u32 = 0x0098_0911;
pub const DIGITAL_GAIN: u32 = 0x0098_0913;
pub const ANALOGUE_GAIN: u32 = 0x009e_0903;

/// The mean luma `mediad` meters to.
pub const TARGET: f64 = 90.0;
/// Exposure lines: `mediad`'s own ceiling, under the 30 fps frame length.
pub const EXPOSURE_MAX: i32 = 1700;
/// Analogue gain, 256 = 1×: the sensor's range.
pub const ANALOGUE_MAX: i32 = 2816;
/// Digital gain, 256 = 1×: capped well under the sensor's 170× — noise, not picture, past this.
pub const DIGITAL_MAX: i32 = 4096;

/// `(exposure, analogue, digital)`.
pub type Setting = (i32, i32, i32);

/// The next setting for a picture whose mean luma is `mean`, or `None` to leave it.
///
/// Exposure first (cleanest), then analogue gain, then digital. A step moves at most 2.5× either
/// way and a tenth either side of the target is left alone, so it settles instead of hunting.
pub fn step(mean: f64, now: Setting) -> Option<Setting> {
    let mean = mean.max(1.0);
    if (mean / TARGET).ln().abs() < 0.1 {
        return None;
    }
    let (e, a, d) = (now.0.max(1) as f64, now.1.max(256) as f64, now.2.max(256) as f64);
    let total = e * a / 256.0 * d / 256.0;
    let want = total * (TARGET / mean).powf(0.7).clamp(0.4, 2.5);
    let e2 = want.clamp(1.0, EXPOSURE_MAX as f64);
    let a2 = (256.0 * want / e2).clamp(256.0, ANALOGUE_MAX as f64);
    let d2 = (256.0 * 256.0 * want / (e2 * a2)).clamp(256.0, DIGITAL_MAX as f64);
    let next = (e2.round() as i32, a2.round() as i32, d2.round() as i32);
    (next != now).then_some(next)
}

/// Whether `mediad` is capturing, from what it publishes: then it owns exposure.
pub fn mediad_capturing() -> bool {
    std::fs::read_to_string("/run/mediad/capture.json")
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .and_then(|v| v.get("active").and_then(|a| a.as_bool()))
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_dark_picture_raises_exposure_before_gain() {
        let (e, a, d) = step(4.0, (159, 256, 256)).unwrap();
        assert!(e > 159 && a == 256 && d == 256, "{e} {a} {d}");
    }

    #[test]
    fn exposure_full_moves_on_to_analogue_then_digital_gain() {
        let (e, a, d) = step(20.0, (1700, 256, 256)).unwrap();
        assert_eq!(e, 1700);
        assert!(a > 256 && d == 256);
        let (_, a, d) = step(20.0, (1700, 2816, 256)).unwrap();
        assert_eq!(a, 2816);
        assert!(d > 256);
    }

    #[test]
    fn near_the_target_it_rests() {
        assert_eq!(step(92.0, (800, 512, 256)), None);
    }

    #[test]
    fn a_bright_picture_drops_gain_first() {
        let (e, a, _) = step(200.0, (1700, 2000, 256)).unwrap();
        assert_eq!(e, 1700);
        assert!(a < 2000);
    }

    #[test]
    fn it_converges_on_a_linear_scene() {
        // Luma proportional to exposure × gains, 4 at the start.
        let mut s = (159, 256, 256);
        let k = 4.0 / 159.0;
        for _ in 0..20 {
            let luma = (k * s.0 as f64 * s.1 as f64 / 256.0 * s.2 as f64 / 256.0).min(255.0);
            match step(luma, s) {
                Some(n) => s = n,
                None => break,
            }
        }
        let luma = k * s.0 as f64 * s.1 as f64 / 256.0 * s.2 as f64 / 256.0;
        assert!((luma / TARGET).ln().abs() < 0.1, "{luma} at {s:?}");
    }
}
