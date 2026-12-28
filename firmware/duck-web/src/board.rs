//! The board itself, read from sysfs.

use std::fs;

/// Hottest thermal zone in °C, the one the kernel throttles on. None when there is none.
pub fn hottest_c() -> Option<f64> {
    fs::read_dir("/sys/class/thermal")
        .ok()?
        .filter_map(|e| fs::read_to_string(e.ok()?.path().join("temp")).ok())
        .filter_map(|t| t.trim().parse::<f64>().ok())
        .map(|m| m / 1000.0)
        .filter(|c| *c > 0.0)
        .reduce(f64::max)
}

/// CPU held below its own limit by the thermal governor.
pub fn throttled() -> bool {
    let read = |f: &str| fs::read_to_string(format!("/sys/devices/system/cpu/cpufreq/policy0/{f}")).ok()?.trim().parse::<u64>().ok();
    match (read("scaling_cur_freq"), read("scaling_max_freq")) {
        // the cap we set (1.104 GHz) is scaling_max; cooling lowers it further
        (Some(_), Some(max)) => max < 1_104_000,
        _ => false,
    }
}
