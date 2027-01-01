//! Offline measurements for a finished clip on the public Ajian exchange rig.
//! Only the feet count as support. External props and angular momentum are unknown.

#[path = "check_report.rs"]
mod check_report;
use crate::compose::{Clip, Side};
use crate::digits::{LABELS, Pose51, World51, palm, tip, unit};
pub use check_report::{check, report};
use glam::{DQuat, DVec2, DVec3, Vec3Swizzles};
use serde::Serialize;
use std::ops::Range;

const G: f64 = 9.81;
const TOUCH_M: f64 = 0.004;
const SLIDE_M: f64 = 0.01;
const DIP_M: f64 = 0.01;
const POP_M: f64 = 0.01;
const ALONE_RATIO: f64 = 4.;
const FOLD_DEG: f64 = 120.;
const PALM_DEG: f64 = 20.;
const FOLLOW_RATIO: f64 = 0.30;
const FALL_G: f64 = 1.3;
const LOAD_WEIGHTS: f64 = 5.;
const GRIP_LIMIT: f64 = 1.;
const LEAN_M: f64 = 0.05;
const SPAN_S: f64 = 0.1;
const STILL_S: f64 = 0.3;
const FIRM: [usize; 4] = [0, 1, 3, 4];
const SOLES: [&str; 6] = [
    "leftFoot heel",
    "leftFoot ball",
    "leftFoot toe",
    "rightFoot heel",
    "rightFoot ball",
    "rightFoot toe",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckError {
    TooShort,
    InvalidDuration,
    InvalidPose(usize),
    NonFiniteMeasurement,
}

impl std::fmt::Display for CheckError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TooShort => f.write_str("expected at least nine frames"),
            Self::InvalidDuration => f.write_str("expected a finite positive frame duration"),
            Self::InvalidPose(i) => write!(f, "invalid root or rotation at frame {i}"),
            Self::NonFiniteMeasurement => f.write_str("motion exceeds numeric range"),
        }
    }
}
impl std::error::Error for CheckError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Slide,
    Dip,
    Pop,
    Fingers,
    Follow,
    Fall,
    Load,
    Grip,
    Balance,
}

/// Time and inclusive span in seconds. Follow reports both turns in degrees.
#[derive(Debug, Clone, Serialize)]
pub struct Finding {
    pub kind: Kind,
    pub text: String,
    pub at: f64,
    pub value: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub part: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub span: Option<[f64; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub palm: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub digits: Option<f64>,
}

/// Distances in metres, fold in degrees, fall and fitted flight in g,
/// load in body weights, grip as friction coefficient, stood in seconds.
#[derive(Debug, Default, Serialize)]
pub struct Measurements {
    pub seconds: f64,
    pub frames: usize,
    pub fps: f64,
    pub level: f64,
    pub plants: usize,
    pub slide: f64,
    pub dip: f64,
    pub pop: f64,
    pub fold: f64,
    pub fall: f64,
    pub flights: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub flight: Option<f64>,
    pub load: f64,
    pub grip: f64,
    pub stood: f64,
    pub lean: f64,
    pub found: Vec<Finding>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub props: Vec<String>,
}

fn rounded(x: f64, scale: f64) -> f64 {
    (x * scale).round_ties_even() / scale
}

impl Measurements {
    fn note(
        &mut self,
        kind: Kind,
        dt: f64,
        frame: usize,
        value: f64,
        part: Option<&'static str>,
        span: Option<Range<usize>>,
    ) -> &mut Finding {
        let time = |i: usize| rounded(dt * i as f64, 1000.);
        let name = part.unwrap_or_default();
        let [start, end] = span
            .as_ref()
            .map_or([0.; 2], |r| [r.start as f64 * dt, (r.end - 1) as f64 * dt]);
        let cm = value * 100.;
        let text = match kind {
            Kind::Slide => format!(
                "{name} travels {cm:.1} cm along the floor while down from {start:.2} to {end:.2} s"
            ),
            Kind::Dip => format!("{name} sinks {cm:.1} cm below the level the feet stand on"),
            Kind::Pop => {
                format!("{name} sits {cm:.1} cm from the path its neighbouring frames trace")
            }
            Kind::Fingers => format!("{name} turns {value:.0} degrees from its rest pose"),
            Kind::Follow => String::new(),
            Kind::Fall => format!("the mass centre is pulled down at {value:.1} g"),
            Kind::Load => format!("the feet carry {value:.1} body weights"),
            Kind::Grip => {
                format!("the feet need a friction of {value:.1} to push this hard sideways")
            }
            Kind::Balance => format!(
                "the weight presses {cm:.0} cm outside the feet from {start:.2} to {end:.2} s"
            ),
        };
        self.found.push(Finding {
            text,
            kind,
            at: time(frame),
            value: rounded(value, 10000.),
            part,
            span: span.map(|r| [time(r.start), time(r.end - 1)]),
            palm: None,
            digits: None,
        });
        self.found.last_mut().unwrap()
    }
}

struct Sample {
    world: World51,
    sole: [DVec3; 6],
    down: [bool; 6],
    centre: DVec3,
}

impl Sample {
    fn new(world: World51) -> Self {
        let p = world.positions();
        let q = world.rotations();
        let sole = std::array::from_fn(|k| {
            let foot = if k < 3 { 45 } else { 49 };
            let toe = foot + 1;
            match k % 3 {
                0 => p[foot] + q[foot] * DVec3::new(0., -0.073, -0.028),
                1 => p[toe] + q[toe] * DVec3::new(0., -0.023, 0.012),
                _ => p[toe] + q[toe] * DVec3::new(0., -0.023, 0.06),
            }
        });
        // support.mass_estimate uses the rotated head and middle distal
        // joints, unlike the 22-bone balance helper's forearm proxy.
        let shoulder = (p[5] + p[24]) * 0.5;
        let head = p[4] + q[4] * DVec3::new(0., 0.051, 0.021);
        let mut centre = (0.55 * p[0] + 0.45 * shoulder) * 0.47 + 0.075 * head;
        for (w, k) in [(8, 43), (27, 47)] {
            centre += 0.026 * p[w - 2].lerp(p[w - 1], 0.43)
                + 0.016 * p[w - 1].lerp(p[w], 0.43)
                + 0.006 * p[w].lerp(p[w + 6], 0.62);
            let leg = 0.66 * p[k].lerp(p[k + 1], 0.42)
                + 0.27 * p[k + 1].lerp(p[k + 2], 0.43)
                + 0.035 * (p[k + 2] + p[k + 3]);
            centre += 0.1795 * leg;
        }
        Self {
            world,
            sole,
            down: [false; 6],
            centre,
        }
    }
    fn grounded(&self) -> bool {
        self.down.contains(&true)
    }
}

/// Check an existing 22-joint composed clip with straight local digit channels.
pub fn measure_clip(clip: &Clip) -> Result<Measurements, CheckError> {
    analyze(clip.poses.iter().map(Pose51::from), clip.duration_s as f64)
}

/// Check uniformly spaced frames including both endpoints of the duration.
pub fn measure(poses: &[Pose51], seconds: f64) -> Result<Measurements, CheckError> {
    analyze(poses.iter().copied(), seconds)
}

fn analyze(
    poses: impl ExactSizeIterator<Item = Pose51>,
    seconds: f64,
) -> Result<Measurements, CheckError> {
    let n = poses.len();
    if n < 9 {
        return Err(CheckError::TooShort);
    }
    let dt = seconds / (n - 1) as f64;
    if !seconds.is_finite() || dt <= 0. || !(dt * dt).recip().is_finite() || !(dt * dt).is_finite()
    {
        return Err(CheckError::InvalidDuration);
    }
    let mut out = Measurements {
        seconds,
        frames: n,
        fps: rounded(dt.recip(), 100.),
        ..Default::default()
    };
    let mut frames = Vec::with_capacity(n);
    let mut fold = (0., 0, 0);
    for (i, pose) in poses.enumerate() {
        let world = pose
            .forward_kinematics()
            .ok_or(CheckError::InvalidPose(i))?;
        for j in (9..24).chain(28..43) {
            let local = unit(pose.rotations[j]).ok_or(CheckError::InvalidPose(i))?;
            let angle = turn(local);
            if angle > fold.0 {
                fold = (angle, i, j);
            }
        }
        let sample = Sample::new(world);
        if !sample.centre.is_finite() {
            return Err(CheckError::NonFiniteMeasurement);
        }
        frames.push(sample);
    }
    floor(&mut frames, dt, &mut out);
    pops(&frames, dt, &mut out);
    out.fold = fold.0;
    if fold.0 >= FOLD_DEG {
        out.note(
            Kind::Fingers,
            dt,
            fold.1,
            fold.0,
            Some(LABELS[fold.2]),
            None,
        );
    }
    follow(&frames, dt, &mut out);
    gravity(&frames, dt, &mut out)?;
    for x in [
        &mut out.seconds,
        &mut out.level,
        &mut out.slide,
        &mut out.dip,
        &mut out.pop,
        &mut out.fold,
        &mut out.fall,
        &mut out.load,
        &mut out.grip,
        &mut out.lean,
    ] {
        *x = rounded(*x, 10000.);
        if !x.is_finite() {
            return Err(CheckError::NonFiniteMeasurement);
        }
    }
    out.found.sort_by(|a, b| a.at.total_cmp(&b.at));
    Ok(out)
}

fn runs(n: usize, mut active: impl FnMut(usize) -> bool) -> impl Iterator<Item = Range<usize>> {
    let mut i = 0;
    std::iter::from_fn(move || {
        while i < n && !active(i) {
            i += 1;
        }
        let start = i;
        while i < n && active(i) {
            i += 1;
        }
        (start < i).then_some(start..i)
    })
}

fn peak(range: Range<usize>, value: impl Fn(usize) -> f64) -> usize {
    range
        .reduce(|a, b| if value(b) > value(a) { b } else { a })
        .unwrap()
}

fn floor(frames: &mut [Sample], dt: f64, out: &mut Measurements) {
    let n = frames.len();
    let mut levels: Vec<_> = frames
        .iter()
        .map(|f| {
            FIRM.iter()
                .map(|&k| f.sole[k].y)
                .fold(f64::INFINITY, f64::min)
        })
        .collect();
    let low = peak(0..n, |i| -levels[i]);
    let point = FIRM[peak(0..4, |k| -frames[low].sole[FIRM[k]].y)];
    levels.sort_unstable_by(f64::total_cmp);
    let rank = 0.05 * (n - 1) as f64;
    let k = rank as usize;
    out.level = levels[k] + rank.fract() * (levels[k + 1] - levels[k]);
    for f in frames.iter_mut() {
        f.down = f.sole.map(|p| p.y < out.level + TOUCH_M);
    }
    let mut plants = Vec::new();
    for k in FIRM {
        let travel = |i: usize| frames[i].sole[k].xz().distance(frames[i + 1].sole[k].xz());
        for r in runs(n, |i| frames[i].down[k]) {
            out.plants += 1;
            let steps = r.start..r.end - 1;
            let distance = steps.clone().map(travel).sum::<f64>();
            out.slide = out.slide.max(distance);
            if distance >= SLIDE_M {
                plants.push((distance, k, r.start, r.end, peak(steps, travel)));
            }
        }
    }
    plants.sort_by(|a, b| b.partial_cmp(a).unwrap());
    for (distance, k, start, end, i) in plants {
        out.note(
            Kind::Slide,
            dt,
            i,
            distance,
            Some(SOLES[k]),
            Some(start..end),
        );
    }
    out.dip = out.level - levels[0];
    if out.dip >= DIP_M {
        out.note(Kind::Dip, dt, low, out.dip, Some(SOLES[point]), None);
    }
}

fn steps(seconds: f64, dt: f64) -> usize {
    (seconds / dt).round_ties_even() as usize
}

fn turn(q: DQuat) -> f64 {
    // Short arc, invariant under q -> -q, even close to the identity.
    (2. * q.xyz().length().atan2(q.w.abs())).to_degrees()
}

fn follow(frames: &[Sample], dt: f64, out: &mut Measurements) {
    let mut windows = [0.12, 0.24, 0.36, 0.60, 0.90].map(|s| steps(s, dt).max(1));
    windows.sort_unstable();
    for hand in [palm(Side::Left), palm(Side::Right)] {
        let mut worst = None;
        let mut gap = 0.;
        let mut last = 0;
        for k in windows {
            if k == last || k >= frames.len() {
                continue;
            }
            last = k;
            for (i, (a, b)) in frames.iter().zip(&frames[k..]).enumerate() {
                let delta =
                    |j: usize| turn(a.world.rotations()[j].inverse() * b.world.rotations()[j]);
                let wrist = delta(hand);
                if wrist < PALM_DEG {
                    continue;
                }
                let mut bases = [1, 4, 7, 10, 13].map(|d| delta(hand + d));
                bases.sort_unstable_by(f64::total_cmp);
                if bases[2] <= wrist * FOLLOW_RATIO && wrist - bases[2] > gap {
                    gap = wrist - bases[2];
                    worst = Some((i, i + k, wrist, bases[2]));
                }
            }
        }
        if let Some((a, b, wrist, digits)) = worst {
            let e = out.note(Kind::Follow, dt, b, gap, Some(LABELS[hand]), Some(a..b + 1));
            e.text = format!(
                "{} turns {wrist:.1} degrees but its finger bases turn only {digits:.1} (median) from {:.2} to {:.2} s",
                LABELS[hand],
                a as f64 * dt,
                b as f64 * dt
            );
            e.palm = Some(rounded(wrist, 1000.));
            e.digits = Some(rounded(digits, 1000.));
        }
    }
}

// A five-frame majority with nearest-edge padding distinguishes a real
// landing from a one-frame foot glitch. Suppression is per leg.
fn landings(frames: &[Sample], dt: f64) -> Vec<[bool; 2]> {
    let n = frames.len();
    let radius = steps(0.05, dt).max(2).min((n - 1) / 2);
    let mut near = vec![[false; 2]; n];
    let mut previous = [false; 6];
    for i in 0..n {
        for (k, prev) in previous.iter_mut().enumerate() {
            let lasting = (-2..=2)
                .filter(|&d| frames[i.saturating_add_signed(d).min(n - 1)].down[k])
                .count()
                >= 3;
            if i > 0 && lasting != *prev {
                for row in &mut near[i.saturating_sub(radius)..=(i + radius).min(n - 1)] {
                    row[k / 3] = true;
                }
            }
            *prev = lasting;
        }
    }
    near
}

fn pops(frames: &[Sample], dt: f64, out: &mut Measurements) {
    let n = frames.len();
    let radius = steps(0.125, dt).min((n - 1) / 2);
    let near = landings(frames, dt);
    let mut best = vec![(0., 0); n];
    let mut off = vec![0.; n];
    let mut window = vec![0.; 2 * radius + 1];
    for j in 0..LABELS.len() {
        // Interleave each end site immediately after its parent, for ties.
        for offset in [Some(DVec3::ZERO), tip(j)].into_iter().flatten() {
            let point = |f: &Sample| f.world.positions()[j] + f.world.rotations()[j] * offset;
            for (i, w) in frames.windows(5).enumerate() {
                let mid = point(&w[2]);
                // Keep the reference expression order to resolve equal-size joint peaks.
                let residual =
                    -point(&w[0]) + 4. * point(&w[1]) - 6. * mid + 4. * point(&w[3]) - point(&w[4]);
                let residual = if residual.is_finite() {
                    residual
                } else {
                    4. * ((point(&w[1]) - mid) + (point(&w[3]) - mid))
                        - (point(&w[0]) - mid)
                        - (point(&w[4]) - mid)
                };
                off[i + 2] = residual.length() / 6.;
            }
            for i in 2..n - 2 {
                if off[i] <= best[i].0 || (j >= 43 && near[i][(j - 43) / 4]) {
                    continue;
                }
                // Offsets are zero at both edges, so zero padding equals nearest.
                let start = i.saturating_sub(radius);
                let end = (i + radius + 1).min(n);
                window[..end - start].copy_from_slice(&off[start..end]);
                window[end - start..].fill(0.);
                let median = *window.select_nth_unstable_by(radius, f64::total_cmp).1;
                if off[i] >= ALONE_RATIO * median {
                    best[i] = (off[i], j);
                }
            }
        }
    }
    out.pop = best.iter().map(|b| b.0).fold(0., f64::max);
    for r in runs(n, |i| best[i].0 >= POP_M) {
        let i = peak(r, |i| best[i].0);
        out.note(Kind::Pop, dt, i, best[i].0, Some(LABELS[best[i].1]), None);
    }
}

// A centred cubic least-squares fit has orthogonal even and odd parts.
// Project onto 1 and x²-mean(x²) to obtain both Savitzky-Golay outputs
// at the centre. The same quadratic coefficient fits even-length flights.
fn fit(samples: &[Sample], dt: f64) -> (DVec3, DVec3) {
    let n = samples.len() as f64;
    let mean_sq = (n * n - 1.) / 12.;
    let origin = samples[samples.len() / 2].centre;
    let mut sum = DVec3::ZERO;
    let mut weighted = DVec3::ZERO;
    let mut norm = 0.;
    for (i, f) in samples.iter().enumerate() {
        let x = i as f64 - (n - 1.) * 0.5;
        let weight = x * x - mean_sq;
        let delta = f.centre - origin;
        sum += delta;
        weighted += weight * delta;
        norm += weight * weight;
    }
    let quadratic = weighted / norm;
    (
        origin + sum / n - quadratic * mean_sq,
        2. * quadratic / (dt * dt),
    )
}

// Monotone chain over the (at most six) rounded support points. Collinear
// contacts collapse to their endpoints, including a single-point stance.
fn outside(point: DVec2, f: &Sample) -> f64 {
    let mut contacts: Vec<_> = f
        .sole
        .iter()
        .zip(f.down)
        .filter(|(_, down)| *down)
        // total_cmp distinguishes signed zeros, which can split a column.
        .map(|(p, _)| DVec2::new(rounded(p.x, 1e6) + 0.0, rounded(p.z, 1e6) + 0.0))
        .collect();
    contacts.sort_unstable_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
    contacts.dedup();
    if contacts.len() == 1 {
        return point.distance(contacts[0]);
    }
    let mut hull: Vec<DVec2> = Vec::with_capacity(contacts.len() + 2);
    for _ in 0..2 {
        let base = hull.len();
        for &p in &contacts {
            while hull.len() >= base + 2 {
                let b = hull[hull.len() - 1];
                let a = hull[hull.len() - 2];
                if (b - a).perp_dot(p - a) > 0. {
                    break;
                }
                hull.pop();
            }
            hull.push(p);
        }
        hull.pop();
        contacts.reverse();
    }
    let mut distance = f64::INFINITY;
    let mut inside = hull.len() > 2;
    for (&a, &b) in hull.iter().zip(hull.iter().cycle().skip(1)) {
        let edge = b - a;
        inside &= edge.perp_dot(point - a) >= 0.;
        let t = ((point - a).dot(edge) / edge.length_squared().max(1e-12)).clamp(0., 1.);
        distance = distance.min(point.distance(a + edge * t));
    }
    if inside { 0. } else { distance }
}

fn gravity(frames: &[Sample], dt: f64, out: &mut Measurements) -> Result<(), CheckError> {
    let n = frames.len();
    let half = steps(SPAN_S / 2., dt).max(2).min((n - 1) / 2);
    let still = steps(STILL_S, dt);
    let mut changes = vec![0usize; n + 1];
    for i in 1..n {
        changes[i + 1] = changes[i] + usize::from(frames[i].down != frames[i - 1].down);
    }
    let mut flight_sum = 0.;
    for r in runs(n, |i| !frames[i].grounded()) {
        if r.len() >= 5 && r.start > 0 && r.end < n {
            out.flights += 1;
            flight_sum -= fit(&frames[r], dt).1.y / G;
        }
    }
    if out.flights > 0 {
        let flight = rounded(flight_sum / out.flights as f64, 10000.);
        if !flight.is_finite() {
            return Err(CheckError::NonFiniteMeasurement);
        }
        out.flight = Some(flight);
    }

    let mut drop = vec![0.; n];
    let mut load = vec![0.; n];
    let mut grip = vec![0.; n];
    let mut lean = vec![0.; n];
    let mut stood = 0;
    let mut max_load: Option<f64> = None;
    for i in half..n - half {
        let (smooth, acc) = fit(&frames[i - half..=i + half], dt);
        if !smooth.is_finite() || !acc.is_finite() {
            return Err(CheckError::NonFiniteMeasurement);
        }
        drop[i] = -acc.y / G;
        if !frames[i].grounded() {
            continue;
        }
        load[i] = 1. - drop[i];
        max_load = Some(max_load.map_or(load[i], |m| m.max(load[i])));
        if load[i] < 0.8 {
            continue;
        }
        grip[i] = acc.xz().length() / G / load[i];
        if still <= (n - 1) / 2
            && changes[(i + still + 1).min(n)] == changes[i.saturating_sub(still)]
        {
            stood += 1;
            let pressure = smooth.xz() - smooth.y * acc.xz() / (G * load[i]);
            if !pressure.is_finite() {
                return Err(CheckError::NonFiniteMeasurement);
            }
            lean[i] = outside(pressure, &frames[i]);
        }
    }
    out.stood = rounded(stood as f64 * dt, 1000.);
    out.fall = drop.iter().copied().fold(0., f64::max);
    out.load = max_load.unwrap_or(0.);
    out.grip = grip.iter().copied().fold(0., f64::max);
    out.lean = lean.iter().copied().fold(0., f64::max);
    for (kind, values, limit) in [
        (Kind::Fall, drop, FALL_G),
        (Kind::Load, load, LOAD_WEIGHTS),
        (Kind::Grip, grip, GRIP_LIMIT),
        (Kind::Balance, lean, LEAN_M),
    ] {
        for r in runs(n, |i| values[i] >= limit) {
            if kind == Kind::Balance && (r.len() as f64) * dt < SPAN_S {
                continue;
            }
            let i = peak(r.clone(), |i| values[i]);
            out.note(
                kind,
                dt,
                i,
                values[i],
                None,
                (kind == Kind::Balance).then_some(r),
            );
        }
    }
    Ok(())
}

pub(crate) fn support(world: World51) -> (f64, f64) {
    let sample = Sample::new(world);
    (
        sample.centre.y,
        sample
            .sole
            .iter()
            .map(|v| v.y)
            .fold(f64::INFINITY, f64::min),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collinear_contacts_keep_both_endpoints_across_signed_zero() {
        let mut sample = Sample::new(Pose51::default().forward_kinematics().unwrap());
        sample.down[..3].fill(true);
        sample.sole[0] = DVec3::new(-1e-7, 0., 1.);
        sample.sole[1] = DVec3::new(1e-7, 0., 0.);
        sample.sole[2] = DVec3::new(1e-7, 0., 2.);
        assert_eq!(outside(DVec2::ZERO, &sample), 0.);
        assert_eq!(outside(DVec2::new(0., 2.), &sample), 0.);
    }
}
