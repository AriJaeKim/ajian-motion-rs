//! Route clock, launch and braking events, and stance reconstruction.
use super::{
    course::{HZ, Ramp, Schedule, Stop, smooth},
    feet::{Foot, rocker, soft},
    noise::Noise,
    phase::*,
    pose::{ry, xyz},
    timeline::{Step, grad, leg, linear},
    weights::table,
};
use glam::{DQuat as Q, DVec3 as V};
use std::f64::consts::{PI, TAU};
#[derive(Clone, Default)]
pub(super) struct Change {
    pub route: bool,
    pub tau: f64,
    pub support: f64,
    pub low: f64,
    pub weight: f64,
    pub forward: f64,
    pub rib: f64,
    pub swing: f64,
    pub arm_idle: f64,
    pub arm_rest: f64,
    pub head_idle: f64,
    pub rest: [f64; 25],
    pub engagement: f64,
}
pub(super) fn clock(
    a: &mut [Step],
    c: &mut Schedule,
    t: &[f64],
    left: bool,
) -> Result<(), &'static str> {
    let n = t.len();
    let distance: Vec<_> = a.iter().map(|s| s.frame.distance).collect();
    let interp = |time, f: fn(&Step) -> f64| {
        let (j, u) = linear(t, time);
        mix(f(&a[j]), f(&a[j + 1]), u)
    };
    let mut rate: Vec<_> = a.iter().map(|s| s.cad / 60.).collect();
    let mut nodes = Vec::new();
    for stop in &mut c.stops {
        let (j, u) = linear(t, stop.at);
        stop.pos = a[j].frame.path.lerp(a[j + 1].frame.path, u);
        stop.h = interp(stop.at, |s| s.h);
        let dist = interp(stop.at, |s| s.frame.distance);
        for k in [stop.before, stop.after].into_iter().flatten() {
            let r = &mut c.ramps[k];
            let way = r.delta.signum();
            let mid = r.start + r.duration;
            let area = if way > 0. {
                0.27 + 0.11 * r.drive + 0.048 * ease(r.hi, 3.1, 5.11)
            } else {
                0.242 + 0.071 * r.drive + 0.064 * ease(r.hi, 3.16, 5.17)
            };
            let area = area.min((interp(mid, |s| s.frame.distance) - dist).abs() + 0.128);
            let (j, u) = linear(&distance, dist + area * way);
            let time = mix(t[j], t[j + 1], u);
            r.time = mix(
                time,
                (mid + r.lag).clamp(time - 0.043, time + 0.043),
                r.drive * 0.63,
            );
            nodes.push(k);
            for (v, &time) in rate.iter_mut().zip(t) {
                let x = way * (time - r.time);
                *v = mix(
                    *v,
                    mix(1.68, 3.05, r.drive),
                    0.87 * ease(x, -0.64, -0.285) * (1. - ease(x, 0.054, 0.41)),
                );
            }
        }
    }
    let speed: Vec<_> = (0..n)
        .map(|i| smooth(i, n, 0.067 * HZ, |j| rate[j]))
        .collect();
    let mut raw = vec![0.; n];
    for i in 1..n {
        raw[i] = raw[i - 1] + (speed[i - 1] + speed[i]) / (2. * HZ);
    }
    let value = |i: usize| {
        let (j, u) = linear(t, c.ramps[i].time);
        mix(raw[j], raw[j + 1], u)
    };
    let zero = nodes.first().map_or(raw[120] - 0.24, |&i| value(i));
    let mut tau: Vec<_> = raw.iter().map(|x| x - zero).collect();
    for pair in nodes.windows(2) {
        let l = &c.ramps[pair[0]];
        let r = &c.ramps[pair[1]];
        let delta = value(pair[1]) - value(pair[0]);
        let mut count = delta.round_ties_even().max(2.);
        if l.delta < 0. {
            count = count.max(3.);
            if count % 2. == 0. {
                count += if delta > count { 1. } else { -1. };
            }
        }
        if r.time <= l.time {
            return Err("infeasible sequence of full stops");
        }
        for (x, &time) in tau.iter_mut().zip(t) {
            let u = ((time - l.time) / (r.time - l.time)).clamp(0., 1.);
            *x += (count - delta) * mix(u, ease(u, 0., 1.), 0.812);
        }
    }
    for k in nodes {
        let r = &mut c.ramps[k];
        let (j, u) = linear(t, r.time);
        r.index = mix(tau[j], tau[j + 1], u).round_ties_even();
        r.sign = if left ^ (r.index % 2. != 0.) { -1. } else { 1. };
    }
    for stop in &mut c.stops {
        let before = stop.before.map(|i| &c.ramps[i]);
        let after = stop.after.map(|i| &c.ramps[i]);
        stop.sign = before
            .map(|r| r.sign)
            .or_else(|| after.map(|r| -r.sign))
            .ok_or("stop without a ramp")?;
        stop.width = 0.182 * (1. + 0.106 * before.map_or(0., |r| r.drive));
        stop.bias = before.map_or(0.068, |r| 0.063 + 0.092 * r.drive);
        if let (Some(l), Some(r)) = (before, after) {
            stop.warm = (1. - smoother(r.time - l.time, 1., 1.926)) * l.drive.min(r.drive);
            stop.width += 0.098 * stop.warm;
            stop.bias += 0.096 * stop.warm;
            let at = |x| {
                let (j, u) = linear(t, x);
                mix(a[j].frame.heading, a[j + 1].frame.heading, u)
            };
            stop.redirect = (at(r.time + 0.077) - at(l.time - 0.089)).clamp(-1.98, 1.98);
            let angle = at(l.time - 0.073);
            for (s, &time) in a.iter_mut().zip(t) {
                let z = ease(time, l.time - 0.132, stop.at)
                    * (1. - ease(time, stop.at, r.time + 0.153));
                s.h = mix(
                    s.h,
                    angle + stop.redirect * smoother(time, l.time - 0.283, r.time + 0.143),
                    0.795 * stop.warm * z,
                );
            }
        }
    }
    for (i, s) in a.iter_mut().enumerate() {
        s.change.route = true;
        s.change.tau = tau[i];
        s.phi = tau[i] * 0.5 + if left { 0.5 } else { 0. };
        s.cad = grad(n, i, |j| tau[j]) * 60.;
        if s.cad < 0.05 {
            return Err("infeasible sequence of full stops");
        }
        s.power *= s.run;
    }
    Ok(())
}
struct Stance {
    freq: [f64; 70],
    angle: [f64; 70],
    scale: [f64; 25],
}
impl Stance {
    fn new(seed: u64) -> Self {
        let mut rng = Noise::new(seed + 1883);
        let modes = table("quiet/modes");
        let freq =
            std::array::from_fn(|i| table("quiet/hz").at(i / 7) + 0.138 * rng.uniform() - 0.069);
        let angle = std::array::from_fn(|_| TAU * rng.uniform() - PI);
        let scale = std::array::from_fn(|i| {
            2.3 * (0..70)
                .map(|j| {
                    let k = 2 * ((j / 7 * 25 + i) * 7 + j % 7);
                    modes.at(k).powi(2) + modes.at(k + 1).powi(2)
                })
                .sum::<f64>()
                .sqrt()
        });
        Self { freq, angle, scale }
    }
    fn sample(&self, t: f64, stagger: f64, weight: f64) -> [f64; 25] {
        let data = table("quiet/response");
        let modes = table("quiet/modes");
        let mut d = [0.; 25];
        for j in 0..70 {
            let (s, c) = (TAU * t * self.freq[j] + self.angle[j]).sin_cos();
            for (i, v) in d.iter_mut().enumerate() {
                let k = 2 * ((j / 7 * 25 + i) * 7 + j % 7);
                *v += c * modes.at(k) - s * modes.at(k + 1);
            }
        }
        std::array::from_fn(|i| {
            let y = (0.182 - 0.19) / 0.052 * data.at(i)
                + stagger / 0.083 * data.at(25 + i)
                + weight / 0.037 * data.at(50 + i)
                + data.at(75 + i);
            y + 0.85
                * 0.87
                * self.scale[i]
                * (d[i] * 2f64.sqrt() / self.scale[i].max(0.00001)).tanh()
        })
    }
}
fn moments(stop: &Stop, c: &Schedule, tau: f64) -> (f64, f64) {
    (
        stop.before.map_or(50., |j| tau - c.ramps[j].index),
        stop.after.map_or(-50., |j| tau - c.ramps[j].index),
    )
}
fn body(r: &Ramp, dt: f64, k: usize) -> f64 {
    let (i, u) = table("transition/speed").bracket(r.hi);
    let (j, v) = table("transition/offset").bracket(dt);
    let m = table("transition/phase");
    let offset = usize::from(r.delta < 0.) * 5;
    let row = |l| {
        let p = ((offset + l) * 47 + j) * 21 + k;
        mix(m.at(p), m.at(p + 21), v)
    };
    mix(row(i), row(i + 1), u)
}
struct Event {
    curve: Vec<[f64; 20]>,
}
impl Event {
    fn new(r: &Ramp) -> Self {
        let w = not_a_knot::<7>(table("events/speeds"), r.hi.min(1.68));
        let m = table(if r.delta < 0. {
            "events/halt"
        } else {
            "events/init"
        });
        Self {
            curve: (0..133)
                .map(|j| {
                    std::array::from_fn(|k| {
                        w.iter()
                            .enumerate()
                            .map(|(i, v)| v * m.at((i * 133 + j) * 20 + k))
                            .sum()
                    })
                })
                .collect(),
        }
    }
    fn at(&self, d: f64, k: usize) -> f64 {
        let g = table("events/grid");
        pchip(133, |i| (g.at(i), self.curve[i][k]), d)
    }
}
fn window(x: f64, a: f64, b: f64, c: f64, d: f64) -> f64 {
    ease(x, a, b) * (1. - ease(x, c, d))
}
pub(super) fn coordinate(
    a: &mut [Step],
    c: &Schedule,
    t: &[f64],
    seed: u64,
) -> Result<(), &'static str> {
    let n = t.len();
    let model = Stance::new(seed);
    let events: Vec<_> = c
        .ramps
        .iter()
        .map(|r| r.event.then(|| Event::new(r)))
        .collect();
    let mut offsets = vec![[0.; 2]; n];
    let mut brake = vec![0.; n];
    for (i, s) in a.iter_mut().enumerate() {
        let time = t[i];
        let mut amplitude = 1.;
        let mut arms = 1.;
        let mut rest = 0.;
        let mut weight = 0.;
        let mut stagger = 0.;
        let p = &mut s.change;
        for st in &c.stops {
            let (d, g) = moments(st, c, p.tau);
            let landing = st.before.map_or(0., |k| c.ramps[k].drive);
            let leaving = st.after.map_or(0., |k| c.ramps[k].drive);
            amplitude *= 1. - ease(d, -0.19, 1.41) * (1. - ease(g, -1.41, 0.38));
            arms *= 1.
                - ease(d, -0.29 + 0.43 * landing, 1.71 + 0.53 * landing)
                    * (1. - ease(g, -1.23 - 0.388 * leaving, 0.49 - 0.563 * leaving));
            rest += smoother(d, 0.57, 1.84) * (1. - smoother(g, -1.72, -0.51));
            p.head_idle += smoother(d, 0.57, 1.82) * (1. - smoother(g, -2.11, -1.15));
            p.arm_rest += smoother(d, 0.64 + 0.377 * landing, 1.87 + 0.38 * landing)
                * (1. - smoother(g, -1.32 - 0.26 * leaving, -0.47 - 0.28 * leaving));
            weight -= st.sign * 0.022 * ease(d, -1., 0.11) * (1. - ease(g, 0.21, 1.06));
            stagger += st.sign * st.bias * ease(d, -0.95, 0.16) * (1. - ease(g, 0.34, 1.08));
            if let Some(k) = st.before {
                brake[i] = f64::max(
                    brake[i],
                    window(time - c.ramps[k].time, -0.682, -0.211, 0.119, 0.531) * landing,
                );
            }
        }
        p.arm_idle = 1. - arms;
        let idle = 1. - amplitude;
        let y = &mut s.y;
        let [mut sway, mut depth] = [y[0] * leg(), y[1] * leg()];
        for (j, v) in [
            (3, 0.36 * stagger),
            (5, 0.13 * stagger),
            (4, 1.1 * weight),
            (6, -0.74 * weight),
            (7, -0.84 * weight),
            (9, 0.),
            (8, -0.018 + 0.01 * (1.545 * time).sin()),
        ] {
            y[j] = mix(y[j], v, idle);
        }
        if !c.stops.is_empty() {
            let z = model.sample(time, stagger, weight);
            p.rest = z;
            sway = mix(sway, z[0], idle);
            depth = mix(depth, z[1] - 0.04, idle);
            for (j, v) in [
                (3, z[3]),
                (4, z[4]),
                (5, z[6]),
                (6, z[7]),
                (7, -z[8]),
                (8, z[9]),
            ] {
                y[j] = mix(y[j], v, rest);
            }
            s.hip_pitch += (z[5] + 0.042) * rest;
            s.bias += rest * (z[2] - 0.903);
        }
        s.vertical *= amplitude;
        s.bias *= amplitude;
        for (r, event) in c.ramps.iter().zip(&events) {
            let f = r.drive;
            let gain = ease(r.hi - r.lo, 0.32, 1.89) * (0.79 + 0.29 * c.sharp);
            let (active, target, rib, hp) = if let Some(e) = event {
                let d = p.tau - r.index;
                let gate = window(d, -1.96, -0.58, 0.6, 2.22);
                let active = gate * f * gain;
                let w = |k| body(r, time - r.time, k);
                let init = r.delta > 0.;
                let (shift, reaction, base, target, rib, hp) = if init {
                    let react = window(d, -1.48, -0.46, 0.36, 1.45);
                    s.bias -= 0.008 * window(d, -1.20, -0.45, -0.09, 0.49) * f;
                    s.steer.eyes += 0.021 * react;
                    (
                        -r.sign * 0.044 * (-((d + 0.995) / 0.44).powi(2)).exp()
                            + r.sign * 0.018 * (-((d - 0.22) / 0.54).powi(2)).exp(),
                        react,
                        2.42f64.to_radians() + 0.56 * e.at(d, 4),
                        limit(0.89 * w(1) + 0.067, 0.028, 0.696, 0.013),
                        limit(0.71 * w(3) + 0.047, 0.118, 0.889, 0.015),
                        0.83 * w(2) + 0.021,
                    )
                } else {
                    let pressure = window(d, -1.52, -0.34, 0.28, 1.49);
                    s.bias -= 0.014 * pressure * f;
                    s.steer.eyes += 0.048 * pressure;
                    (
                        r.sign * 0.031 * (-((d - 0.39) / 0.54).powi(2)).exp()
                            - r.sign * 0.018 * (-((d - 1.32) / 0.53).powi(2)).exp(),
                        window(d, -0.92, -0.23, 0.35, 1.52),
                        -1.43f64.to_radians() + 0.45 * e.at(d, 4),
                        limit(0.92 * w(1) + 0.011, -0.226, 0.33, 0.015),
                        limit(0.64 * w(3) + 0.024, -0.141, 0.495, 0.015),
                        0.84 * w(2),
                    )
                };
                sway += shift * mix(0.91, 0.76, f);
                s.steer.lean += base * reaction * (1. - f);
                s.steer.pose += 0.31 * r.sign * e.at(d, 3) * reaction * (1. - f);
                p.support += f * gate * limit(w(5) + 0.105 * f, -0.139, 0.23, 0.022);
                p.low += active * limit(0.878 - w(4), 0.004, 0.168, 0.009);
                p.swing -= 0.073 * reaction * f * r.delta.signum();
                let onset = if init {
                    window(d, -1.54, -0.83, 0.115, 1.038) * 0.604
                } else {
                    window(d, -0.64, 0.04, 0.838, 1.82) * 0.573
                };
                for (j, sign) in [(25, -1.), (43, 1.)] {
                    let right = usize::from(sign == r.sign);
                    for (l, v) in [w(12 + right), w(16 + right), w(15 - right), y[j + 3] * 0.86]
                        .into_iter()
                        .enumerate()
                    {
                        y[j + l] = mix(y[j + l], v, onset * f * gain);
                    }
                }
                (active, target, rib, hp)
            } else {
                let x = (time - r.start) / r.duration - 1.;
                let (j, u) = table("transition/time").bracket(x);
                let w = |k: usize| mix(r.pulse[j][k], r.pulse[j + 1][k], u);
                let active = window(x, -1.05, -0.38, 0.36, 1.12)
                    * (1. - 0.36 * ease(r.lo, 1.93, 3.62))
                    * gain
                    * f;
                p.support += active * limit(w(5) + 0.091, -0.115, 0.16, 0.018) * 0.64;
                p.low += active * 0.61 * limit(0.864 - w(4), 0., 0.137, 0.015);
                (
                    active,
                    limit(0.854 * w(1) + 0.038, -0.168, 0.605, 0.015),
                    limit(0.70 * w(3) + 0.037, -0.17, 0.82, 0.015),
                    0.82 * w(2),
                )
            };
            let active = limit(active, 0., 1., 0.011) * ease(active, 0., 0.072);
            s.hip_pitch = mix(s.hip_pitch, hp, active);
            p.forward += active * target;
            p.rib += active * rib;
            p.weight += active;
        }
        p.forward /= p.weight.max(0.0001);
        p.rib /= p.weight.max(0.0001);
        p.weight = p.weight.min(1.);
        offsets[i] = [sway, depth];
        for st in &c.stops {
            if st.warm > 0.0001 {
                let (Some(before), Some(after)) = (st.before, st.after) else {
                    return Err("missing stop transition");
                };
                carry(
                    s,
                    &c.ramps[before],
                    &c.ramps[after],
                    st,
                    time,
                    &mut offsets[i],
                );
            }
        }
    }
    let support: Vec<_> = a.iter().map(|s| s.change.support).collect();
    for (i, s) in a.iter_mut().enumerate() {
        s.change.support = smooth(i, n, 0.069 * HZ, |j| support[j]);
        let offset = |k: usize| {
            mix(
                offsets[i][k],
                smooth(i, n, 0.18 * HZ, |j| offsets[j][k]),
                brake[i],
            )
        };
        s.root = s.frame.path + ry(s.h) * V::new(offset(0), 0., offset(1));
    }
    Ok(())
}

fn carry(s: &mut Step, i: &Ramp, j: &Ramp, st: &Stop, time: f64, offset: &mut [f64; 2]) {
    let z = smoother(time, i.time - 0.025, j.time + 0.012);
    let gate = window(
        time,
        i.time - 0.013,
        i.time + 0.273,
        j.time - 0.25,
        j.time + 0.032,
    ) * st.warm;
    let p = &mut s.change;
    p.engagement += gate;
    let at = |r: &Ramp, dt: f64, k| {
        let x = (r.time + dt) * HZ;
        let lo = x.floor() / HZ - r.time;
        mix(body(r, lo, k), body(r, lo + 1. / HZ, k), x - x.floor())
    };
    let gap = |k| mix(at(i, 0.216, k), at(j, -0.227, k), 0.26 + 0.58 * z);
    p.forward = mix(p.forward, limit(gap(1) + 0.033, 0.092, 0.404, 0.015), gate);
    p.rib = mix(
        p.rib,
        limit(gap(3) * 0.625 + 0.022, 0.158, 0.588, 0.015),
        gate,
    );
    p.weight = mix(p.weight, 1., gate);
    s.hip_pitch = mix(s.hip_pitch, 0.146 * s.run + gap(2) * 0.84, gate);
    p.low = mix(p.low, limit(0.920 - gap(4), 0.067, 0.144, 0.015), gate);
    s.bias -= 0.025 * gate;
    let look = window(time, i.time - 0.133, st.at + 0.03, st.at, j.time + 0.155) * st.redirect;
    s.steer.gaze += 0.335 * st.warm * look;
    s.steer.pose += 0.164 * st.warm * look + i.sign * gate * 0.111 * (1. - 1.74 * z);
    s.steer.yaw += 0.063 * st.warm * look;
    s.steer.roll += i.sign * gate * 0.048 * (z - 0.52);
    p.arm_rest *= 1. - gate * 0.943;
    p.head_idle *= 1. - gate * 0.872;
    p.arm_idle = mix(p.arm_idle, 0.057, gate);
    s.steer.eyes += gate * 0.046;
    offset[0] += gate * i.sign * 0.032 * (1. - z * 1.82);
    offset[1] += gate * 0.033 * (z - 0.63);
    for (k, side) in [(25, -1.), (43, 1.)] {
        let index = |r: &Ramp| {
            let right = usize::from(side == r.sign);
            [12 + right, 16 + right, 15 - right]
        };
        for (l, (u, v)) in index(i).into_iter().zip(index(j)).enumerate() {
            let mut x = mix(
                at(i, 0.243, u),
                at(j, -0.34, v),
                smoother(time, i.time + 0.073, j.time - 0.208),
            );
            match l {
                0 => {
                    x += -0.067
                        - 0.103 * ease(time, i.time + 0.03, st.at + 0.13)
                        - i.sign * side * 0.255 * (1. - 1.81 * z)
                        + side * 0.123 * look
                }
                2 => {
                    x = x * 0.872 + 0.115 + side * 0.105 * look + 0.076 * (PI * z).sin()
                        - i.sign * side * (0.291 - 0.619 * z)
                }
                _ => x = limit(x + 0.114 * look.abs() + 0.094, 0.236, 0.521, 0.015),
            }
            s.y[k + l] = mix(s.y[k + l], x, gate * 0.965);
        }
    }
}
pub(super) fn response(s: &Step, q: &mut [Q; 51]) {
    let p = &s.change;
    let y = s.y;
    let z = s.steer;
    let h = s.h;
    let rest = p.rest;
    q[3] = q[3].slerp(
        ry(h + 0.55 * rest[12] + 0.51 * z.gaze) * xyz(rest[11] * 0.7, 0., rest[10] * 0.83),
        p.head_idle,
    );
    q[4] = q[4].slerp(
        ry(h + 0.82 * rest[12] + z.gaze) * xyz(rest[14] * 0.77 + 0.019, 0., rest[13] * 0.8),
        p.head_idle,
    );
    let w = p.weight;
    if w == 0. {
        return;
    }
    let offset = limit(
        (p.forward - 0.055 - 0.55 * s.hip_pitch) / 0.45,
        -0.43,
        1.,
        0.023,
    );
    let twist = y[5] + z.pose;
    let lean = 0.84 * y[7] + z.side;
    let roll = y[6] + z.tilt;
    q[1] = q[1].slerp(
        ry(h + mix(y[3] + z.yaw, twist, 0.61))
            * xyz(
                offset,
                0.,
                limit((-lean - 0.49 * (y[4] + z.roll)) / 0.51, -0.48, 0.48, 0.015),
            ),
        w * 0.92,
    );
    q[2] = q[2].slerp(
        ry(h + 0.94 * twist) * xyz(p.rib, 0., 0.74 * roll - 0.18 * lean),
        w * 0.83,
    );
    for (j, side) in [(5, -1.), (24, 1.)] {
        q[j] = q[j].slerp(
            ry(h + twist - 0.015 * side) * xyz(p.rib, 0., roll),
            w * 0.83,
        );
    }
    q[3] = q[3].slerp(
        ry(h + 0.89 * z.gaze + twist * 0.25) * xyz(0.45 * p.rib + 0.018, 0., 0.34 * roll),
        w * 0.75,
    );
}
pub(super) fn shoe(a: &[Step], c: &Schedule, feet: &mut [Foot], side: usize) {
    let n = a.len();
    let sign = if side == 0 { -1. } else { 1. };
    let phi: Vec<_> = a.iter().map(|s| s.phi).collect();
    let tau: Vec<_> = a.iter().map(|s| s.change.tau).collect();
    let shift = |i: usize| ry(a[i].h) * V::Z * a[i].change.support;
    for (i, f) in feet.iter_mut().enumerate() {
        let (j, u) = linear(&phi, phi[i] - f.phase + 0.18);
        let fixed = shift(j).lerp(shift(j + 1), u);
        f.ank += shift(i).lerp(fixed, f.lock);
        f.anchor += fixed;
        f.anchor.y = 0.;
    }
    for st in &c.stops {
        let spot = st.pos
            + ry(st.h)
                * V::new(
                    sign * 0.5 * st.width,
                    0.,
                    -0.038 + sign * st.sign * 0.5 * st.bias,
                );
        let yaw = st.h + 0.111 * sign - 0.038 * st.sign;
        for (i, f) in feet.iter_mut().enumerate() {
            let (d, g) = moments(st, c, tau[i]);
            let inside = ease(d, -0.96, 1.22) * (1. - ease(g, -1.18, 0.63));
            let p = &a[i].change;
            let knee = mix(
                p.rest[19 + side * 5],
                0.924 + 0.196 * sign * st.sign * (1. - 2. * ease(d, 0.51, 2.52)),
                p.engagement,
            );
            f.bend = mix(f.bend, knee, inside);
        }
        for k in [st.before, st.after].into_iter().flatten() {
            let r = &c.ramps[k];
            let init = r.delta > 0.;
            let high = r.drive;
            let event = Event::new(r);
            let (j, u) = linear(&tau, r.index + if init { 0.39 } else { -0.615 });
            let anchor = feet[j].anchor.lerp(feet[j + 1].anchor, u);
            let angle = mix(feet[j].yaw, feet[j + 1].yaw, u);
            for (i, f) in feet.iter_mut().enumerate() {
                let (brake, launch) = moments(st, c, tau[i]);
                let mask = if init {
                    ease(brake, 1.04, 1.407)
                } else {
                    1. - ease(launch, -1.49, -1.15)
                };
                let d = tau[i] - r.index;
                let w = |k| event.at(d, k);
                let m = |k| body(r, (i as f64 - 120.) / HZ - r.time, k);
                let first = sign == r.sign;
                let mut goal = spot;
                let mut heading = yaw;
                let mut grounded = 1.;
                let (weight, roll, toe, lift) = if init == first {
                    let (x, weight, roll, toe, loft, transit) = if init {
                        let mut v = mix(
                            w(6),
                            smoother(d, -1.035 + 0.081 * high, -0.044 + 0.134 * high),
                            high,
                        );
                        v = limit(v, 0., 1., 0.005) * ease(v, 0., 0.052);
                        v = mix(v, 1., ease(d, -0.113, 0.1));
                        let swing = window(d, -1.28, -0.66, -0.08, 0.177);
                        let roll = mix(w(13), m(8), high) * swing;
                        (
                            v,
                            mask * (1. - ease(d, 0.167, 0.452)),
                            roll,
                            roll * (0.49 + 0.13 * high),
                            mix(w(7), m(10), high) * swing,
                            0.082,
                        )
                    } else {
                        let mut v = mix(
                            w(6),
                            smoother(d, -0.188 + 0.018 * high, 0.968 - 0.016 * high),
                            high,
                        );
                        v *= ease(v, 0., 0.052);
                        v = mix(v, 1., ease(v, 0.82, 0.992));
                        v = mix(v, 1., ease(d, 0.64, 1.04));
                        let swing = window(d, -0.47, -0.027, 0.64, 1.14);
                        let roll = mix(w(12), m(9) * 0.843, high) * swing;
                        (
                            1. - v,
                            mask * ease(d, -0.69, -0.39),
                            roll,
                            roll * (0.62 + 0.12 * high),
                            mix(w(7), m(11), high) * swing,
                            0.059,
                        )
                    };
                    let flex = 4. * x * (1. - x);
                    let loft = limit(loft, 0., 0.13, 0.003) * ease(flex, 0., 0.124);
                    let mut lift = mix(loft, transit * flex, 0.43 * high).max(0.022 * flex);
                    let clear = (0.016 + high * 0.008) * ease(flex, 0.011, 0.231);
                    lift += soft(clear - lift, 0.0032) * ease(flex, 0., 0.022);
                    heading = mix(yaw, angle, x) + 0.034 * sign * flex;
                    grounded = 1. - ease(flex, 0.012, 0.192);
                    goal += (anchor - spot) * x + ry(heading) * V::X * (sign * 0.025 * flex);
                    (weight, roll, toe, lift)
                } else if init {
                    let roll = mix(w(12), m(9), high) * ease(d, -0.899, -0.11);
                    (
                        mask * (1.
                            - ease(d, -0.094 + 0.12 * (1. - high), 0.591 + 0.126 * (1. - high))),
                        roll,
                        roll * (0.109 + 0.205 * ease(d, -0.25, 0.16)),
                        mix(w(8), m(11), high).max(0.) * ease(d, -0.134, 0.242),
                    )
                } else {
                    let roll = mix(w(13), m(8), high) * (1. - ease(d, 0.006, 0.246));
                    (
                        mask * ease(d, -0.615, -0.018),
                        roll,
                        roll * 0.82,
                        mix(w(9), m(10), high).max(0.) * (1. - ease(d, -0.42, -0.016)),
                    )
                };
                let (h, z) = rocker(roll, toe);
                let mut ank = goal + ry(heading) * V::Z * z;
                ank.y = lift + h;
                f.ank = f.ank.lerp(ank, weight);
                f.explicit = f.explicit.max(weight);
                f.pitch = mix(f.pitch, roll, weight);
                f.toe = mix(f.toe, toe, weight);
                f.yaw = mix(f.yaw, heading, weight);
                f.lift = mix(f.lift, lift, weight);
                f.lock = mix(f.lock, grounded, weight);
                f.pole = mix(f.pole, 0.091 * sign, weight);
                let load = if init {
                    window(d, -1.46, -0.73, 0.21, 1.24)
                } else {
                    window(d, -1.63, -0.68, 0.63, 1.63)
                };
                let target = mix(
                    w(10 + usize::from(first)),
                    m(7 - usize::from(first)),
                    r.drive,
                );
                f.bend = mix(f.bend, target, load * if high > 0.5 { 0.80 } else { 0.93 });
            }
        }
    }
    let old = feet.to_vec();
    for (i, f) in feet.iter_mut().enumerate() {
        f.ank = V::from_array(std::array::from_fn(|k| {
            smooth(i, n, 0.014 * HZ, |j| old[j].ank[k])
        }));
        f.pitch = smooth(i, n, 0.011 * HZ, |j| old[j].pitch);
        f.toe = smooth(i, n, 0.012 * HZ, |j| old[j].toe);
        f.bend = smooth(i, n, 0.014 * HZ, |j| old[j].bend);
    }
}
