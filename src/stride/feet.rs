use super::{
    balance,
    course::{HZ, smooth},
    phase::*,
    pose::{align, ry, xyz},
    timeline::{Step, leg, linear},
    weights::table,
};
use crate::digits::bone;
use glam::{DQuat as Q, DVec3 as V};
pub(super) fn soft(x: f64, r: f64) -> f64 {
    x.max(0.) + r * (-x.abs() / r).exp().ln_1p()
}
pub fn rocker(p: f64, b: f64) -> (f64, f64) {
    let (si, co) = p.sin_cos();
    let (sb, cb) = b.sin_cos();
    let h = [
        0.074 * co - 0.028 * si,
        0.074 * co + 0.04 * si,
        0.05 * co + 0.104 * si + 0.023 * cb + 0.012 * sb,
        0.05 * co + 0.104 * si + 0.020 * cb + 0.055 * sb,
    ];
    let height = h
        .into_iter()
        .reduce(|a, b| a + soft(b - a, 0.00145))
        .unwrap()
        + 0.001;
    (
        height,
        mix(
            -0.028 * (1. - co) + 0.074 * si,
            0.104 * (1. - co) + 0.05 * si + 0.055 * (1. - cb) + 0.020 * sb,
            ease(p, -0.09, 0.07),
        ),
    )
}
#[derive(Clone, Copy, Default)]
pub(super) struct Foot {
    pub ank: V,
    pub anchor: V,
    pub explicit: f64,
    pub pitch: f64,
    pub toe: f64,
    pub yaw: f64,
    pub phase: f64,
    pub lock: f64,
    pub lift: f64,
    pub bend: f64,
    pub pole: f64,
}
// Preserve the decimal threshold used by the fitted release detector.
const RELEASE_RAD: f64 = 523599. / 1_000_000.;
fn release(a: &[Step], f: &mut [Foot]) {
    let n = a.len();
    let mut active = vec![0.; n];
    let grid = table("release/time");
    let data = table("release/curves");
    let m = grid.shape[0];
    let lo = grid.at(0);
    let hi = grid.at(m - 1);
    for i in 1..n {
        let prev = f[i - 1];
        if !(f[i].pitch >= RELEASE_RAD
            && prev.pitch < RELEASE_RAD
            && prev.phase > 0.145
            && prev.phase < 0.63)
        {
            continue;
        }
        if a[i.saturating_sub(15)..(i + 14).min(n)]
            .iter()
            .all(|s| s.run < 1e-6)
        {
            continue;
        }
        let t = (RELEASE_RAD - prev.pitch) / (f[i].pitch - prev.pitch);
        let c = (i - 1) as f64 + t;
        let v = mix(a[i - 1].pace, a[i].pace, t);
        let w = not_a_knot::<9>(table("release/conditions"), v);
        let y: [f64; 40] = std::array::from_fn(|k| {
            w.iter()
                .enumerate()
                .map(|(j, u)| u * data.at(j * m + k))
                .sum()
        });
        for (j, u) in active.iter_mut().enumerate() {
            let x = (j as f64 - c) / HZ;
            if x >= lo && x < hi {
                *u += smoother(x, lo, -0.072)
                    * (1. - smoother(x, 0.084, hi))
                    * pchip(m, |k| (grid.at(k), y[k]), x)
            }
        }
    }
    let toe: Vec<_> = active
        .iter()
        .zip(f.iter())
        .map(|(&x, b)| {
            limit(x, 0., (b.pitch + 0.018).max(0.01), 0.013) * ease(b.pitch, -0.014, 0.114)
        })
        .collect();
    for (i, b) in f.iter_mut().enumerate() {
        b.toe = mix(
            b.toe,
            b.pitch - smooth(i, n, 0.010 * HZ, |j| toe[j]),
            a[i].run,
        );
    }
}
fn plan(a: &[Step], side: usize) -> Vec<Foot> {
    let n = a.len();
    let sign = if side == 0 { -1. } else { 1. };
    let k = 14 + 18 * side;
    let phi: Vec<_> = a.iter().map(|s| s.phi).collect();
    let at = |x, f: fn(&Step) -> f64| {
        let (j, u) = linear(&phi, x);
        mix(f(&a[j]), f(&a[j + 1]), u)
    };
    let mut feet: Vec<_> = a
        .iter()
        .map(|s| {
            let r = s.run;
            let phase = (s.phi + if side == 0 { 0.5 } else { 0. } + 0.23).rem_euclid(1.) - 0.23;
            let raw = s.y[k + 7];
            let pitch = raw * (1. - 0.46 * (1. - ease(raw.abs(), 0.008, 0.069)));
            let free = if phase < 0. {
                1.
            } else {
                ease(phase, 0.49 - 0.144 * r, 0.664 - 0.144 * r)
            };
            let toe = pitch
                - limit(pitch, -0.015, 1.32, 0.028)
                    * (1. - free)
                    * ease(phase, 0.28 - 0.095 * r, 0.453 - 0.115 * r);
            Foot {
                phase,
                pitch,
                toe,
                yaw: s.h + sign * limit(0.77 * s.y[k + 8], -0.098, 0.245, 0.015),
                bend: s.y[k + 5],
                pole: sign * limit(s.y[k + 6], -0.245, 0.32, 0.015),
                ..Default::default()
            }
        })
        .collect();
    if a.iter().any(|s| s.run > 0.) {
        release(a, &mut feet)
    }
    let yaw: Vec<_> = feet.iter().map(|f| f.yaw).collect();
    let mut curves = vec![V::ZERO; n];
    let mut floors = vec![(0., 0.); n];
    for (i, (s, f)) in a.iter().zip(&mut feet).enumerate() {
        let r = s.run;
        let p = f.phase;
        let origin = s.phi - p;
        let (j, u) = linear(&phi, origin + 0.21);
        let lock = ease(p, -0.096 + 0.06 * r, -0.001 + 0.105 * r)
            * (1. - ease(p, 0.457 - 0.168 * r, 0.627 - 0.147 * r));
        let sweep = (at(origin + 0.53, |s| s.h) - at(origin - 0.072, |s| s.h)).abs();
        let bend = ease(sweep, 0.008, 0.218) * (1. - ease(s.frame.speed, 3.15, 4.15));
        let turn = ease(p, -0.114 + 0.039 * r, -0.046 + 0.086 * r)
            * (1. - ease(p, 0.516 - 0.168 * r, 0.666 - 0.147 * r));
        f.yaw = mix(f.yaw, mix(yaw[j], yaw[j + 1], u), mix(lock, turn, bend));
        let ratio = s.ratio();
        floors[i] = rocker(f.pitch, f.toe);
        curves[i] = s.root + ry(s.h) * V::new(s.y[k] * sign, 0., s.y[k + 1] * ratio) * leg()
            - ry(f.yaw) * V::Z * floors[i].1;
        let snap = ease(p, -0.087 + 0.065 * r, 0.011 + 0.091 * r)
            * (1. - ease(p, 0.511 - 0.193 * r, 0.636 - 0.164 * r));
        let load = ease(p, -0.1075 + 0.065 * r, -0.022 + 0.091 * r)
            * (1. - ease(p, 0.526 - 0.193 * r, 0.6465 - 0.164 * r));
        f.lock = mix(snap, load, bend);
    }
    let raw = |x| {
        let (j, u) = linear(&phi, x);
        let y = |i: usize| a[i].y[k + 2] + a[i].y[2];
        mix(y(j), y(j + 1), u) * leg()
    };
    for (i, (s, f)) in a.iter().zip(&mut feet).enumerate() {
        let r = s.run;
        let p = f.phase;
        let contact = s.phi - p + 0.178 + 0.012 * r;
        let (j, u) = linear(&phi, contact);
        let mut off = curves[j].lerp(curves[j + 1], u);
        let h = at(contact, |s| s.h);
        let path = a[j].frame.path.lerp(a[j + 1].frame.path, u);
        let old = (ry(-h) * (off - path)).x * sign;
        off += ry(h)
            * V::X
            * ((limit(old, 0.032, 0.075, 0.006) - old) * sign - at(contact, |s| s.steer.outside));
        f.anchor = off;
        let mid = ease(p, 0.35, 0.57) * (1. - ease(p, 0.59, 0.77));
        let shift = ry(s.h) * V::X * s.steer.outside;
        let (floor, z) = floors[i];
        f.ank = (curves[i] - shift * (0.89 - 0.47 * mid)).lerp(off, f.lock) + ry(f.yaw) * V::Z * z;
        let phase = (s.phi + if side == 0 { 0.5 } else { 0. } - 0.158).rem_euclid(1.);
        let left = s.phi - phase;
        let baseline = mix(raw(left), raw(left + 1.), smoother(phase, 0., 1.));
        let dy = raw(s.phi) - baseline + 0.075 - floor;
        f.lift = soft(dy, 0.0026)
            * (ease(p, 0.505 - 0.219 * r, 0.631 - 0.193 * r) + 1.
                - ease(p, -0.071 + 0.067 * r, 0.012 + 0.107 * r));
        f.ank.y = floor + f.lift;
        let carry =
            ease(f.lift, 0.018, 0.115) * (0.105 + 0.464 * limit(f.lift / 0.46, 0., 1., 0.013));
        f.ank += shift * (carry - 0.47 * mid) * (1. - f.lock);
    }
    let goals: Vec<_> = feet.iter().map(|f| f.ank).collect();
    for (i, f) in feet.iter_mut().enumerate() {
        f.ank = V::from_array(std::array::from_fn(|k| {
            smooth(i, n, 0.012 * HZ, |j| goals[j][k])
        }));
    }
    feet
}
pub(super) fn solve(
    a: &mut [Step],
    world: &mut [[Q; 51]],
    schedule: Option<&super::course::Schedule>,
) {
    for (s, q) in a.iter().zip(world.iter_mut()) {
        q[0] = ry(s.h + s.y[3] + s.steer.yaw) * xyz(s.hip_pitch, 0., s.y[4] + s.steer.roll);
    }
    let mut feet = [plan(a, 0), plan(a, 1)];
    if let Some(c) = schedule {
        for (k, f) in feet.iter_mut().enumerate() {
            super::changes::shoe(a, c, f, k);
        }
    }
    balance::solve(a, &mut feet, world);
    for (i, (s, q)) in a.iter().zip(world.iter_mut()).enumerate() {
        for (k, track) in feet.iter().enumerate() {
            let f = track[i];
            let j = 43 + 4 * k;
            let hip = s.root + q[0] * bone(j).1;
            let u = bone(j + 1).1;
            let v = bone(j + 2).1;
            let (l, m) = (u.length(), v.length());
            let delta = f.ank - hip;
            let d = delta
                .length()
                .clamp((l - m).abs() + 0.00016, l + m - 0.00016);
            let dir = delta.normalize();
            let hint = ry(s.h + f.pole) * V::Z;
            let pole = (hint - dir * dir.dot(hint)).normalize();
            let b = (l * l - m * m + d * d) / (2. * d);
            let knee = dir * b + pole * (l * l - b * b).max(0.).sqrt();
            let twist = ry(s.h + f.pole * 0.71);
            q[j] = align(twist * u, knee) * twist;
            q[j + 1] = align(twist * v, dir * d - knee) * twist;
            q[j + 2] = ry(f.yaw) * Q::from_rotation_x(f.pitch);
            q[j + 3] = ry(f.yaw) * Q::from_rotation_x(f.toe);
        }
    }
}
