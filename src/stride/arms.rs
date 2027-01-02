use super::{
    course::{HZ, smooth},
    feet::soft,
    noise::Noise,
    phase::*,
    pose::{align, ry, xyz},
    timeline::{Step, grad, shift},
    weights::table,
};
use crate::digits::bone;
use crate::types::Detail;
use glam::{DMat3, DQuat as Q, DVec3 as V};
use std::f64::consts::TAU;
fn ray(p: f64, x: f64) -> V {
    let z = (1. - x * x).max(0.002).sqrt();
    V::new(x, -z * p.cos(), z * p.sin())
}
fn frame(z: V, h: V) -> Q {
    let z = z.normalize();
    let x = h.cross(z).normalize();
    Q::from_mat3(&DMat3::from_cols(x, z.cross(x), z))
}
fn wrist(w: usize, s: f64, lower: V, inward: f64, upward: f64, spin: f64) -> Q {
    let d = -s * V::X;
    let lead = (d - lower * lower.dot(d)).normalize();
    let up = lead.cross(lower).normalize() * s;
    let a = inward.sin();
    let b = upward.sin();
    let along = (lead * a + up * b + lower * (1. - a * a - b * b).max(0.02).sqrt()).normalize();
    let center = (lead - along * lead.dot(along)).normalize();
    let normal = center * spin.cos() + center.cross(along) * s * spin.sin();
    let shaft = (bone(w + 4).1 + bone(w + 7).1).normalize();
    let wide = (bone(w + 1).1 - bone(w + 10).1).normalize();
    frame(along, normal) * frame(shaft, wide.cross(shaft) * (-s)).inverse()
}
fn digits(q: &mut [Q; 51], w: usize, s: f64, grip: f64, learned: f64, weight: f64) {
    let normal = (bone(w + 1).1 - bone(w + 10).1)
        .cross(bone(w + 4).1)
        .normalize()
        * (-s);
    let mut local = [Q::IDENTITY; 15];
    for (j, scale) in [0.74, 0.87, 1.07, 1.23].into_iter().enumerate() {
        let axis = bone(w + 2 + 3 * j).1.cross(normal).normalize();
        for (k, amp) in [0.29, 0.79, 0.58].into_iter().enumerate() {
            let mut v = Q::from_axis_angle(
                axis,
                grip * amp * scale + if k == 0 { 0.012 } else { 0.036 },
            );
            if k == 0 {
                v *= Q::from_scaled_axis(normal * ((1.5 - j as f64) * s * 0.051 * (1. - grip)))
            }
            local[3 * j + k] = v;
        }
    }
    for (i, v) in [0.28, 0.34, 0.25].into_iter().enumerate() {
        let b = v * grip + 0.065;
        local[12 + i] = xyz(-b * 0.55, s * b * 0.5, -s * b * 0.38);
    }
    if weight > 0. {
        let nodes = table("arms/digits");
        let data = table("arms/digit_rot");
        let u = not_a_knot::<10>(nodes, limit(learned, nodes.at(0), nodes.at(9), 0.057));
        for (i, v) in local.iter_mut().enumerate() {
            let r = V::from_array(std::array::from_fn(|j| {
                u.iter()
                    .enumerate()
                    .map(|(k, x)| x * data.at(k * 45 + i * 3 + j))
                    .sum()
            }));
            *v = v.slerp(Q::from_scaled_axis(r * V::new(1., s, s)), weight);
        }
    }
    for (i, v) in local.into_iter().enumerate() {
        let j = w + 1 + i;
        q[j] = q[bone(j).0] * v;
    }
}
fn regression<const N: usize, const STRIDE: usize>(x: &[f64]) -> [f64; N] {
    let (c, s, w) = if STRIDE == 2 {
        (
            table("arms/planexc"),
            table("arms/planexs"),
            table("arms/planeweight"),
        )
    } else {
        (
            table("arms/palmxc"),
            table("arms/palmxs"),
            table("arms/palmweight"),
        )
    };
    let mut y = std::array::from_fn(|i| w.at(x.len() * STRIDE + i));
    for (j, z) in x.iter().enumerate() {
        let b = ((z - c.at(j)) / s.at(j)).clamp(-3.2, 3.2);
        for (i, v) in y.iter_mut().enumerate() {
            *v += b * w.at(j * STRIDE + i);
        }
    }
    y
}
fn features(a: &[Step], i: usize, sign: f64, f: &[[f64; 9]]) -> [f64; 38] {
    let s = &a[i];
    let n = a.len();
    let speed = s.pace;
    let rate = TAU * (1.045 + speed * 0.15).clamp(0.95, 2.14);
    let derivative = |k: usize, sigma| grad(n, i, |l| smooth(l, n, sigma * HZ, |j| f[j][k])) / rate;
    let [upper, fore, lean, ua, la, elbow, az, ax, ay] = f[i];
    let v = (speed - 3.52) / 1.44;
    let u = upper + 0.37;
    let b = fore - 1.03;
    let z = lean - 0.121;
    let y = (s.y[5] + s.steer.pose) * sign;
    let du = derivative(0, 0.033);
    let db = derivative(1, 0.033);
    let stance = (s.y[33] - s.y[15]) * super::timeline::leg() * s.ratio() * sign;
    [
        v,
        u,
        b,
        z,
        y,
        du,
        db,
        grad(n, i, |j| a[j].frame.heading) * sign,
        stance,
        v * v,
        u * u,
        b * b,
        du * du,
        db * db,
        u * v,
        b * v,
        z * u,
        y * u,
        y * b,
        y * db,
        u * du,
        b * db,
        v * db,
        u * b,
        fore.cos(),
        fore.sin(),
        ua,
        la,
        elbow,
        az,
        ax,
        ay,
        derivative(6, 0.04),
        la * la,
        la * fore,
        la * upper,
        ay * upper,
        ua * upper,
    ]
}
pub(super) fn apply(a: &[Step], world: &mut [[Q; 51]], rng: &mut Noise, t: &[f64], detail: Detail) {
    let n = a.len();
    let running = a.iter().any(|s| s.run > 0.);
    let sprint = a.iter().any(|s| s.power > 0.);
    let with_digits = detail.includes_digits();
    for (j, k, sign, start) in [(6, 25, -1., 65), (25, 43, 1., 72)] {
        let drift = rng.series(t, 0.89, 0.018 * 0.85, 0.);
        let l = bone(j + 1).1.length();
        let m = bone(j + 2).1.length();
        let w = j + 2;
        let mut f: Vec<_> = a
            .iter()
            .enumerate()
            .map(|(i, s)| {
                [
                    s.y[k] - 0.013 + 0.32 * drift[i] + s.change.swing * 0.52,
                    s.y[k + 2] - 0.028 + drift[i] + s.change.swing,
                    s.y[8],
                    0.,
                    0.,
                    0.,
                    0.,
                    0.,
                    0.,
                ]
            })
            .collect();
        let plane: Vec<[f64; 2]> = (0..n)
            .map(|i| regression::<2, 2>(&features(a, i, sign, &f)[..26]))
            .collect();
        let mut dirs = vec![[0.; 4]; n];
        let mut needs = vec![0.; n];
        let mut passing = vec![0.; n];
        for (i, s) in a.iter().enumerate() {
            let u = f[i][0];
            let b = f[i][1];
            let r = s.run;
            let x = limit(s.y[k + 1] - 0.033, -0.01, 0.53, 0.015);
            let y = limit(s.y[k + 3] - 0.016, -0.50, 0.39, 0.015);
            let high = limit(
                smooth(i, n, 0.025 * HZ, |j| plane[j][0]),
                0.098,
                0.498,
                0.018,
            ) - 0.042;
            let low = limit(
                smooth(i, n, 0.025 * HZ, |j| plane[j][1]),
                -0.61,
                0.462,
                0.02,
            );
            let x = mix(x, high, r * 0.53 * (1. - s.power * 0.84));
            let y = mix(y, low, r * 0.61 * (1. - s.power * 0.88));
            passing[i] = (-((u * 0.54 + b * 0.46) / 0.36).powi(2)).exp();
            let ahead = u.sin() * l + b.sin() * m;
            let alongside = (-((ahead - 0.008) / 0.105).powi(2)).exp();
            let safe = mix(
                0.055 + 0.043 * alongside,
                0.023 + 0.074 * (1. - ease(ahead, 0.004, 0.193)),
                r,
            );
            let safe = mix(safe, 0.096 - 0.172 * ease(ahead, 0.115, 0.316), r);
            needs[i] = soft(safe - x * l - y * m, 0.007);
            dirs[i] = [u, b, x, y];
        }
        for (i, v) in dirs.iter_mut().enumerate() {
            let need = smooth(i, n, 0.036 * HZ, |j| needs[j]);
            v[2] += need * 0.23 / l;
            v[3] += need * 0.77 / m;
            let p = &a[i].change;
            if p.route {
                let at = if sign < 0. { 15 } else { 20 };
                let rest = [
                    p.rest[at] - 0.027,
                    p.rest[at + 2] - 0.047,
                    p.rest[at + 1] + 0.006,
                    p.rest[at + 3] + 0.037,
                ];
                let idle = [
                    -0.104 + 0.24 * drift[i],
                    0.206 + drift[i] * 0.55,
                    0.184,
                    0.182,
                ];
                for l in 0..4 {
                    v[l] = mix(mix(v[l], idle[l], p.arm_idle), rest[l], p.arm_rest);
                }
                let sway = (ry(-a[i].h) * (a[i].root - a[i].frame.path)).x;
                let avoid =
                    soft(0.093 - sign * sway * 0.225 - v[2] * l - v[3] * m, 0.007) * p.arm_rest;
                v[2] += avoid * 0.334 / l;
                v[3] += avoid * 0.666 / m;
            }
        }
        if sprint {
            let raw = dirs.clone();
            for (i, v) in dirs.iter_mut().enumerate() {
                for (k, x) in v.iter_mut().enumerate() {
                    *x = mix(*x, smooth(i, n, 0.018 * HZ, |j| raw[j][k]), a[i].power);
                }
            }
        }
        let mut lower = vec![V::ZERO; n];
        let mut grip = if with_digits { vec![0.; n] } else { Vec::new() };
        for (i, (s, q)) in a.iter().zip(world.iter_mut()).enumerate() {
            let [u, b, x, y] = dirs[i];
            let r = s.run;
            let top = ray(u, x * sign);
            let low = ray(b, y * sign);
            let local = xyz(0., 0., -s.steer.arm_bank) * ry(s.steer.arms);
            let reference = ry(s.h) * local;
            let axis = |v, rest, p: f64, swivel: f64| {
                let rot = xyz(-p, -sign * swivel, 0.);
                reference * align(rot * rest, v) * rot
            };
            q[j] = axis(top, bone(j + 1).1, u, 0.19 + 0.061 * r);
            q[j + 1] = axis(low, bone(j + 2).1, b, 0.263 + 0.091 * r);
            let tilt = shift(n, i, -0.024 - 0.011 * r, |j| dirs[j][1])
                - (5.8 + 0.9 * sign).to_radians()
                + drift[i] * 0.4;
            let twist =
                (0.13 + 0.066 * r) * b.sin() - 0.106 * u - 0.428 * r - 0.075 + drift[i] * 1.10;
            let palm = 0.48 * bone(w + 4).1 + 0.32 * bone(w + 7).1 + 0.20 * bone(w + 1).1;
            let rel = xyz(-tilt, 0., 0.)
                * xyz(
                    5f64.to_radians(),
                    (-sign * 16.).to_radians(),
                    (-sign * 31.).to_radians(),
                );
            let along = ray(tilt, (0.67 * y + 0.034 * passing[i]) * sign);
            q[w] = reference
                * Q::from_scaled_axis(along * (-sign * twist))
                * align(rel * palm, along)
                * rel;
            if with_digits {
                grip[i] = 0.342
                    + 0.482 * r
                    + 0.028 * sign * (0.5 + 1.45 * t[i]).sin() * 0.85
                    + 0.037 * u.sin();
            }
            let top = local * top;
            let low = local * low;
            lower[i] = low;
            let spine = ry(-s.h) * (q[0] * bone(1).1 + q[1] * bone(2).1);
            let ch = ry(-s.h) * (q[2] * bone(j - 1).1 + q[j - 1] * bone(j).1)
                + spine
                + top * l
                + low * m;
            f[i] = [
                top.z.atan2(-top.y),
                low.z.atan2(-low.y),
                spine.z.atan2(spine.y),
                top.x * sign,
                low.x * sign,
                top.dot(low).clamp(-1., 1.).acos(),
                ch.z,
                ch.x * sign,
                ch.y,
            ];
        }
        let mut values = vec![[0.; 7]; n];
        if running {
            if with_digits {
                let raw: Vec<[f64; 7]> = a
                    .iter()
                    .enumerate()
                    .map(|(i, s)| {
                        let y = regression::<7, 7>(&features(a, i, sign, &f));
                        std::array::from_fn(|k| mix(y[k], s.sprint[start + k], s.power * 0.916))
                    })
                    .collect();
                for (i, v) in values.iter_mut().enumerate() {
                    *v = std::array::from_fn(|k| smooth(i, n, 0.031 * HZ, |j| raw[j][k]));
                }
            } else {
                // Skip channel 6 (digit-only curl regression) under Detail::Body.
                let raw: Vec<[f64; 6]> = a
                    .iter()
                    .enumerate()
                    .map(|(i, s)| {
                        let y = regression::<6, 7>(&features(a, i, sign, &f));
                        std::array::from_fn(|k| mix(y[k], s.sprint[start + k], s.power * 0.916))
                    })
                    .collect();
                for (i, v) in values.iter_mut().enumerate() {
                    for k in 0..6 {
                        v[k] = smooth(i, n, 0.031 * HZ, |j| raw[j][k]);
                    }
                }
            }
        }
        for (i, (s, q)) in a.iter().zip(world.iter_mut()).enumerate() {
            let [x, y, spin, qx, qy, qz, curl] = values[i];
            let cap = |x: f64, r: f64| 0.5 * r * (x * 2. / r).tanh();
            let rot = ry(s.h)
                * wrist(
                    w,
                    sign,
                    lower[i],
                    cap(x * 0.81, 0.65),
                    cap(y - 0.021, 0.6),
                    limit(spin, -0.975, -0.084, 0.052),
                );
            let base = rot
                * Q::from_scaled_axis(V::new(qx * 0.9, sign * qy * 0.91, sign * qz * 0.78))
                    .inverse();
            let arm = align(base * bone(w).1, ry(s.h) * lower[i]) * base;
            let amount =
                (s.run * (1. - s.change.arm_idle) * (1. - s.change.arm_rest)).clamp(0., 1.);
            q[j + 1] = q[j + 1].slerp(arm, amount);
            q[w] = q[w].slerp(rot, amount);
            if with_digits {
                let mean = smooth(i, n, 0.24 * HZ, |j| values[j][6]);
                let target = mix(
                    mean * 0.7 + curl * 0.3 + 0.104 + 0.13 * ease(s.pace, 2.5, 5.25),
                    0.51 * curl + 0.137,
                    s.power,
                );
                digits(
                    q,
                    w,
                    sign,
                    grip[i],
                    limit(target, if sprint { 0.24 } else { 0.31 }, 1.06, 0.056),
                    amount,
                );
            }
        }
    }
}
