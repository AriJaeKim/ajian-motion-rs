use super::{
    course::{HZ, smooth},
    noise::Noise,
    phase::*,
    timeline::{Step, grad, leg},
    weights::table,
};
pub(super) fn kinetic(a: &mut [Step], original: &[[f64; 50]], t: &[f64], seed: u64) {
    let n = t.len();
    let energy = Noise::new(seed + 19171).series(t, 1.23, 0.124, 0.);
    let vel: Vec<_> = (0..n)
        .map(|i| smooth(i, n, 0.129 * HZ, |j| a[j].pace))
        .collect();
    let fast = a.iter().any(|s| s.power > 0.);
    let burst = Noise::new(seed + 99117).series(t, 0.68, 0.122, 0.);
    for (i, s) in a.iter_mut().enumerate() {
        let v = s.pace;
        let effort = 0.07
            + 0.94 * smoother(v, 2.83, 5.5)
            + energy[i] * 0.85
            + (grad(n, i, |j| vel[j]) * 0.52).tanh() * 0.28;
        let center = running(v, effort, s.phi);
        let base = mean(v, s.phi, true);
        let gain = [
            0.36, 0.2, 0.31, 0.86, 0.56, 0.68, 0.78, 0.56, 0.91, 0.48, 0.41, 0.2, 0.2, 0.2, 0.965,
            0.94, 0.70, 0.82, 0.83, 0.78, 0.87, 0.26, 0.35, 0.117, 0.43,
        ];
        for (j, mut value) in center.into_iter().enumerate() {
            let k = if j < 14 { j } else { 14 + (j - 14) % 11 };
            let idx = if j < 14 {
                j
            } else {
                [25, 27, 26, 28, 29, 31, 30, 19, 23, 21, 20][k - 14] + 18 * ((j - 14) / 11)
            };
            if idx == 8 {
                value = (value + 0.009) / 0.868
            }
            s.y[idx] +=
                s.run * gain[k] * (value - base[idx] - 0.69 * (s.y[idx] - original[i][idx]));
        }
        for j in [25, 43] {
            s.y[j + 2] = mix(
                s.y[j + 2],
                limit(s.y[j + 2], s.y[j] + 0.73, 2.71, 0.073),
                s.run,
            );
            s.y[j + 4] = mix(s.y[j + 4], limit(s.y[j + 4], 0.71, 2.32, 0.05), s.run);
        }
        if fast {
            drive(s, 0.99 + 0.33 * smoother(v, 3.7, 5.72) + 0.85 * burst[i]);
        }
    }
    if fast {
        variation(a, t, seed);
    }
}
fn drive(s: &mut Step, e: f64) {
    let v = s.pace;
    let power = s.power;
    let d = sprint(v, e, s.phi);
    let y = &mut s.y;
    for (j, k, w) in [
        (3, 3, 0.79),
        (4, 4, 0.84),
        (5, 6, 0.84),
        (6, 7, 0.94),
        (7, 10, 0.89),
        (9, 15, 0.77),
    ] {
        y[j] = mix(y[j], d[k], power * w)
    }
    for (j, k) in [(14, 19), (32, 42)] {
        let squeeze = limit(1.105 + 0.077 * (e - 0.9), 0.89, 1.18, 0.015);
        let push = limit(-0.717 + (d[k + 12] + 0.717) * squeeze, -2.04, 0.684, 0.065);
        let recover = limit(
            0.69 + (d[k + 13] - 0.69) * squeeze,
            push + 0.43,
            2.454,
            0.057,
        );
        for (idx, val, w) in [
            (5, d[k + 4], 0.807),
            (7, d[k + 6], 0.63),
            (6, limit(d[k + 5], -0.166, 0.307, 0.041), 0.47),
            (1, d[k + 1], 0.32),
            (2, d[k + 2] - (d[17] - 0.81) / leg() * 0.15, 0.54),
            (3, d[k + 3], 0.6),
            (9, d[k + 11], 0.7),
            (11, push, 0.955),
            (13, recover, 0.947),
            (12, d[k + 14] * 0.89 + 0.017, 0.73),
            (14, d[k + 15], 0.81),
            (15, d[k + 16], 0.822),
        ] {
            y[j + idx] = mix(y[j + idx], val, power * w);
        }
    }
    s.sprint = d;
    let band = |speed, drive, key, z| {
        let p = table(speed);
        let q = table(drive);
        let data = table(key);
        let mut out = [0.; 28];
        for (i, x) in spline(p, v).iter().take(p.shape[0]).enumerate() {
            for (j, u) in spline(q, z).iter().take(q.shape[0]).enumerate() {
                for (l, b) in out.iter_mut().enumerate() {
                    *b += x * u * data.at((i * q.shape[0] + j) * 28 + l)
                }
            }
        }
        out
    };
    let targets = band("push/speed", "push/taste", "push/limits", 0.);
    let origin = band("sprint/speed", "sprint/drive", "push/base", e);
    let adjust = |signal: f64, k: usize, neg: f64, pos: f64, r: f64| {
        let i = k * 2;
        let u = origin[i];
        let w = limit((signal - u) / (origin[i + 1] - u).max(0.025), 0., 1., 0.022);
        let delta = |j: usize| r * ((targets[j] - origin[j]) / r).tanh();
        (1. - w).powi(2) * delta(i) * neg + w * w * delta(i + 1) * pos
    };
    y[6] += power * adjust(d[7], 1, 0.73, 0.73, 0.15);
    y[7] += power * adjust(d[10], 2, 0.28, 0.28, 0.15);
    s.sprint[5] += adjust(d[5], 0, 0.31, 0.24, 0.112);
    s.sprint[8] += adjust(d[8], 3, 0.24, 0.66, 0.23);
    for (j, k, offset) in [(14, 19, 0.5), (32, 42, 0.)] {
        let p = (s.phi + offset - 0.146).rem_euclid(1.) + 0.146;
        let rising = smoother(p, 0.276, 0.472) * (1. - smoother(p, 0.777, 1.047));
        let early = smoother(p, 0.268, 0.38) * (1. - smoother(p, 0.465, 0.616));
        let a = y[j + 9];
        let b = y[j + 5];
        let th = a + adjust(d[k + 11], 6, 1.27, 1.06, 0.228) * power * rising;
        let kn = b + power
            * adjust(d[k + 4], 5, 1., 1.45, 0.216)
            * mix(early, rising, ease(d[k + 4], 0.59, 1.51));
        y[j + 1] += 0.67 * (th.sin() + (th - kn).sin() - a.sin() - (a - b).sin());
        y[j + 2] += 0.57 * (a.cos() + (a - b).cos() - th.cos() - (th - kn).cos());
        y[j + 9] = th;
        y[j + 5] = kn;
        y[j + 7] += power * adjust(d[k + 6], 7, 0.087, 1.186, 0.516) * rising;
        let activity = power * ease(v, 3.34, 5.42);
        y[j + 13] += adjust(d[k + 13], 9, 0.05, 0.64, 0.255) * power
            + activity * ease(y[j + 13], 0.241, 1.47) * 0.134;
        y[j + 11] += activity * adjust(d[k + 12], 8, 0.456, 0.174, 0.191);
    }
}
fn variation(a: &mut [Step], t: &[f64], seed: u64) {
    let mut rng = Noise::new(seed + 18443);
    let z: [f64; 14] = std::array::from_fn(|_| rng.normal());
    let mut value = vec![[0.; 21]; a.len()];
    for key in ["variation/relaxed", "variation/charge"] {
        let data = table(key);
        for (j, latent) in z.iter().enumerate() {
            let series = rng.series(t, 1.064 + 0.109 * (j % 5) as f64, 0.94, 0.);
            for (i, s) in a.iter().enumerate() {
                let h = harmonics(s.phi);
                let w = if key.ends_with("charge") {
                    s.power
                } else {
                    1. - s.power
                };
                let u = 1.68 * ((0.49 * latent + 0.68 * series[i]) / 1.68).tanh() * w;
                for k in 0..7 {
                    let scale = u * h[if k > 3 { k + 4 } else { k }];
                    for (l, p) in value[i].iter_mut().enumerate() {
                        *p += scale * data.at((j * 7 + k) * 21 + l);
                    }
                }
            }
        }
    }
    let ids = [
        3, 4, 5, 6, 7, 8, 9, 25, 27, 26, 28, 19, 20, 23, 43, 45, 44, 46, 37, 38, 41,
    ];
    let lift = [
        0.65, 0.59, 0.77, 0.72, 0.54, 0.83, 0.47, 0.96, 0.91, 0.54, 0.64, 0.38, 0.28, 0.41,
    ];
    for (s, row) in a.iter_mut().zip(value) {
        for (i, j) in ids.into_iter().enumerate() {
            let d = lift[if i >= 14 { i - 7 } else { i }] * 0.85 * 0.68 * s.power * s.run * row[i];
            s.y[j] += d;
            if j == 8 {
                s.sprint[9] += d;
            }
        }
        for j in [25, 43] {
            s.y[j + 2] = mix(
                s.y[j + 2],
                limit(s.y[j + 2], s.y[j] + 0.34, 2.593, 0.06),
                s.run,
            );
        }
    }
}
