use super::{
    course::{Frame, Gait, HZ, smooth},
    inference::{condition, forward},
    noise::{Noise, cubic, derivatives},
    phase::*,
    weights::table,
};
use glam::{DQuat, DVec3};
pub(super) const PAD: usize = 120;
pub(super) fn leg() -> f64 {
    crate::digits::bone(44).1.length() + crate::digits::bone(45).1.length()
}
#[derive(Clone)]
pub(super) struct Step {
    pub frame: Frame,
    pub pace: f64,
    pub change: super::changes::Change,
    pub run: f64,
    pub power: f64,
    pub stats: [f64; 8],
    pub cad: f64,
    pub phi: f64,
    pub h: f64,
    pub y: [f64; 50],
    pub sprint: [f64; 79],
    pub root: DVec3,
    pub vertical: f64,
    pub hip_pitch: f64,
    pub bias: f64,
    pub steer: super::steering::Steer,
}
impl Step {
    pub fn ratio(&self) -> f64 {
        let ratio = self.pace * 120. / self.cad / leg() / self.stats[5].max(0.15);
        if self.change.route {
            limit(ratio, 0.765, 1.135, 0.02)
        } else {
            ratio
        }
    }
}
pub(super) fn linear(axis: &[f64], x: f64) -> (usize, f64) {
    let j = axis.partition_point(|&a| a < x).clamp(1, axis.len() - 1);
    (
        j - 1,
        ((x - axis[j - 1]) / (axis[j] - axis[j - 1])).clamp(0., 1.),
    )
}
pub(super) fn shift(n: usize, i: usize, dt: f64, f: impl Fn(usize) -> f64) -> f64 {
    let t = (i as f64 + dt * HZ).clamp(0., (n - 1) as f64);
    let j = t.floor() as usize;
    mix(f(j), f((j + 1).min(n - 1)), t - j as f64)
}
pub(super) fn grad(n: usize, i: usize, f: impl Fn(usize) -> f64) -> f64 {
    let a = i.saturating_sub(1);
    let b = (i + 1).min(n - 1);
    (f(b) - f(a)) * HZ / (b - a) as f64
}
fn predict(a: &mut [Step], phi: &[f64], seed: u64) {
    let start = phi[0].floor() - 1.;
    let m = ((phi[phi.len() - 1].ceil() + 2. - start) * 2.) as usize;
    let knots: Vec<_> = (0..m)
        .map(|i| linear(phi, start + i as f64 * 0.5))
        .collect();
    let at = |i: usize, f: fn(&Step) -> f64| {
        let (j, u) = knots[i];
        mix(f(&a[j]), f(&a[j + 1]), u)
    };
    let ctx: Vec<_> = (0..m)
        .map(|i| {
            let (j, u) = knots[i];
            let l = i.saturating_sub(1);
            let r = (i + 1).min(m - 1);
            let turn =
                (at(r, |s| s.frame.heading) - at(l, |s| s.frame.heading)) * 2. / (r - l) as f64;
            condition(
                at(i, |s| s.pace),
                at(i, |s| s.cad),
                at(i, |s| s.run),
                turn,
                std::array::from_fn(|k| mix(a[j].stats[k], a[j + 1].stats[k], u)),
            )
        })
        .collect();
    let mut rng = Noise::new(seed + 997);
    let mut latent = [0.; 12];
    let coeff: Vec<_> = (0..m)
        .map(|i| {
            for z in &mut latent {
                let next = rng.normal();
                *z = if i == 0 {
                    next
                } else {
                    0.924 * *z + 0.383 * next
                };
            }
            let c = std::array::from_fn(|k| ctx[(i + 2 * k).saturating_sub(4).min(m - 1)]);
            forward(&c, &latent.map(|z| z.clamp(-2., 2.) * 0.25 * 0.85))
        })
        .collect();
    let scale = table("predict/scale");
    let basis: Vec<_> = phi.iter().copied().map(harmonics).collect();
    for k in 0..750 {
        let y: Vec<_> = coeff.iter().map(|row| row[k]).collect();
        let d = derivatives(&y);
        for (s, h) in a.iter_mut().zip(&basis) {
            let x = (s.phi - start) * 2.;
            let j = x.floor() as usize;
            s.y[k % 50] +=
                h[k / 50] * cubic(y[j], y[j + 1], d[j], d[j + 1], x - j as f64) * scale.at(k % 50);
        }
    }
}
pub(super) fn decode(
    frames: &[Frame],
    kind: Option<Gait>,
    seed: u32,
    left: bool,
    mut schedule: Option<&mut super::course::Schedule>,
) -> Result<(Vec<Step>, Noise, Vec<f64>), &'static str> {
    let seed = seed as u64;
    let mut rng = Noise::new(seed);
    let n = frames.len() + 2 * PAD;
    let t: Vec<_> = (0..n).map(|i| (i as f64 - PAD as f64) / HZ).collect();
    let low = if kind.is_none() {
        rng.series(&t, 0.92, 0.007, 0.)
    } else {
        rng.series(&t, 0.93, 0.009, 0.)
    };
    let high = if kind.is_none() {
        rng.series(&t, 1.69, 0.01, 0.)
    } else {
        rng.series(&t, 2.12, 0.007, 0.)
    };
    let frame = |i: usize| {
        if let Some(c) = schedule.as_ref() {
            return c.padded[i];
        }
        let k = i.saturating_sub(PAD).min(frames.len() - 1);
        let mut f = frames[k];
        let ds = (i as f64 - (PAD + k) as f64) * f.speed / HZ;
        f.path += DQuat::from_rotation_y(f.heading) * DVec3::Z * ds;
        f
    };
    let pace = |i: usize| {
        let v = frame(i).speed;
        if kind.is_some() {
            return v.max(0.63);
        }
        let fast =
            shift(n, i, -0.19, |j| frame(j).speed).max(shift(n, i, 0.19, |j| frame(j).speed));
        (0.62 * v + 0.38 * fast).max(0.81)
    };
    let mut a: Vec<_> = (0..n)
        .map(|i| {
            let f = frame(i);
            let v = pace(i);
            let run = match kind {
                Some(Gait::Walk) => 0.,
                Some(_) => 1.,
                None => smooth(i, n, 0.071 * HZ, |j| {
                    ease(
                        0.8 * pace(j) + 0.2 * shift(n, j, 0.19, |k| frame(k).speed),
                        1.52,
                        2.46,
                    )
                }),
            };
            let power = match kind {
                Some(Gait::Sprint) => smoother(v, 0.64, 2.85),
                None => {
                    let nodes = &schedule.as_ref().ok_or("missing route schedule")?.nodes;
                    pchip(nodes.len(), |k| nodes[k], t[i]) * smoother(f.speed, 0.64, 2.85)
                }
                _ => 0.,
            };
            let w = stats(v, false);
            let r = stats(v, true);
            let stats: [f64; 8] = std::array::from_fn(|k| mix(w[k], r[k], run));
            let speeds = [2.65, 3.65, 4.5, 5.45, 6.54];
            let goals = [179., 193., 201., 208., 218.];
            let (j, u) = linear(&speeds, v);
            let cad = mix(stats[0], mix(goals[j], goals[j + 1], u), 0.44 * power)
                * (1. + 0.85 * (low[i] + high[i]));
            Ok(Step {
                frame: f,
                pace: v,
                change: Default::default(),
                run,
                power,
                stats,
                cad,
                phi: 0.,
                h: smooth(i, n, if kind.is_some() { 0.095 } else { 0.092 } * HZ, |j| {
                    frame(j).heading
                }),
                y: [0.; 50],
                sprint: [0.; 79],
                root: f.path,
                vertical: 0.,
                hip_pitch: -0.042 + 0.146 * run,
                bias: 0.,
                steer: Default::default(),
            })
        })
        .collect::<Result<_, &str>>()?;
    if let Some(c) = schedule.as_deref_mut() {
        super::changes::clock(&mut a, c, &t, left)?;
    } else {
        for i in 1..n {
            a[i].phi = a[i - 1].phi + (a[i - 1].cad + a[i].cad) / (240. * HZ);
        }
        let zero = a[PAD].phi;
        for s in &mut a {
            s.phi = s.phi - zero + 0.12 + if left { 0.5 } else { 0. };
        }
    }
    let phi: Vec<_> = a.iter().map(|s| s.phi).collect();
    for run in [false, true] {
        let weight = |s: &Step| if run { s.run } else { 1. - s.run };
        if !a.iter().any(|s| weight(s) >= 1e-8) {
            continue;
        }
        let modes = table(if run { "run/modes" } else { "walk/modes" });
        let noise: Vec<_> = (0..modes.shape[0])
            .map(|k| rng.series(&phi, 1.27 + 0.33 * (k % 4) as f64, 0.64, 0.33 * k as f64))
            .collect();
        for (i, s) in a.iter_mut().enumerate() {
            let h = harmonics(s.phi);
            let y = mean(s.pace, s.phi, run);
            let w = weight(s);
            for (j, v) in y.into_iter().enumerate() {
                let soft = match j {
                    0..=2 => 0.16,
                    14..=23 | 32..=41 => 0.07,
                    _ => 0.82,
                };
                let mut d = 0.;
                for (k, z) in noise.iter().enumerate() {
                    for l in 0..7 {
                        d += h[if l > 3 { l + 4 } else { l }]
                            * z[i]
                            * modes.at((k * 7 + l) * 50 + j);
                    }
                }
                s.y[j] += w * (v + d * soft * 0.85);
            }
        }
    }
    let original: Vec<_> = a.iter().map(|s| s.y).collect();
    predict(&mut a, &phi, seed);
    if a.iter().any(|s| s.run > 0.) {
        super::running::kinetic(&mut a, &original, &t, seed);
    }
    for s in &mut a {
        s.root += DQuat::from_rotation_y(s.h) * DVec3::new(s.y[0], 0., s.y[1]) * leg();
        s.vertical = mix(s.y[2], s.sprint[2], 0.54 * s.power) * leg();
        s.hip_pitch += (limit(s.sprint[5], 0.155, 0.57, 0.013) - 0.104) * s.power;
        s.bias = -0.008 * s.power;
    }
    if a.iter().any(|s| s.h.abs() > 1e-9) || kind.is_none() {
        super::steering::apply(&mut a);
    }
    if let Some(c) = schedule {
        super::changes::coordinate(&mut a, c, &t, seed)?;
    }
    Ok((a, rng, t))
}
