//! Command profiles, learned speed ramps and integrated path at 60 Hz.
use super::{
    phase::{ease, mix, pchip},
    weights::table,
};
use glam::DVec3;
use serde::{Deserialize, Serialize};
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Gait {
    Walk,
    Run,
    Sprint,
}
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct Frame {
    pub speed: f64,
    pub heading: f64,
    pub path: DVec3,
    pub distance: f64,
}
pub const HZ: f64 = 60.;
pub fn trajectory(
    gait: Gait,
    speed: f64,
    seconds: f64,
    turn: f64,
) -> Result<Vec<Frame>, &'static str> {
    let range = match gait {
        Gait::Walk => 0.85..=1.48,
        Gait::Run => 1.92..=4.05,
        Gait::Sprint => 4.1..=6.2,
    };
    if !range.contains(&speed) || !(1.5..=9.).contains(&seconds) || !(-180.0..=180.).contains(&turn)
    {
        return Err("invalid stride request");
    }
    let ramp = (seconds * 0.39).min(1.15);
    let v = [
        (0., (speed * 0.75).min(3.58)),
        (ramp, speed),
        (seconds, speed),
    ];
    let lead = ((1. - turn.to_radians().abs() * 1.61 * (speed / 8.75).max(1. / 2.8) / seconds)
        * 0.5)
        .clamp(0.035, 0.22);
    let h = [
        (0., 0.),
        (lead * seconds, 0.),
        ((1. - lead) * seconds, turn),
        (seconds, turn),
    ];
    let mut frames: Vec<_> = (0..=(seconds * HZ).round_ties_even() as usize)
        .map(|i| {
            let t = i as f64 / HZ;
            Frame {
                speed: if gait == Gait::Sprint {
                    pchip(3, |j| v[j], t)
                } else {
                    speed
                },
                heading: pchip(4, |j| h[j], t).to_radians(),
                ..Frame::default()
            }
        })
        .collect();
    integrate(&mut frames)?;
    Ok(frames)
}
fn integrate(f: &mut [Frame]) -> Result<(), &'static str> {
    let velocity = |x: Frame| DVec3::new(x.heading.sin(), 0., x.heading.cos()) * x.speed;
    for i in 0..f.len() {
        let a = i.saturating_sub(1);
        let b = (i + 1).min(f.len() - 1);
        let rate = (f[b].heading - f[a].heading).abs() * HZ / (b - a) as f64;
        if !rate.is_finite()
            || !f[i].heading.is_finite()
            || !f[i].speed.is_finite()
            || rate > 3.13
            || rate * f[i].speed > 9.3
        {
            return Err("turn too sharp");
        }
        if i > 0 {
            f[i].path = f[a].path + (velocity(f[i]) + velocity(f[a])) / (2. * HZ);
            f[i].distance = f[a].distance + (f[i].speed + f[a].speed) / (2. * HZ);
        }
    }
    Ok(())
}
pub(super) fn smooth(i: usize, n: usize, sigma: f64, sample: impl Fn(usize) -> f64) -> f64 {
    let r = (4. * sigma).round() as isize;
    let mut sum = 0.;
    let mut norm = 0.;
    for j in -r..=r {
        let w = (-0.5 * (j as f64 / sigma).powi(2)).exp();
        sum += w * sample(i.saturating_add_signed(j).min(n - 1));
        norm += w;
    }
    sum / norm
}
pub(super) struct Ramp {
    pub lo: f64,
    pub hi: f64,
    pub lag: f64,
    pub index: f64,
    pub time: f64,
    pub sign: f64,
    pub event: bool,
    pub pulse: [[f64; 8]; 69],
    pub start: f64,
    pub delta: f64,
    pub duration: f64,
    pub drive: f64,
}
impl Ramp {
    fn new(start: f64, from: f64, to: f64, sharp: f64) -> Self {
        let lo = from.min(to);
        let hi = from.max(to);
        let down = usize::from(to < from);
        let (i, u) = table("transition/speed").bracket(hi);
        let (j, v) = table("transition/low").bracket(lo);
        let fetch = |key, width, k| {
            let data = table(key);
            let row = |a: usize| {
                let off = ((down * 5 + a) * 3 + j) * width + k;
                mix(data.at(off), data.at(off + width), v)
            };
            mix(row(i), row(i + 1), u)
        };
        let drive = ease(hi, 1.29, 2.54);
        let length = (1.23 - 0.38 * sharp) * (0.65 + 0.35 * ease((hi - lo) / hi, 0.02, 0.59));
        Self {
            start,
            delta: to - from,
            duration: mix(0.60, fetch("transition/timing", 2, 0), drive) * length,
            drive,
            lo,
            hi,
            lag: fetch("transition/timing", 2, 1),
            index: 0.,
            time: 0.,
            sign: 1.,
            event: lo == 0.,
            pulse: std::array::from_fn(|k| {
                std::array::from_fn(|l| fetch("transition/pulse", 69 * 8, k * 8 + l))
            }),
        }
    }
    fn offset(&self, t: f64) -> f64 {
        let x = (t - self.start) / self.duration - 1.;
        if x <= -1. {
            return 0.;
        }
        if x >= 1. {
            return self.delta;
        }
        let (i, u) = table("transition/time").bracket(x);
        let mut ramp = mix(
            ease(self.delta.signum() * x, -0.84, 0.84),
            mix(self.pulse[i][0], self.pulse[i + 1][0], u),
            self.drive,
        );
        if self.delta < 0. {
            ramp = 1. - ramp;
        }
        let full = (x + 1.) * 0.5;
        self.delta * (ramp * ease(full, 0., 0.112) + (1. - ramp) * ease(full, 0.89, 1.))
    }
}
pub(super) fn schedule(
    levels: &[(f64, f64)],
    turns: &[(f64, f64)],
    sharp: f64,
) -> Result<Schedule, &'static str> {
    if !(2..=16).contains(&levels.len())
        || turns.len() == 1
        || turns.len() > 24
        || !(0.0..=1.).contains(&sharp)
    {
        return Err("invalid route");
    }
    for (i, &(x, h)) in turns.iter().enumerate() {
        if !(0.0..=1.).contains(&x) || !(-720.0..=720.).contains(&h) {
            return Err("invalid headings");
        }
        if i > 0 {
            let (prev, angle) = turns[i - 1];
            let dt = x - prev;
            if dt < f64::MIN_POSITIVE || !((h - angle) / dt).is_finite() {
                return Err("invalid heading interval");
            }
        }
    }
    let mut ramps = Vec::new();
    let mut stops = Vec::new();
    let mut nodes = Vec::new();
    let mut now = 0.;
    for (i, &(v, dt)) in levels.iter().enumerate() {
        if !(v == 0. || (0.8..=6.2).contains(&v)) || !(0.0..=24.).contains(&dt) {
            return Err("invalid speed level");
        }
        if i > 0 {
            let last = levels[i - 1].0;
            if (last - v).abs() <= 0.026 {
                return Err("combine adjacent levels");
            }
            let ramp = Ramp::new(now, last, v, sharp);
            now += 2. * ramp.duration;
            ramps.push(ramp);
        }
        if v == 0. {
            stops.push(Stop {
                before: i.checked_sub(1),
                after: (i + 1 < levels.len()).then_some(i),
                at: now + dt * 0.5,
                ..Default::default()
            });
        }
        let power = 0.98 * ease(v, 4.20, 5.34);
        if nodes.last().is_none_or(|p: &(f64, f64)| now - p.0 > 0.0001) {
            nodes.push((now, power));
        }
        if dt > 0.0001 {
            nodes.push((now + dt, power));
        }
        now += dt;
    }
    if !(1.5..=30.).contains(&now) {
        return Err("invalid route duration");
    }
    let n = (now * HZ).round_ties_even() as usize + 1;
    let values: Vec<_> = (0..n + 256)
        .map(|i| {
            levels[0].0
                + ramps
                    .iter()
                    .map(|r| r.offset((i as f64 - 128.) / HZ))
                    .sum::<f64>()
        })
        .collect();
    let mut f: Vec<_> = (0..n + 240)
        .map(|i| Frame {
            speed: smooth(i + 8, values.len(), 0.027 * HZ, |k| values[k]).max(0.),
            ..Frame::default()
        })
        .collect();
    integrate(&mut f)?;
    if !turns.is_empty() {
        let origin = f[120].distance;
        let length = (f[n + 119].distance - origin).max(0.001);
        for frame in &mut f {
            frame.heading = pchip(
                turns.len(),
                |i| turns[i],
                (frame.distance - origin) / length,
            )
            .to_radians();
        }
        integrate(&mut f)?;
    }
    let origin = f[120];
    for frame in &mut f {
        frame.path -= origin.path;
        frame.distance -= origin.distance;
    }
    Ok(Schedule {
        frames: f[120..n + 120].to_vec(),
        padded: f,
        ramps,
        stops,
        nodes,
        sharp,
    })
}
pub fn route(
    levels: &[(f64, f64)],
    turns: &[(f64, f64)],
    sharp: f64,
) -> Result<Vec<Frame>, &'static str> {
    Ok(schedule(levels, turns, sharp)?.frames)
}
#[derive(Default)]
pub(super) struct Stop {
    pub before: Option<usize>,
    pub after: Option<usize>,
    pub at: f64,
    pub pos: DVec3,
    pub h: f64,
    pub sign: f64,
    pub width: f64,
    pub bias: f64,
    pub warm: f64,
    pub redirect: f64,
}
pub(super) struct Schedule {
    pub frames: Vec<Frame>,
    pub padded: Vec<Frame>,
    pub ramps: Vec<Ramp>,
    pub stops: Vec<Stop>,
    pub nodes: Vec<(f64, f64)>,
    pub sharp: f64,
}
