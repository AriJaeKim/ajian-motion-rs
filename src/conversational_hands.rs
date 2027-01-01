//! Offline cue planning and allocation-free per-frame sampling.
use crate::compose::Side;
use Side::{Left, Right};
use glam::{DQuat, DVec3};
use serde::{Deserialize, Serialize};
pub const SIDES: [Side; 2] = [Left, Right];
macro_rules! options {
 ($name:ident,$first:ident $(,$item:ident)*)=>{
 #[derive(Clone,Copy,Debug,Default,Deserialize,Serialize,PartialEq,Eq)]
 #[serde(rename_all="lowercase")]
 pub enum $name {#[default] $first,$($item),*}
 };
}
options!(
    Form, Auto, Point, Extent, Palm, Handle, Path, Landmark, Beat, Hold
);
options!(
    Purpose, Inform, Quiet, Reason, Ask, Offer, Contrast, Correct, Emphasize, Repair, Confirm,
    Search
);
options!(Locus, Unknown, Left, Right, Center);
options!(Visibility, Unknown, Visible, Hidden);
options!(Knowledge, Unknown, New, Shared, Disputed);
options!(Hand, Auto, Left, Right);
options!(Choice, Quiet, Launch, Blocked, Hold);
options!(Kind, Gesture);
impl Locus {
    fn side(self) -> Option<Side> {
        match self {
            Self::Left => Some(Left),
            Self::Right => Some(Right),
            _ => None,
        }
    }
}
fn unnamed() -> String {
    "-".into()
}
fn half() -> f64 {
    0.5
}
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cue {
    #[serde(default)]
    pub kind: Kind,
    pub at: f64,
    pub duration: f64,
    #[serde(default)]
    pub form: Form,
    #[serde(default)]
    pub purpose: Purpose,
    #[serde(default)]
    pub side: Hand,
    #[serde(default)]
    pub locus: Locus,
    #[serde(default)]
    pub visibility: Visibility,
    #[serde(default)]
    pub knowledge: Knowledge,
    #[serde(default = "unnamed")]
    pub referent: String,
    #[serde(default = "unnamed")]
    pub feature: String,
    #[serde(default = "half")]
    pub range: f64,
    #[serde(default)]
    pub emphasis: f64,
}
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Target {
    pub upper: DVec3,
    pub lower: DVec3,
    pub palm: DVec3,
    pub curl: [f64; 4],
    pub spread: f64,
    pub emphasis: f64,
}
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Sample {
    pub target: Target,
    pub upper: f64,
    pub lower: f64,
    pub wrist: f64,
    pub digits: f64,
    pub stress: f64,
}
#[derive(Debug, Serialize)]
pub struct Decision {
    pub index: usize,
    pub at: f64,
    pub duration: f64,
    pub until: f64,
    pub form: Option<Form>,
    pub locus: Locus,
    pub choice: Choice,
    pub reason: &'static str,
    pub lead: Option<Side>,
    pub extends: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub referent: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub feature: Option<String>,
    pub hands: [Option<Target>; 2],
}
fn resolve(c: &Cue, known: bool) -> (Option<Form>, &'static str) {
    use Purpose::*;
    let located = c.visibility == Visibility::Visible && c.locus != Locus::Unknown;
    match c.purpose {
        Quiet | Confirm => (None, "no new stroke requested"),
        Search => (Some(Form::Hold), "keep an existing reference"),
        _ if c.form == Form::Point && !located => (
            None,
            "a point needs a visible target and an established direction",
        ),
        _ if c.form != Form::Auto => (Some(c.form), "explicit form"),
        Inform
            if c.knowledge == Knowledge::Shared || (known && c.knowledge == Knowledge::Unknown) =>
        {
            (None, "feature already established")
        }
        Correct | Contrast | Repair if located => {
            (Some(Form::Point), "revisit a visible reference")
        }
        Reason if c.locus != Locus::Unknown => (Some(Form::Path), "trace a direction"),
        Emphasize => (Some(Form::Beat), "independent emphasis"),
        _ => (Some(Form::Palm), "present an idea"),
    }
}
pub type Reservation = (Side, f64, f64);
pub fn plan(
    cues: &[Cue],
    reserved: &[Reservation],
    preferred: Side,
) -> Result<Vec<Decision>, &'static str> {
    let mut busy = reserved.to_vec();
    if busy
        .iter()
        .any(|&(_, a, b)| !(a >= 0. && a < b && b.is_finite()))
    {
        return Err("invalid reservation");
    }
    let mut input = cues.to_vec();
    for c in &mut input {
        for s in [&mut c.referent, &mut c.feature] {
            if s.trim().is_empty() || s.chars().count() > 48 {
                return Err("invalid reference");
            }
            *s = s
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .to_lowercase()
                .replace('\u{df}', "ss");
        }
        let end = c.at + c.duration;
        if !(c.at >= 0.
            && c.duration >= 0.86
            && end.is_finite()
            && end > c.at
            && (0.0..=1.).contains(&c.range)
            && (0.0..=1.).contains(&c.emphasis))
        {
            return Err("invalid gesture time or intensity");
        }
    }
    let mut order: Vec<_> = (0..input.len()).collect();
    order.sort_by(|&a, &b| input[a].at.partial_cmp(&input[b].at).unwrap());
    let mut out: Vec<Decision> = Vec::with_capacity(input.len());
    let mut previous = None;
    for index in order {
        let mut c = input[index].clone();
        let mut remembered = None;
        let mut known = false;
        for d in out
            .iter()
            .rev()
            .filter(|d| d.choice == Choice::Launch && d.form != Some(Form::Beat))
        {
            let src = &input[d.index];
            if c.referent != "-" && src.referent == c.referent {
                if remembered.is_none() {
                    remembered = d.lead;
                    if c.locus == Locus::Unknown {
                        c.locus = d.locus;
                    }
                }
                known |= c.feature != "-" && src.feature == c.feature;
            }
        }
        let (form, reason) = resolve(&c, known);
        let at = c.at;
        let until = at + c.duration;
        let mut d = Decision {
            index,
            at,
            duration: c.duration,
            until,
            form,
            locus: c.locus,
            choice: Choice::Quiet,
            reason,
            lead: None,
            extends: None,
            referent: None,
            feature: None,
            hands: [None; 2],
        };
        let available = |s, start| {
            !busy
                .iter()
                .any(|&(side, lo, hi)| s == side && lo < until - 1e-9 && start < hi - 1e-9)
        };
        let requested = match c.side {
            Hand::Left => Some(Left),
            Hand::Right => Some(Right),
            Hand::Auto => None,
        };
        if form == Some(Form::Hold) {
            d.reason = "no matching stroke to extend";
            if let Some(p) = out.iter_mut().rev().find(|p| {
                let src = &input[p.index];
                p.choice == Choice::Launch
                    && p.until + 1e-9 >= at
                    && p.until < until
                    && (c.referent == "-" || src.referent == c.referent)
                    && (c.feature == "-" || src.feature == c.feature)
                    && requested.is_none_or(|s| p.hands[usize::from(s == Right)].is_some())
            }) {
                let sides = SIDES
                    .into_iter()
                    .zip(p.hands)
                    .filter_map(|(s, t)| t.map(|_| s));
                if sides.clone().all(|s| available(s, p.until)) {
                    busy.extend(sides.map(|s| (s, p.until, until)));
                    p.until = until;
                    d.choice = Choice::Hold;
                    d.lead = p.lead;
                    d.extends = Some(p.index);
                    d.reason = "retain the existing hand shape";
                } else {
                    d.choice = Choice::Blocked;
                    d.reason = "hold would cross a reservation";
                }
            }
        } else if let Some(f) = form {
            let two = matches!(f, Form::Extent | Form::Landmark);
            if two && !SIDES.into_iter().all(|s| available(s, at)) {
                d.choice = Choice::Blocked;
                d.reason = "two free hands required";
            } else if let Some(s) = SIDES
                .into_iter()
                .filter(|&s| available(s, at) && requested.is_none_or(|r| s == r))
                .max_by_key(|&s| {
                    [c.locus.side(), remembered, previous, Some(preferred)].map(|v| v == Some(s))
                })
            {
                d.choice = Choice::Launch;
                d.lead = Some(s);
                d.referent = Some(c.referent.clone());
                d.feature = Some(c.feature.clone());
                previous = Some(s);
                for (i, h) in SIDES.into_iter().enumerate() {
                    if two || h == s {
                        busy.push((h, at, until));
                        d.hands[i] = Some(target(&c, f, h, s));
                    }
                }
            } else {
                d.choice = Choice::Blocked;
                d.reason = "requested hand unavailable";
            }
        }
        out.push(d);
    }
    Ok(out)
}
fn target(c: &Cue, f: Form, s: Side, lead: Side) -> Target {
    use Form::*;
    let sign = s.sign() as f64;
    let mut o = sign * c.locus.side().map_or(0., |x| x.sign() as f64);
    let anchor = f == Landmark && s != lead;
    let b = c.range;
    let scale = 0.58
        + 0.28 * b
        + match f {
            Point => 0.08,
            Beat => -0.13,
            _ if anchor => -0.13,
            Handle => -0.06,
            _ => 0.,
        };
    let mut forward = 0.025 + 0.63 * scale * scale;
    let up = -1. + 0.38 * scale * scale;
    let (out, az, pitch, roll, curl, spread): (f64, f64, f64, f64, _, _) = match f {
        Point | Path | Landmark if !anchor => {
            let ray = f == Point;
            let cross = (-o).max(0.);
            forward += 0.18 + 0.15 * cross;
            (
                0.24 + (if ray { 0.16 } else { 0.27 }) * o - 0.08 * cross,
                (0.56 * o - 0.22).atan2(if ray { 0.73 } else { 0.55 }),
                0.02 + 0.16 * b + if f == Landmark { 0.17 } else { 0. },
                if ray { -0.8 } else { -0.31 },
                if ray {
                    [0.02, 0.76, 0.83, 0.86]
                } else {
                    [0.21; 4]
                },
                if ray { 0.025 } else { 0.09 },
            )
        }
        Handle => {
            forward += 0.13;
            (
                0.30 + 0.17 * o,
                -0.40 + 0.43 * o,
                -0.16 + 0.16 * b,
                -0.83,
                [0.80, 0.87, 0.89, 0.85],
                0.015,
            )
        }
        Extent | Landmark => {
            let w = if anchor {
                o = 0.;
                0.20
            } else {
                b
            };
            (
                0.25 + 0.22 * w + 0.09 * o,
                -0.41 + 0.61 * w + 0.22 * o,
                -0.08 + 0.21 * w,
                0.,
                [0.10; 4],
                0.26 + 0.36 * w,
            )
        }
        Palm => {
            let (p, r) = if c.purpose == Purpose::Correct {
                (0.61 + 0.15 * b, -0.83)
            } else {
                (0.04 + 0.17 * b, 0.83 + 0.26 * b)
            };
            (
                0.34 + 0.14 * o,
                -0.28 + 0.43 * o,
                p,
                r,
                [0.07; 4],
                0.36 + 0.34 * b,
            )
        }
        _ => (
            0.405 + 0.28 * scale * scale * b,
            -0.30 + 0.09 * b,
            -0.34 + 0.30 * b,
            0.,
            [0.32; 4],
            0.12 + 0.12 * b,
        ),
    };
    let (a, b) = az.sin_cos();
    let (p, q) = pitch.sin_cos();
    let (y, x) = roll.sin_cos();
    Target {
        upper: DVec3::new(sign * out, up, forward).normalize(),
        lower: DVec3::new(sign * a * q, p, b * q),
        palm: DVec3::new(-sign * (x * b + y * a * p), y * q, x * a - y * b * p),
        curl,
        spread,
        emphasis: if s == lead { c.emphasis } else { 0. },
    }
}
fn ease(t: f64) -> f64 {
    let u = t.clamp(0., 1.);
    u * u * u * (10. + u * (-15. + 6. * u))
}
impl Decision {
    pub fn sample(&self, side: Side, time: f64) -> Option<Sample> {
        if !(self.at < time && time < self.until) {
            return None;
        }
        let mut target = self.hands[usize::from(side == Right)]?;
        let t = time - self.at;
        let d = self.duration;
        let rise = (d * 0.39).min(0.46);
        let fall = (d * 0.42).min(0.52);
        let weight = |lag| ease((t - lag) / rise) * ease((self.until - self.at - t) / (fall + lag));
        let progress = ease((t - 0.64 * rise) / (0.42 * d).min(0.62));
        if self.lead == Some(side) {
            let q = match self.form {
                Some(Form::Beat) => {
                    DQuat::from_rotation_x(0.26 * (progress * std::f64::consts::PI).sin().powi(2))
                }
                Some(Form::Path | Form::Landmark) => DQuat::from_rotation_y(
                    -0.68
                        * self.locus.side().map_or(-side.sign(), Side::sign) as f64
                        * (1. - progress),
                ),
                _ => DQuat::IDENTITY,
            };
            target.palm = q * target.palm;
            target.lower = q * target.lower;
        }
        Some(Sample {
            target,
            upper: weight(0.),
            lower: weight(0.033),
            wrist: weight(0.055),
            digits: weight(0.075),
            stress: ease(t / (0.45 * d).min(0.45))
                * ease((d.min(0.85) - t) / 0.32)
                * target.emphasis,
        })
    }
}
