//! Apply planned cues after body reconstruction on the output frame grid.
use crate::{
    Detail,
    JointId::*,
    compose::{EventKind, MotionEvent, Side},
    conversational_hands::{Cue, Decision, SIDES, Sample, plan},
    digits::{BODY_PACKED_INDICES, Pose51, bone, palm, unit},
};
use glam::{DMat3, DQuat as Q, DVec3 as V, EulerRot};

pub fn plan_scene(cues: &[Cue], events: &[MotionEvent]) -> Result<Vec<Decision>, &'static str> {
    let busy: Vec<_> = events
        .iter()
        .filter_map(|e| {
            let side = match e.kind {
                EventKind::Wave { side, .. } | EventKind::Arm { side, .. } => side,
                EventKind::Rotate {
                    joint: LeftShoulder | LeftUpperArm | LeftLowerArm | LeftHand,
                    ..
                } => Side::Left,
                EventKind::Rotate {
                    joint: RightShoulder | RightUpperArm | RightLowerArm | RightHand,
                    ..
                } => Side::Right,
                _ => return None,
            };
            // Recover the scene's decimal timestamps before adding them. Widening
            // binary f32 values directly can move an endpoint past an adjacent cue.
            let decimal = |v: f32| v.to_string().parse::<f64>().unwrap_or(f64::NAN);
            let at = decimal(e.at);
            Some((side, at, at + decimal(e.duration)))
        })
        .collect();
    plan(cues, &busy, Side::Right)
}
fn turn(x: f64, y: f64, z: f64) -> Q {
    Q::from_euler(
        EulerRot::YZX,
        y.to_radians(),
        z.to_radians(),
        x.to_radians(),
    )
}
fn basis(z: V, h: V) -> Q {
    let z = z.normalize();
    let y = (h - z * h.dot(z)).normalize();
    Q::from_mat3(&DMat3::from_cols(y.cross(z), y, z)).normalize()
}
fn blend(a: Q, b: Q, w: f64) -> Q {
    let mut d = a.inverse() * b;
    if d.w < 0. {
        d = -d;
    }
    (a * Q::from_scaled_axis(d.to_scaled_axis() * w)).normalize()
}
fn apply_hand(p: &mut Pose51, world: &[Q; 51], side: Side, s: Sample, detail: Detail) {
    let w = palm(side);
    let sign = side.sign() as f64;
    let t = s.target;
    let fingers: V = [1, 4, 7, 10].into_iter().map(|k| bone(w + k).1).sum();
    let inward = sign * fingers.cross(bone(w + 1).1 - bone(w + 10).1);
    let axis = basis(t.lower, t.palm);
    let fore = axis * basis(bone(w).1, inward).inverse();
    let hand = axis * basis(fingers, inward).inverse();
    let upper = world[w - 2];
    let aim = Q::from_rotation_arc((upper * bone(w - 1).1).normalize(), t.upper) * upper;
    let u = blend(upper, aim, s.upper);
    let l = blend(world[w - 1], fore, s.lower);
    let q = &mut p.rotations;
    q[w - 2] = world[w - 3].inverse() * u;
    q[w - 1] = u.inverse() * l;
    q[w] = blend(unit(q[w]).unwrap(), fore.inverse() * hand, s.wrist);
    if !detail.includes_digits() {
        return;
    }
    for (i, c) in t.curl.into_iter().enumerate() {
        let fan = (i as f64 - 1.5) * 5. * t.spread;
        for (k, a) in [36., 76., 42.].into_iter().enumerate() {
            let j = w + 1 + i * 3 + k;
            q[j] = blend(
                unit(q[j]).unwrap(),
                turn(
                    if k == 0 { fan } else { 0. },
                    0.,
                    -sign * a * c * (1. + 0.12 * s.stress),
                ),
                s.digits,
            );
        }
    }
    let grip = t.curl.iter().sum::<f64>() / 4.;
    for (k, a) in [12. + 22. * grip, 6. + 18. * grip, 5. + 14. * grip]
        .into_iter()
        .enumerate()
    {
        let j = w + 13 + k;
        q[j] = blend(
            unit(q[j]).unwrap(),
            turn(
                if k == 0 { 12. - 8. * grip } else { 0. },
                -sign * a,
                -sign * grip * 12.,
            ),
            s.digits,
        );
    }
}
/// Returns a bit mask of touched packed joints (`Detail::Full`).
pub fn apply(p: &mut Pose51, time: f64, plan: &[Decision]) -> Result<u64, &'static str> {
    apply_with_detail(p, time, plan, Detail::Full)
}

/// Applies planned conversational hand cues with LOD [`Detail`] selection, returning a bit
/// mask of touched packed joints.
///
/// Under [`Detail::Body`], only `UpperArm`, `LowerArm`, and `Hand` are solved (bitmask
/// `0b111 << (palm(side) - 2)`), skipping all 15 finger/thumb joints per active hand.
pub fn apply_with_detail(
    p: &mut Pose51,
    time: f64,
    plan: &[Decision],
    detail: Detail,
) -> Result<u64, &'static str> {
    if !time.is_finite() {
        return Err("invalid time");
    }
    let world = p
        .forward_kinematics_with_detail(detail)
        .ok_or("invalid pose")?;
    let mut touched = 0;
    let hand_mask: u64 = if detail.includes_digits() {
        (1 << 18) - 1
    } else {
        0b111
    };
    for d in plan {
        for side in SIDES {
            if let Some(s) = d.sample(side, time) {
                apply_hand(p, world.rotations(), side, s, detail);
                touched |= hand_mask << (palm(side) - 2);
            }
        }
    }
    Ok(touched)
}

/// Validate before committing so an excessive turn leaves the clip intact (`Detail::Full`).
pub fn overlay(poses: &mut [Pose51], seconds: f64, plan: &[Decision]) -> Result<(), &'static str> {
    overlay_with_detail(poses, seconds, plan, Detail::Full)
}

/// Validate before committing so an excessive turn leaves the clip intact, evaluating at
/// the requested [`Detail`] tier.
pub fn overlay_with_detail(
    poses: &mut [Pose51],
    seconds: f64,
    plan: &[Decision],
    detail: Detail,
) -> Result<(), &'static str> {
    if poses.len() < 2 || !seconds.is_finite() || seconds <= 0. {
        return Err("invalid clip");
    }
    let dt = seconds / (poses.len() - 1) as f64;
    let mut previous: Option<(Pose51, u64)> = None;
    let mut active = false;
    for (i, src) in poses.iter().enumerate() {
        let mut p = *src;
        let mask = apply_with_detail(&mut p, i as f64 * dt, plan, detail)?;
        active |= mask != 0;
        if let Some((prev, bits)) = previous {
            for (j, q) in p.rotations.iter().enumerate() {
                if (bits | mask) & (1 << j) != 0
                    && unit(*q)
                        .ok_or("invalid pose")?
                        .dot(unit(prev.rotations[j]).ok_or("invalid pose")?)
                        .abs()
                        < 15f64.to_radians().cos()
                {
                    return Err("joint turns too quickly, lengthen affected event");
                }
            }
        }
        previous = Some((p, mask));
    }
    if active {
        let mut last = [Q::IDENTITY; 51];
        for (i, p) in poses.iter_mut().enumerate() {
            apply_with_detail(p, i as f64 * dt, plan, detail)?;
            match detail {
                Detail::Full => {
                    for (q, l) in p.rotations.iter_mut().zip(&mut last) {
                        if i > 0 && q.dot(*l) < 0. {
                            *q = -*q;
                        }
                        *l = *q;
                    }
                }
                Detail::Body => {
                    for &j in &BODY_PACKED_INDICES {
                        let q = &mut p.rotations[j];
                        let l = &mut last[j];
                        if i > 0 && q.dot(*l) < 0. {
                            *q = -*q;
                        }
                        *l = *q;
                    }
                }
            }
        }
    }
    Ok(())
}
