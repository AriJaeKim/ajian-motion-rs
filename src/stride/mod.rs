//! Fitted public stride model.
//!
//! All `*_with_detail` entry points support [`Detail::Body`] to skip 30-joint finger articulation
//! (leaving digit joints at `DQuat::IDENTITY`) while preserving bit-for-bit identical rotations on
//! all 21 body joints in [`crate::digits::BODY_PACKED_INDICES`]. On walk, run, and non-sprint
//! routes, `root_pos` is also bit-for-bit identical; on sprint segments (`power > 0`),
//! `balance::flight` passes the FK pose to [`crate::check::support`], which includes finger mass in
//! whole-body center-of-mass estimation, so sprint root height under [`Detail::Body`] differs from
//! [`Detail::Full`] by `< 1 mm`.
mod arms;
mod balance;
mod changes;
pub mod course;
pub mod cycle;
pub mod feet;
pub mod inference;
mod noise;
pub mod phase;
mod pose;
mod running;
mod steering;
mod timeline;
mod weights;

pub use cycle::{Cycle, CycleRootMode, CycleSpec, cycle, cycle_spec, cycle_with_detail};

use crate::digits::Pose51;
use crate::types::Detail;
use course::{Frame, Gait};
use timeline::PAD;

fn solve(
    frames: &[Frame],
    kind: Option<Gait>,
    seed: u32,
    left: bool,
    mut schedule: Option<course::Schedule>,
    detail: Detail,
) -> Result<Vec<Pose51>, &'static str> {
    let (mut a, mut rng, t) = timeline::decode(frames, kind, seed, left, schedule.as_mut())?;
    let mut p = pose::render(&mut a, &mut rng, &t, schedule.as_ref(), detail)?;
    p.copy_within(PAD..PAD + frames.len(), 0);
    p.truncate(frames.len());
    if p.iter()
        .any(|p| p.forward_kinematics_with_detail(detail).is_none())
    {
        return Err("non-finite stride output");
    }
    Ok(p)
}

pub fn generate(
    gait: Gait,
    speed: f64,
    seconds: f64,
    turn: f64,
    seed: u32,
) -> Result<Vec<Pose51>, &'static str> {
    generate_with_detail(gait, speed, seconds, turn, seed, Detail::Full)
}

/// Generates a fitted stride clip at explicit [`Detail`].
///
/// Under [`Detail::Body`], finger articulation is skipped (`DQuat::IDENTITY`) while all 21 body
/// joints match [`Detail::Full`] bit-for-bit. Sprint `root_pos.y` differs by `< 1 mm` because
/// `balance::flight` queries [`crate::check::support`], which reads finger center of mass.
pub fn generate_with_detail(
    gait: Gait,
    speed: f64,
    seconds: f64,
    turn: f64,
    seed: u32,
    detail: Detail,
) -> Result<Vec<Pose51>, &'static str> {
    solve(
        &course::trajectory(gait, speed, seconds, turn)?,
        Some(gait),
        seed,
        false,
        None,
        detail,
    )
}

pub fn route(
    levels: &[(f64, f64)],
    turns: &[(f64, f64)],
    sharpness: f64,
    seed: u32,
    left_lead: bool,
) -> Result<Vec<Pose51>, &'static str> {
    route_with_detail(levels, turns, sharpness, seed, left_lead, Detail::Full)
}

/// Generates a multi-segment speed/turn route at explicit [`Detail`].
///
/// Under [`Detail::Body`], finger articulation is skipped (`DQuat::IDENTITY`) while all 21 body
/// joints match [`Detail::Full`] bit-for-bit. On sprint segments, `root_pos.y` differs by `< 1 mm`
/// because `balance::flight` queries [`crate::check::support`], which reads finger center of mass.
pub fn route_with_detail(
    levels: &[(f64, f64)],
    turns: &[(f64, f64)],
    sharpness: f64,
    seed: u32,
    left_lead: bool,
    detail: Detail,
) -> Result<Vec<Pose51>, &'static str> {
    let mut c = course::schedule(levels, turns, sharpness)?;
    let frames = std::mem::take(&mut c.frames);
    solve(&frames, None, seed, left_lead, Some(c), detail)
}
