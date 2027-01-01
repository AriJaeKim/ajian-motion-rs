//! Fitted public stride model.
mod arms;
mod balance;
mod changes;
pub mod course;
pub mod feet;
pub mod inference;
mod noise;
pub mod phase;
mod pose;
mod running;
mod steering;
mod timeline;
mod weights;
use crate::digits::Pose51;
use course::{Frame, Gait};
use timeline::PAD;
fn solve(
    frames: &[Frame],
    kind: Option<Gait>,
    seed: u32,
    left: bool,
    mut schedule: Option<course::Schedule>,
) -> Result<Vec<Pose51>, &'static str> {
    let (mut a, mut rng, t) = timeline::decode(frames, kind, seed, left, schedule.as_mut())?;
    let mut p = pose::render(&mut a, &mut rng, &t, schedule.as_ref())?;
    p.copy_within(PAD..PAD + frames.len(), 0);
    p.truncate(frames.len());
    if p.iter().any(|p| p.forward_kinematics().is_none()) {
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
    solve(
        &course::trajectory(gait, speed, seconds, turn)?,
        Some(gait),
        seed,
        false,
        None,
    )
}
pub fn route(
    levels: &[(f64, f64)],
    turns: &[(f64, f64)],
    sharpness: f64,
    seed: u32,
    left_lead: bool,
) -> Result<Vec<Pose51>, &'static str> {
    let mut c = course::schedule(levels, turns, sharpness)?;
    let frames = std::mem::take(&mut c.frames);
    solve(&frames, None, seed, left_lead, Some(c))
}
