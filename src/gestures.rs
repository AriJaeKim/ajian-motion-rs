//! Zero-allocation coordinated full-body procedural gesture evaluator.
//!
//! Ported from Ajian Motion's MIT procedural posture and envelope architecture
//! (+X actor right, +Y up, +Z forward, metres). Every gesture uses C2-smooth
//! quintic ease-in/ease-out envelopes, coordinated pelvis/spine/chest/head/
//! shoulder/arm/leg channels, analytical 2-bone leg IK for grounded stances,
//! and exact zero-weight neutral endpoints at `t = 0` and `t = duration`.

use crate::rig::RestRig;
use crate::types::{JointId, Pose};
use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::f32::consts::TAU;

/// Standing neutral pelvis height in metres, aligned with [`RestRig::DEFAULT_HIPS_Y_M`] (`0.910 m`).
pub const NEUTRAL_HIP_HEIGHT_M: f32 = RestRig::DEFAULT_HIPS_Y_M;

/// Rest ankle height above ground in metres (flat-footed stance).
const REST_SOLE_Y_M: f32 = 0.075;

/// Hip-to-upper-leg lateral & forward offsets in metres (from portable neutral rig).
const HIP_TO_LEG_X_M: f32 = 0.078;
const HIP_TO_LEG_Z_M: f32 = 0.010;

/// Rest thigh and shin vectors (for +1 right side; X is mirrored by side sign).
const REST_THIGH_RIGHT: Vec3 = Vec3::new(0.007, -0.415, 0.028);
const REST_SHIN_RIGHT: Vec3 = Vec3::new(0.005, -0.420, -0.038);

/// Standing ankle lateral & staggered offsets in metres.
const PLANTED_FOOT_X_M: f32 = 0.091;
const PLANTED_FOOT_Z_M: f32 = 0.012;

/// Built-in coordinated full-body gesture vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GestureKind {
    Wave,
    Bow,
    Offer,
    Squat,
    Cheer,
    WorkStance,
}

impl GestureKind {
    /// All supported gesture variants in canonical order.
    pub const ALL: [GestureKind; 6] = [
        Self::Wave,
        Self::Bow,
        Self::Offer,
        Self::Squat,
        Self::Cheer,
        Self::WorkStance,
    ];
}

/// Result of sampling a gesture at a single instant.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GestureSample {
    /// Full-body local-space humanoid pose centered on [`NEUTRAL_HIP_HEIGHT_M`].
    pub pose: Pose,
    /// Smooth C2 envelope weight in `[0.0, 1.0]`; strictly `0.0` at `t <= 0` and `t >= duration`.
    pub weight: f32,
}

/// Returns the standing neutral pose with identity joint rotations.
#[inline]
pub fn neutral_pose() -> Pose {
    Pose {
        root_pos: Vec3::new(0.0, NEUTRAL_HIP_HEIGHT_M, 0.0),
        rotations: [Quat::IDENTITY; JointId::COUNT],
    }
}

/// C2-continuous quintic smootherstep mapping `t` in `[a, b]` to `[0.0, 1.0]`.
#[inline]
pub(crate) fn smootherstep(t: f32, a: f32, b: f32) -> f32 {
    let span = b - a;
    if span.abs() < 1e-12 {
        return if t >= b { 1.0 } else { 0.0 };
    }
    let u = ((t - a) / span).clamp(0.0, 1.0);
    u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
}

/// Smooth rise-hold-fall gate in `[0.0, 1.0]` over normalized `u in [0, 1]`.
#[inline]
fn envelope(u: f32, ease_in: f32, ease_out: f32) -> f32 {
    if u <= 0.0 || u >= 1.0 {
        return 0.0;
    }
    let rise = smootherstep(u, 0.0, ease_in);
    let fall = smootherstep(u, 1.0 - ease_out, 1.0);
    (rise - fall).clamp(0.0, 1.0)
}

/// World-space orientation using Ajian Motion's YXZ Euler convention in degrees:
/// `R_y(yaw) * R_x(pitch) * R_z(roll)`.
#[inline]
pub(crate) fn orient_deg(pitch_x: f32, yaw_y: f32, roll_z: f32) -> Quat {
    (Quat::from_rotation_y(yaw_y.to_radians())
        * Quat::from_rotation_x(pitch_x.to_radians())
        * Quat::from_rotation_z(roll_z.to_radians()))
    .normalize()
}

/// Converts world-space joint orientations into parent-relative local rotations.
#[inline]
pub(crate) fn world_to_local(world: &[Quat; JointId::COUNT]) -> [Quat; JointId::COUNT] {
    let mut local = [Quat::IDENTITY; JointId::COUNT];
    for joint in JointId::ALL {
        let idx = joint as usize;
        local[idx] = match joint.parent() {
            None => world[idx].normalize(),
            Some(parent) => (world[parent as usize].conjugate() * world[idx]).normalize(),
        };
    }
    local
}

/// Analytical 2-bone leg IK in world space (hip -> knee -> ankle), blended smoothly
/// with rest orientation by `blend_w` so endpoints remain exact `Quat::IDENTITY`.
#[inline]
fn solve_grounded_leg(
    world: &mut [Quat; JointId::COUNT],
    root_pos: Vec3,
    side_sign: f32,
    ankle_target: Vec3,
    knee_out_bias: f32,
    blend_w: f32,
) {
    let (upper_id, lower_id, foot_id, toe_id) = if side_sign < 0.0 {
        (
            JointId::LeftUpperLeg,
            JointId::LeftLowerLeg,
            JointId::LeftFoot,
            JointId::LeftToe,
        )
    } else {
        (
            JointId::RightUpperLeg,
            JointId::RightLowerLeg,
            JointId::RightFoot,
            JointId::RightToe,
        )
    };

    if blend_w <= 0.0 {
        world[upper_id as usize] = Quat::IDENTITY;
        world[lower_id as usize] = Quat::IDENTITY;
        world[foot_id as usize] = Quat::IDENTITY;
        world[toe_id as usize] = Quat::IDENTITY;
        return;
    }

    let hip_offset = Vec3::new(side_sign * HIP_TO_LEG_X_M, 0.0, HIP_TO_LEG_Z_M);
    let hip_world = root_pos + world[JointId::Hips as usize] * hip_offset;

    let rest_thigh = Vec3::new(
        side_sign * REST_THIGH_RIGHT.x,
        REST_THIGH_RIGHT.y,
        REST_THIGH_RIGHT.z,
    );
    let rest_shin = Vec3::new(
        side_sign * REST_SHIN_RIGHT.x,
        REST_SHIN_RIGHT.y,
        REST_SHIN_RIGHT.z,
    );
    let a = rest_thigh.length();
    let b = rest_shin.length();

    let delta = ankle_target - hip_world;
    let raw_len = delta.length().max(1e-5);
    let max_reach = a + b - 0.0014;
    let min_reach = (a - b).abs() + 0.002;
    let len = raw_len.clamp(min_reach, max_reach);
    let dir = delta / raw_len;

    let pole_hint = Vec3::new(side_sign * (0.145 + knee_out_bias), 0.05, 1.0);
    let mut pole = pole_hint - dir * pole_hint.dot(dir);
    if pole.length_squared() < 1e-8 {
        pole = Vec3::Z - dir * dir.z;
    }
    let pole = pole.normalize_or_zero();

    let dy = (a * a - b * b + len * len) / (2.0 * len);
    let h = (a * a - dy * dy).max(0.0).sqrt();
    let knee_pos = hip_world + dir * dy + pole * h;
    let clamped_ankle = hip_world + dir * len;

    let thigh_dir = (knee_pos - hip_world).normalize_or_zero();
    let shin_dir = (clamped_ankle - knee_pos).normalize_or_zero();

    let q_upper = Quat::from_rotation_arc(rest_thigh.normalize(), thigh_dir);
    let q_lower = Quat::from_rotation_arc(rest_shin.normalize(), shin_dir);

    world[upper_id as usize] = Quat::IDENTITY.slerp(q_upper, blend_w).normalize();
    world[lower_id as usize] = Quat::IDENTITY.slerp(q_lower, blend_w).normalize();
    world[foot_id as usize] = Quat::IDENTITY;
    world[toe_id as usize] = Quat::IDENTITY;
}

/// Evaluates a coordinated full-body procedural gesture at `t_s` within `[0, duration_s]`.
///
/// This function is strictly zero-allocation. Outside `(0, duration_s)` or for
/// non-positive/non-finite durations, it returns the neutral standing pose with
/// `weight == 0.0`.
pub fn evaluate_gesture(kind: GestureKind, t_s: f32, duration_s: f32) -> GestureSample {
    if !t_s.is_finite()
        || !duration_s.is_finite()
        || duration_s <= 0.0
        || t_s <= 0.0
        || t_s >= duration_s
    {
        return GestureSample {
            pose: neutral_pose(),
            weight: 0.0,
        };
    }

    let u = (t_s / duration_s).clamp(0.0, 1.0);
    let mut world = [Quat::IDENTITY; JointId::COUNT];
    let mut root_pos = Vec3::new(0.0, NEUTRAL_HIP_HEIGHT_M, 0.0);
    let mut knee_out_bias = 0.0_f32;
    let weight: f32;

    match kind {
        GestureKind::Wave => {
            let w = envelope(u, 0.22, 0.24);
            let inner = envelope(u, 0.28, 0.28);
            let cycle_phase = (u - 0.18) / 0.64;
            let osc = (TAU * 2.0 * cycle_phase).sin() * inner;
            let osc_lag = (TAU * (2.0 * cycle_phase - 0.075)).sin() * inner;
            weight = w;

            // Pelvis shifts subtly right into the waving side.
            root_pos.x += 0.028 * w;
            root_pos.y -= 0.008 * w;
            root_pos.z += 0.005 * w;

            let hips = orient_deg(1.2 * w, -3.5 * w, -3.5 * w);
            let upper_chest = orient_deg(-2.0 * w, 5.5 * w, 4.5 * w);
            let head = orient_deg(2.8 * w + 1.5 * osc, -4.0 * w, 5.2 * w);

            set_spine_chain(&mut world, hips, upper_chest, head);

            // Right waving arm: shoulder elevates/protracts, elbow raised, forearm waves.
            world[JointId::RightShoulder as usize] =
                upper_chest * orient_deg(0.0, -6.0 * w, 10.0 * w);
            world[JointId::RightUpperArm as usize] =
                orient_deg(-30.0 * w, -12.0 * w, (104.0 + 4.5 * osc) * w);
            world[JointId::RightLowerArm as usize] =
                orient_deg(-18.0 * w, -8.0 * w, (148.0 + 13.0 * osc) * w);
            world[JointId::RightHand as usize] =
                orient_deg(-12.0 * w, -5.0 * w, (154.0 + 19.0 * osc_lag) * w);

            // Left off-hand: relaxed counter-balance.
            world[JointId::LeftShoulder as usize] =
                upper_chest * orient_deg(0.0, 2.0 * w, -2.5 * w);
            world[JointId::LeftUpperArm as usize] = orient_deg(4.0 * w, 5.0 * w, -6.5 * w);
            world[JointId::LeftLowerArm as usize] = orient_deg(-14.0 * w, 6.0 * w, -8.0 * w);
            world[JointId::LeftHand as usize] = orient_deg(-10.0 * w, 6.0 * w, -7.0 * w);
        }

        GestureKind::Bow => {
            let w = envelope(u, 0.34, 0.38);
            weight = w;
            knee_out_bias = 0.03 * w;

            // Shift pelvis slightly back to keep center of mass balanced over midfoot.
            root_pos.y -= 0.028 * w;
            root_pos.z -= 0.056 * w;

            let hips = orient_deg(14.0 * w, 0.0, 0.0);
            let upper_chest = orient_deg(38.0 * w, 0.0, 0.0);
            let head = orient_deg(46.0 * w, 0.0, 0.0);

            set_spine_chain(&mut world, hips, upper_chest, head);

            // Both arms stay politely close to sides / front thighs.
            for (s, sh, ua, la, ha) in ARM_CHAINS {
                world[sh as usize] = upper_chest * orient_deg(4.0 * w, -s * 5.0 * w, s * 2.0 * w);
                world[ua as usize] = orient_deg(-8.0 * w, -s * 6.0 * w, -s * 4.0 * w);
                world[la as usize] = orient_deg(-18.0 * w, -s * 10.0 * w, -s * 5.0 * w);
                world[ha as usize] = orient_deg(-14.0 * w, -s * 8.0 * w, -s * 4.0 * w);
            }
        }

        GestureKind::Offer => {
            let w = envelope(u, 0.26, 0.28);
            weight = w;
            knee_out_bias = 0.02 * w;

            // Gentle forward weight transfer toward recipient.
            root_pos.y -= 0.018 * w;
            root_pos.z += 0.032 * w;

            let hips = orient_deg(4.5 * w, 0.0, 0.0);
            let upper_chest = orient_deg(12.5 * w, 0.0, 0.0);
            let head = orient_deg(15.0 * w, 0.0, 0.0);

            set_spine_chain(&mut world, hips, upper_chest, head);

            // Both shoulders protract and forearms extend forward presenting an item.
            for (s, sh, ua, la, ha) in ARM_CHAINS {
                world[sh as usize] = upper_chest * orient_deg(0.0, -s * 8.5 * w, s * 3.0 * w);
                world[ua as usize] = orient_deg(-42.0 * w, -s * 10.0 * w, -s * 4.5 * w);
                world[la as usize] = orient_deg(-84.0 * w, -s * 18.0 * w, -s * 8.0 * w);
                world[ha as usize] = orient_deg(-88.0 * w, -s * 14.0 * w, -s * 6.0 * w);
            }
        }

        GestureKind::Squat => {
            let w = envelope(u, 0.35, 0.38);
            weight = w;
            let depth = 0.28 * w;
            knee_out_bias = 0.41 * depth;

            // Deep hip drop and rearward counter-shift.
            root_pos.y -= depth;
            root_pos.z -= 0.27 * depth;

            let hips = orient_deg(43.0 * depth, 0.0, 0.0);
            let upper_chest = orient_deg(72.0 * depth, 0.0, 0.0);
            let head = orient_deg(22.0 * depth, 0.0, 0.0);

            set_spine_chain(&mut world, hips, upper_chest, head);

            // Arms swing forward for sagittal balance.
            for (s, sh, ua, la, ha) in ARM_CHAINS {
                world[sh as usize] = upper_chest * orient_deg(0.0, -s * 6.0 * w, s * 4.0 * w);
                world[ua as usize] = orient_deg(-58.0 * w, -s * 8.0 * w, s * 10.0 * w);
                world[la as usize] = orient_deg(-82.0 * w, -s * 12.0 * w, s * 5.0 * w);
                world[ha as usize] = orient_deg(-78.0 * w, -s * 10.0 * w, s * 4.0 * w);
            }
        }

        GestureKind::Cheer => {
            let w = envelope(u, 0.22, 0.26);
            let inner = envelope(u, 0.26, 0.28);
            let dip = (smootherstep(u, 0.0, 0.14) - smootherstep(u, 0.14, 0.28)).max(0.0);
            let bounce = (0.5 + 0.5 * (TAU * 2.0 * u).sin()) * inner;
            let sway = (TAU * 1.5 * u).sin() * inner;
            weight = w;
            knee_out_bias = 0.04 * dip;

            // Small anticipation dip followed by buoyant lift (clamped to leg reach).
            root_pos.y += (-0.032 * dip + 0.004 * w + 0.004 * bounce).clamp(-0.05, 0.006);
            root_pos.z += 0.012 * w;
            root_pos.x += 0.010 * sway;

            let hips = orient_deg(4.0 * dip - 3.5 * w, 2.0 * sway, -2.0 * sway);
            let upper_chest = orient_deg(5.0 * dip - 11.0 * w, -2.5 * sway, 3.0 * sway);
            let head = orient_deg(-14.0 * w - 2.0 * bounce, 0.0, 2.5 * sway);

            set_spine_chain(&mut world, hips, upper_chest, head);

            // Both arms raised high in a celebratory V with energetic pump.
            for (s, sh, ua, la, ha) in ARM_CHAINS {
                world[sh as usize] = upper_chest * orient_deg(0.0, -s * 4.0 * w, s * 14.0 * w);
                world[ua as usize] =
                    orient_deg(-22.0 * w, -s * 10.0 * w, s * (134.0 + 6.0 * bounce) * w);
                world[la as usize] =
                    orient_deg(-14.0 * w, -s * 6.0 * w, s * (154.0 + 8.0 * bounce) * w);
                world[ha as usize] =
                    orient_deg(-10.0 * w, -s * 4.0 * w, s * (158.0 + 10.0 * bounce) * w);
            }
        }

        GestureKind::WorkStance => {
            let w = envelope(u, 0.26, 0.28);
            let inner = envelope(u, 0.30, 0.30);
            let work_osc = (TAU * 1.5 * u).sin() * inner;
            weight = w;
            knee_out_bias = 0.06 * w;

            // Grounded ready stance: lowered pelvis, slight off-center brace.
            root_pos.x -= 0.016 * w;
            root_pos.y -= 0.055 * w;
            root_pos.z -= 0.022 * w;

            let hips = orient_deg(8.5 * w, -5.0 * w, -1.5 * w);
            let upper_chest = orient_deg(17.0 * w, -4.0 * w, 1.0 * w);
            let head = orient_deg(22.0 * w, 4.0 * w, 0.5 * w);

            set_spine_chain(&mut world, hips, upper_chest, head);

            // Right (dominant) working arm poised with subtle tool cadence.
            world[JointId::RightShoulder as usize] =
                upper_chest * orient_deg(0.0, -7.5 * w, 4.0 * w);
            world[JointId::RightUpperArm as usize] = orient_deg(-34.0 * w, -10.0 * w, 14.0 * w);
            world[JointId::RightLowerArm as usize] =
                orient_deg(-(88.0 + 6.0 * work_osc) * w, -16.0 * w, 4.0 * w);
            world[JointId::RightHand as usize] =
                orient_deg(-(82.0 + 8.0 * work_osc) * w, -12.0 * w, 2.0 * w);

            // Left (stabilizing) off-hand poised steady over workspace.
            world[JointId::LeftShoulder as usize] =
                upper_chest * orient_deg(0.0, 7.0 * w, -3.5 * w);
            world[JointId::LeftUpperArm as usize] = orient_deg(-30.0 * w, 10.0 * w, -10.0 * w);
            world[JointId::LeftLowerArm as usize] = orient_deg(-82.0 * w, 18.0 * w, -4.0 * w);
            world[JointId::LeftHand as usize] = orient_deg(-80.0 * w, 14.0 * w, -2.0 * w);
        }
    }

    // Clamp pelvis Y to attainable leg reach before solving grounded leg IK.
    for side_sign in [-1.0_f32, 1.0_f32] {
        let ankle = Vec3::new(
            side_sign * PLANTED_FOOT_X_M,
            REST_SOLE_Y_M,
            -side_sign * PLANTED_FOOT_Z_M,
        );
        let hip_offset = Vec3::new(side_sign * HIP_TO_LEG_X_M, 0.0, HIP_TO_LEG_Z_M);
        let hip_rel = world[JointId::Hips as usize] * hip_offset;
        let max_leg = REST_THIGH_RIGHT.length() + REST_SHIN_RIGHT.length() - 0.0014;
        let dx = (root_pos.x + hip_rel.x) - ankle.x;
        let dz = (root_pos.z + hip_rel.z) - ankle.z;
        let cap_y = ankle.y + (max_leg * max_leg - dx * dx - dz * dz).max(0.0).sqrt() - hip_rel.y;
        root_pos.y = root_pos.y.min(cap_y);
    }

    let leg_blend = weight.max(if matches!(kind, GestureKind::Cheer) {
        (smootherstep(u, 0.0, 0.14) - smootherstep(u, 0.14, 0.28)).max(0.0)
    } else {
        0.0
    });

    for side_sign in [-1.0_f32, 1.0_f32] {
        let ankle = Vec3::new(
            side_sign * PLANTED_FOOT_X_M,
            REST_SOLE_Y_M,
            -side_sign * PLANTED_FOOT_Z_M,
        );
        solve_grounded_leg(
            &mut world,
            root_pos,
            side_sign,
            ankle,
            knee_out_bias,
            leg_blend,
        );
    }

    GestureSample {
        pose: Pose {
            root_pos,
            rotations: world_to_local(&world),
        },
        weight,
    }
}

/// Distributes pelvis -> thoracic -> head world orientations smoothly across
/// `Hips`, `Spine`, `Chest`, `UpperChest`, `Neck`, and `Head`.
#[inline]
fn set_spine_chain(world: &mut [Quat; JointId::COUNT], hips: Quat, upper_chest: Quat, head: Quat) {
    world[JointId::Hips as usize] = hips;
    world[JointId::Spine as usize] = hips.slerp(upper_chest, 0.36).normalize();
    world[JointId::Chest as usize] = hips.slerp(upper_chest, 0.70).normalize();
    world[JointId::UpperChest as usize] = upper_chest;
    world[JointId::Neck as usize] = upper_chest.slerp(head, 0.48).normalize();
    world[JointId::Head as usize] = head;
}

const ARM_CHAINS: [(f32, JointId, JointId, JointId, JointId); 2] = [
    (
        -1.0,
        JointId::LeftShoulder,
        JointId::LeftUpperArm,
        JointId::LeftLowerArm,
        JointId::LeftHand,
    ),
    (
        1.0,
        JointId::RightShoulder,
        JointId::RightUpperArm,
        JointId::RightLowerArm,
        JointId::RightHand,
    ),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_gestures_have_zero_weight_neutral_endpoints() {
        let rest = neutral_pose();
        let duration = 2.4_f32;
        for kind in GestureKind::ALL {
            for &t in &[-0.5, 0.0, duration, duration + 1.0] {
                let sample = evaluate_gesture(kind, t, duration);
                assert_eq!(sample.weight, 0.0, "{kind:?} at t={t} must have weight 0.0");
                assert!(
                    (sample.pose.root_pos - rest.root_pos).length() < 1e-6,
                    "{kind:?} at t={t} must return neutral root_pos"
                );
                for j in JointId::ALL {
                    let dot = sample.pose.rot(j).dot(Quat::IDENTITY).abs();
                    assert!(
                        (1.0 - dot) < 1e-6,
                        "{kind:?} joint {j:?} at t={t} must be identity"
                    );
                }
            }
        }
    }

    #[test]
    fn invalid_and_non_finite_inputs_return_zero_weight_neutral() {
        for kind in GestureKind::ALL {
            for &(t, d) in &[
                (0.5, 0.0),
                (0.5, -2.0),
                (f32::NAN, 2.0),
                (0.5, f32::NAN),
                (f32::INFINITY, 2.0),
                (0.5, f32::INFINITY),
            ] {
                let s = evaluate_gesture(kind, t, d);
                assert_eq!(s.weight, 0.0);
                assert!(s.pose.root_pos.is_finite());
                for j in JointId::ALL {
                    assert!(s.pose.rot(j).is_finite());
                }
            }
        }
    }

    #[test]
    fn all_gestures_reach_peak_and_stay_smooth_and_finite() {
        let duration = 2.0_f32;
        let steps = 120usize;
        for kind in GestureKind::ALL {
            let mut max_weight = 0.0_f32;
            let mut max_joint_dev = 0.0_f32;
            let mut prev = evaluate_gesture(kind, 0.0, duration);

            for i in 1..=steps {
                let t = duration * (i as f32) / (steps as f32);
                let cur = evaluate_gesture(kind, t, duration);
                assert!(
                    (0.0..=1.0).contains(&cur.weight) && cur.weight.is_finite(),
                    "{kind:?} weight out of range at t={t}: {}",
                    cur.weight
                );
                assert!(cur.pose.root_pos.is_finite());
                max_weight = max_weight.max(cur.weight);

                // Verify smooth frame-to-frame continuity (no sudden pops at 60 Hz).
                let pos_step = (cur.pose.root_pos - prev.pose.root_pos).length();
                assert!(
                    pos_step < 0.035,
                    "{kind:?} pelvis jump {pos_step:.4} m at t={t}"
                );
                for j in JointId::ALL {
                    let q = cur.pose.rot(j);
                    assert!(q.is_finite());
                    assert!((q.length() - 1.0).abs() < 1e-4);
                    let dev = 2.0 * q.dot(Quat::IDENTITY).abs().clamp(0.0, 1.0).acos();
                    max_joint_dev = max_joint_dev.max(dev);
                    let dq = 2.0 * q.dot(prev.pose.rot(j)).abs().clamp(0.0, 1.0).acos();
                    assert!(
                        dq.to_degrees() < 16.0,
                        "{kind:?} joint {j:?} jumped {:.2} deg at t={t}",
                        dq.to_degrees()
                    );
                }
                prev = cur;
            }

            assert!(
                max_weight > 0.99,
                "{kind:?} should reach full envelope weight, got {max_weight}"
            );
            assert!(
                max_joint_dev.to_degrees() > 15.0,
                "{kind:?} should articulate meaningfully, max dev = {:.2} deg",
                max_joint_dev.to_degrees()
            );
        }
    }

    #[test]
    fn endpoint_continuity_near_start_and_end() {
        let duration = 2.0_f32;
        let eps = 0.005_f32;
        for kind in GestureKind::ALL {
            let start = evaluate_gesture(kind, 0.0, duration);
            let near_start = evaluate_gesture(kind, eps, duration);
            let near_end = evaluate_gesture(kind, duration - eps, duration);
            let end = evaluate_gesture(kind, duration, duration);

            assert!(
                near_start.weight < 0.01,
                "{kind:?} near_start weight={}",
                near_start.weight
            );
            assert!(
                near_end.weight < 0.01,
                "{kind:?} near_end weight={}",
                near_end.weight
            );
            assert!((near_start.pose.root_pos - start.pose.root_pos).length() < 0.005);
            assert!((near_end.pose.root_pos - end.pose.root_pos).length() < 0.005);
        }
    }

    #[test]
    fn gesture_specific_biomechanics() {
        let d = 2.0_f32;

        // Squat drops pelvis significantly and bends knees.
        let squat_mid = evaluate_gesture(GestureKind::Squat, 1.0, d);
        assert!(squat_mid.pose.root_pos.y < NEUTRAL_HIP_HEIGHT_M - 0.20);
        assert!(squat_mid.pose.root_pos.z < -0.04);
        let knee_angle = 2.0
            * squat_mid
                .pose
                .rot(JointId::LeftLowerLeg)
                .dot(Quat::IDENTITY)
                .abs()
                .clamp(0.0, 1.0)
                .acos()
                .to_degrees();
        assert!(
            knee_angle > 35.0,
            "squat knee flexion too small: {knee_angle}"
        );

        // Bow pitches torso forward and shifts pelvis backward.
        let bow_mid = evaluate_gesture(GestureKind::Bow, 1.0, d);
        assert!(bow_mid.pose.root_pos.z < -0.03);
        let hips_pitch = 2.0
            * bow_mid
                .pose
                .rot(JointId::Hips)
                .dot(Quat::IDENTITY)
                .abs()
                .clamp(0.0, 1.0)
                .acos()
                .to_degrees();
        assert!(hips_pitch > 10.0);

        // Wave articulates right arm substantially more than off-hand left arm.
        let wave_mid = evaluate_gesture(GestureKind::Wave, 1.0, d);
        let right_arm_angle = 2.0
            * wave_mid
                .pose
                .rot(JointId::RightUpperArm)
                .dot(Quat::IDENTITY)
                .abs()
                .clamp(0.0, 1.0)
                .acos()
                .to_degrees();
        let left_arm_angle = 2.0
            * wave_mid
                .pose
                .rot(JointId::LeftUpperArm)
                .dot(Quat::IDENTITY)
                .abs()
                .clamp(0.0, 1.0)
                .acos()
                .to_degrees();
        assert!(right_arm_angle > left_arm_angle + 40.0);

        // Cheer raises both arms symmetrically high.
        let cheer_mid = evaluate_gesture(GestureKind::Cheer, 1.0, d);
        let left_up = 2.0
            * cheer_mid
                .pose
                .rot(JointId::LeftUpperArm)
                .dot(Quat::IDENTITY)
                .abs()
                .clamp(0.0, 1.0)
                .acos()
                .to_degrees();
        let right_up = 2.0
            * cheer_mid
                .pose
                .rot(JointId::RightUpperArm)
                .dot(Quat::IDENTITY)
                .abs()
                .clamp(0.0, 1.0)
                .acos()
                .to_degrees();
        assert!(left_up > 90.0 && right_up > 90.0);

        // Offer and WorkStance articulate both arms forward.
        for kind in [GestureKind::Offer, GestureKind::WorkStance] {
            let mid = evaluate_gesture(kind, 1.0, d);
            let l_el = 2.0
                * mid
                    .pose
                    .rot(JointId::LeftLowerArm)
                    .dot(Quat::IDENTITY)
                    .abs()
                    .clamp(0.0, 1.0)
                    .acos()
                    .to_degrees();
            let r_el = 2.0
                * mid
                    .pose
                    .rot(JointId::RightLowerArm)
                    .dot(Quat::IDENTITY)
                    .abs()
                    .clamp(0.0, 1.0)
                    .acos()
                    .to_degrees();
            assert!(
                l_el > 20.0 && r_el > 20.0,
                "{kind:?} elbow flexion too small"
            );
        }
    }

    #[test]
    fn gestures_coordinate_full_body_channels_and_roundtrip_serde() {
        let d = 2.0_f32;
        for kind in GestureKind::ALL {
            let json = serde_json::to_string(&kind).expect("serialize GestureKind");
            let back: GestureKind = serde_json::from_str(&json).expect("deserialize GestureKind");
            assert_eq!(back, kind);

            let mid = evaluate_gesture(kind, 0.5 * d, d);
            // Every gesture must coordinate pelvis/torso/head/shoulder/arm channels.
            let torso_dev = [
                JointId::Hips,
                JointId::Spine,
                JointId::Chest,
                JointId::UpperChest,
                JointId::Head,
            ]
            .iter()
            .map(|&j| {
                2.0 * mid
                    .pose
                    .rot(j)
                    .dot(Quat::IDENTITY)
                    .abs()
                    .clamp(0.0, 1.0)
                    .acos()
            })
            .fold(0.0_f32, f32::max);
            let arm_dev = [
                JointId::LeftShoulder,
                JointId::RightShoulder,
                JointId::LeftUpperArm,
                JointId::RightUpperArm,
                JointId::LeftLowerArm,
                JointId::RightLowerArm,
            ]
            .iter()
            .map(|&j| {
                2.0 * mid
                    .pose
                    .rot(j)
                    .dot(Quat::IDENTITY)
                    .abs()
                    .clamp(0.0, 1.0)
                    .acos()
            })
            .fold(0.0_f32, f32::max);
            assert!(
                torso_dev.to_degrees() > 2.0,
                "{kind:?} should coordinate torso/head channels"
            );
            assert!(
                arm_dev.to_degrees() > 5.0,
                "{kind:?} should coordinate shoulder/arm channels"
            );
        }
    }
}
