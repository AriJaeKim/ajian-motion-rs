//! Zero-allocation analytical balance/reversal recovery and crouched locomotion evaluators
//! ported from Ajian Motion `v6.5.0` `skills65/engine/balance12.py`, `misstep12.py`, and
//! `crouch_move12.py`.

use core::f32::consts::{PI, TAU};

use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::rig::orient_yzx;
use crate::skills::kin::{
    ease, mix, sanitize_f32, set_arm_chain, set_leg_chain, set_midline_chain, smoother, wrap_pi,
};
use crate::types::{DEFAULT_HIPS_Y_M, Pose};

/// Output sample of [`sample_reversal`] and [`sample_crouch_move`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RecoverySample {
    /// Full 22-joint humanoid pose.
    pub pose: Pose,
    /// Pelvis translation offset relative to rest standing `(0, DEFAULT_HIPS_Y_M, 0)` in metres.
    pub pelvis_offset: Vec3,
    /// Trunk forward pitch in radians.
    pub trunk_pitch_rad: f32,
    /// Trunk lateral roll in radians.
    pub trunk_roll_rad: f32,
    /// Trunk twist yaw in radians.
    pub trunk_yaw_rad: f32,
    /// Smooth `[0, 1]` skill engagement / support modulation weight.
    pub support_weight: f32,
}

/// Evaluates an analytical, zero-allocation direction-reversal / balance-recovery pose
/// ported from `balance12.py` and `misstep12.py`.
///
/// - `speed_mps`: incoming speed magnitude in m/s (sanitized to `[0.0, 5.5]`).
/// - `yaw_delta_rad`: requested heading change in radians (wrapped to `[-PI, PI)`).
/// - `u`: normalized recovery progress in `[0.0, 1.0]` (C1-smoothly fades in from `u = 0`
///   and recovers to neutral at `u = 1`).
pub fn sample_reversal(speed_mps: f32, yaw_delta_rad: f32, u: f32) -> RecoverySample {
    let speed = sanitize_f32(speed_mps, 1.5, 0.0, 5.5);
    let yaw_delta = wrap_pi(yaw_delta_rad);
    let u01 = sanitize_f32(u, 0.0, 0.0, 1.0);

    // Upstream `balance12.py` intensity & smooth load envelope.
    let strength = ease(speed, 0.23, 2.66);
    let turn_mag = (yaw_delta.abs() / PI).clamp(0.0, 1.0);
    let turn_sign = if yaw_delta >= 0.0 { 1.0_f32 } else { -1.0_f32 };
    let effort = (0.267 + 0.45 * strength + 0.36 * turn_mag).clamp(0.0, 1.08);

    // Smooth C1 load envelope vanishing at u = 0 and u = 1.
    let load = smoother(u01, 0.0, 0.22) * (1.0 - smoother(u01, 0.62, 1.0));
    let support_weight = (load * effort).clamp(0.0, 1.0);
    let react =
        (-((u01 - 0.34) / 0.193).powi(2)).exp() - 0.409 * (-((u01 - 0.68) / 0.255).powi(2)).exp();

    // Pelvis drop, braking lean, and lateral banking into the reversal turn.
    let hip_drop = -(0.032 * effort + 0.095 * strength * (0.4 + 0.6 * turn_mag)) * load;
    let lat_shift = turn_sign * (0.024 + 0.055 * strength * turn_mag) * load;
    let fwd_shift = (0.021 + 0.047 * strength) * (1.0 - 0.5 * turn_mag) * load * react.max(0.0);
    let pelvis_offset = Vec3::new(lat_shift, hip_drop, fwd_shift);

    let trunk_pitch = ((0.12 + 0.34 * strength + 0.14 * turn_mag) * load
        + 0.08 * strength * react * load)
        .clamp(-0.423, 0.905);
    let trunk_roll = (-turn_sign * (0.08 + 0.22 * strength * turn_mag) * load).clamp(-0.45, 0.45);
    let trunk_yaw = (yaw_delta * 0.38 * load).clamp(-0.75, 0.75);
    let hip_pitch = (trunk_pitch * 0.706 - 0.021 * load).clamp(-0.30, 0.60);
    let hip_yaw = trunk_yaw * 0.55;
    let head_yaw = (yaw_delta * 0.52 * load).clamp(-0.92, 0.92);
    let head_pitch = (0.444 * trunk_pitch * 0.6 + 0.05 * load).clamp(-0.30, 0.45);

    let mut pose = Pose {
        root_pos: Vec3::new(0.0, DEFAULT_HIPS_Y_M, 0.0) + pelvis_offset,
        rotations: [glam::Quat::IDENTITY; crate::types::JointId::COUNT],
    };

    let q_hips = orient_yzx(hip_pitch, hip_yaw, trunk_roll * 0.55);
    let q_upper_chest_w = orient_yzx(trunk_pitch, trunk_yaw, trunk_roll);
    let q_head_w = orient_yzx(head_pitch, head_yaw, -trunk_roll * 0.649);
    let (q_hips, q_upper_chest_w) = set_midline_chain(&mut pose, q_hips, q_upper_chest_w, q_head_w);

    // Bracing outside leg absorbs the impulse while inside leg steps into the new direction.
    for side in [-1.0_f32, 1.0_f32] {
        let is_brace = (side * turn_sign) > 0.0;
        let brace_gain = if is_brace { 1.15 } else { 0.80 };
        let thigh_pitch = (-0.28 * brace_gain * (0.4 + 0.6 * strength) * load).clamp(-0.95, 0.55);
        let knee_flex = ((0.42 + 0.55 * strength) * brace_gain * load).clamp(0.0, 1.85);
        let hip_abduction = -side * (0.06 + 0.10 * turn_mag * brace_gain) * load;
        let foot_pitch = (0.14 * load * if is_brace { -1.0 } else { 1.0 }).clamp(-0.35, 0.45);

        set_leg_chain(
            &mut pose,
            q_hips,
            side,
            thigh_pitch,
            hip_yaw * 0.5 + side * 0.08 * load,
            hip_abduction,
            knee_flex,
            foot_pitch,
            0.0,
        );
    }

    // Counterweight arms (`balance12.py::response_arms`): outer arm raises/abducts for balance.
    for side in [-1.0_f32, 1.0_f32] {
        let is_counter = (side * turn_sign) < 0.0;
        let out = if is_counter { 0.34 } else { 0.18 };
        let upper_pitch = (if is_counter { -0.35 } else { 0.18 } * (0.5 + 0.5 * strength) * load)
            .clamp(-1.0, 0.8);
        let upper_roll = side * (0.10 + out * (0.4 + 0.6 * strength) * load);
        let elbow_flex = -(0.28 + 0.42 * strength * if is_counter { 0.7 } else { 1.1 }) * load;

        set_arm_chain(
            &mut pose,
            q_upper_chest_w,
            side,
            0.0,
            side * 0.08 * load,
            upper_pitch,
            -side * 0.10 * load,
            upper_roll,
            elbow_flex,
            -0.06 * load,
        );
    }

    RecoverySample {
        pose,
        pelvis_offset,
        trunk_pitch_rad: trunk_pitch,
        trunk_roll_rad: trunk_roll,
        trunk_yaw_rad: trunk_yaw,
        support_weight,
    }
}

/// Evaluates an analytical, zero-allocation crouched locomotion pose ported from
/// `crouch_move12.py` (`carry_low`, `feet_low`, `low_arms`).
///
/// - `crouch_01`: crouch depth in `[0.0, 1.0]` (`0.0` = upright, `1.0` = full low stride at
///   `0.583 m` hip height matching `CrouchMove.level`).
/// - `phase`: periodic 2-step stride phase in `[0.0, 1.0)`, C1 continuous across `0.0 == 1.0`.
pub fn sample_crouch_move(crouch_01: f32, phase: f32) -> RecoverySample {
    let crouch = sanitize_f32(crouch_01, 0.0, 0.0, 1.0);
    let p = if phase.is_finite() {
        phase.rem_euclid(1.0)
    } else {
        0.0
    };
    let phi = p * TAU;

    // Upstream `crouch_move12.py::carry_low` hip height (`level = 0.583` at full crouch)
    // and double-frequency vertical excursion `0.007 * cos(4*PI*phase + 0.52)`.
    let target_y = mix(DEFAULT_HIPS_Y_M, 0.583, crouch);
    let vertical_osc = 0.007 * (2.0 * phi + 0.52).cos() * crouch;
    let sway = 0.026 * (phi - 0.12).sin() * crouch;
    let z_shift = -0.074 * crouch + 0.012 * (2.0 * phi).sin() * crouch;
    let pelvis_offset = Vec3::new(sway, (target_y - DEFAULT_HIPS_Y_M) + vertical_osc, z_shift);

    // Forward trunk posture with counter-pitched head so gaze remains horizontal.
    let trunk_pitch = (0.54 * crouch + 0.021 * phi.cos() * crouch).clamp(0.0, 1.172);
    let hip_pitch = (0.735 * trunk_pitch + 0.025 * (2.0 * phi).sin() * crouch).clamp(0.0, 0.90);
    let trunk_roll = (-0.055 * phi.sin() * crouch).clamp(-0.209, 0.209);
    let trunk_yaw = (0.085 * phi.cos() * crouch).clamp(-0.248, 0.248);
    let hip_yaw = (-0.095 * phi.cos() * crouch).clamp(-0.257, 0.257);
    let head_pitch = (0.108 * crouch + 0.017 * phi.sin() * crouch).clamp(-0.20, 0.35);

    let mut pose = Pose {
        root_pos: Vec3::new(0.0, DEFAULT_HIPS_Y_M, 0.0) + pelvis_offset,
        rotations: [glam::Quat::IDENTITY; crate::types::JointId::COUNT],
    };

    let q_hips = orient_yzx(hip_pitch, hip_yaw, -trunk_roll * 0.6);
    let q_upper_chest_w = orient_yzx(trunk_pitch, trunk_yaw, trunk_roll);
    let q_head_w = orient_yzx(head_pitch, -trunk_yaw * 0.4, -0.303 * trunk_roll);
    let (q_hips, q_upper_chest_w) = set_midline_chain(&mut pose, q_hips, q_upper_chest_w, q_head_w);

    // Deeply flexed legs with wide knee clearance (`crouch_move12.py::feet_low`).
    for side in [-1.0_f32, 1.0_f32] {
        let leg_phi = if side > 0.0 {
            phi
        } else {
            (phi + PI).rem_euclid(TAU)
        };
        let swing = 0.5 * (1.0 - leg_phi.cos());
        let thigh_pitch = (-0.62 * crouch - 0.34 * leg_phi.cos() * crouch - 0.16 * swing * crouch)
            .clamp(-1.45, 0.35);
        let knee_flex = ((1.05 + 0.52 * swing) * crouch).clamp(0.0, 2.15);
        let hip_abduction = -side * (0.09 + 0.05 * swing) * crouch;
        let foot_pitch = (-0.12 + 0.28 * leg_phi.sin()) * crouch;
        let toe_pitch = (-0.18 * (0.5 + 0.5 * leg_phi.sin())) * crouch;

        set_leg_chain(
            &mut pose,
            q_hips,
            side,
            thigh_pitch,
            side * 0.09 * crouch,
            hip_abduction,
            knee_flex,
            foot_pitch,
            toe_pitch,
        );
    }

    // Low-guard alternating arms clearing the knees (`crouch_move12.py::low_arms`).
    for side in [-1.0_f32, 1.0_f32] {
        let arm_phi = if side > 0.0 {
            phi
        } else {
            (phi + PI).rem_euclid(TAU)
        };
        let hue = (arm_phi - 0.068 * TAU).cos();
        let upper_pitch = (0.14 + 0.28 * hue) * crouch;
        let upper_roll = side * (0.18 + 0.06 * hue.abs()) * crouch;
        let elbow_flex = -(0.62 + 0.22 * (1.0 - hue) * 0.5) * crouch;
        let wrist_pitch = -0.05 * crouch;

        set_arm_chain(
            &mut pose,
            q_upper_chest_w,
            side,
            -side * 0.05 * hue * crouch,
            side * 0.03 * crouch,
            upper_pitch,
            -side * 0.10 * crouch,
            upper_roll,
            elbow_flex,
            wrist_pitch,
        );
    }

    RecoverySample {
        pose,
        pelvis_offset,
        trunk_pitch_rad: trunk_pitch,
        trunk_roll_rad: trunk_roll,
        trunk_yaw_rad: trunk_yaw,
        support_weight: crouch,
    }
}
