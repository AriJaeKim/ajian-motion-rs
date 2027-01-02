//! Zero-allocation analytical balance/reversal recovery and crouched locomotion evaluators
//! ported from Ajian Motion `v6.5.0` `skills65/engine/balance12.py`, `misstep12.py`, and
//! `crouch_move12.py`.

use core::f32::consts::{PI, TAU};

use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::held::{DEFAULT_KEY_WORDS, Held, KeyPacker, SteadyKey};
use crate::rig::orient_yzx;
use crate::skills::kin::{
    ease, mix, sanitize_f32, set_arm_chain, set_midline_chain, smoother, solve_leg_ik, wrap_pi,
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

/// Steady-window parameter key for [`sample_reversal_held`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ReversalParams {
    pub speed_mps: f32,
    pub yaw_delta_rad: f32,
}

impl Default for ReversalParams {
    fn default() -> Self {
        Self {
            speed_mps: 1.5,
            yaw_delta_rad: 0.0,
        }
    }
}

impl SteadyKey<DEFAULT_KEY_WORDS> for ReversalParams {
    fn steady_key(&self) -> [u32; DEFAULT_KEY_WORDS] {
        let mut p = KeyPacker::<DEFAULT_KEY_WORDS>::new();
        p.push_f32(self.speed_mps).push_f32(self.yaw_delta_rad);
        p.finish()
    }
}

/// Phase-invariant reversal recovery scalars cached in [`Held<ReversalMemo>`].
#[derive(Debug, Clone, Copy)]
pub struct ReversalMemo {
    strength: f32,
    turn_mag: f32,
    signed_turn: f32,
    effort_clamped: f32,
    hip_drop_amp: f32,
    lat_shift_amp: f32,
    fwd_shift_amp: f32,
    trunk_pitch_base: f32,
    trunk_roll_amp: f32,
    trunk_yaw_amp: f32,
    head_yaw_amp: f32,
}

impl ReversalMemo {
    /// Precomputes phase-invariant reversal parameters for `(speed_mps, yaw_delta_rad)`.
    #[inline]
    pub fn new(speed_mps: f32, yaw_delta_rad: f32) -> Self {
        let speed = sanitize_f32(speed_mps, 1.5, 0.0, 5.5);
        let yaw_delta = wrap_pi(yaw_delta_rad);

        let strength = ease(speed, 0.23, 2.66);
        let turn_mag = (yaw_delta.abs() / PI).clamp(0.0, 1.0);
        let signed_turn = (yaw_delta / 0.35).tanh();
        let effort = (0.267 + 0.45 * strength + 0.36 * turn_mag).clamp(0.0, 1.08);

        Self {
            strength,
            turn_mag,
            signed_turn,
            effort_clamped: effort.clamp(0.0, 1.0),
            hip_drop_amp: -(0.032 * effort + 0.095 * strength * (0.4 + 0.6 * turn_mag)),
            lat_shift_amp: signed_turn * (0.024 + 0.055 * strength * turn_mag),
            fwd_shift_amp: (0.021 + 0.047 * strength) * (1.0 - 0.5 * turn_mag),
            trunk_pitch_base: (0.12 + 0.34 * strength + 0.14 * turn_mag).clamp(-0.35, 0.72),
            trunk_roll_amp: (-signed_turn * (0.08 + 0.22 * strength * turn_mag)).clamp(-0.45, 0.45),
            trunk_yaw_amp: (yaw_delta * 0.38).clamp(-0.75, 0.75),
            head_yaw_amp: (yaw_delta * 0.52).clamp(-0.92, 0.92),
        }
    }
}

fn sample_reversal_from_memo(memo: &ReversalMemo, u: f32) -> RecoverySample {
    let u01 = sanitize_f32(u, 0.0, 0.0, 1.0);
    let strength = memo.strength;
    let turn_mag = memo.turn_mag;
    let signed_turn = memo.signed_turn;

    // Smooth C1 load envelope vanishing with zero derivative at u = 0 and u = 1.
    let load = smoother(u01, 0.0, 0.22) * (1.0 - smoother(u01, 0.62, 1.0));
    let support_weight = load * memo.effort_clamped;
    let react =
        (-((u01 - 0.34) / 0.193).powi(2)).exp() - 0.409 * (-((u01 - 0.68) / 0.255).powi(2)).exp();
    let react_pos = 0.5 * (react + (react * react + 0.01).sqrt());

    let hip_drop = memo.hip_drop_amp * load;
    let lat_shift = memo.lat_shift_amp * load;
    let fwd_shift = memo.fwd_shift_amp * load * react_pos;
    let pelvis_offset = Vec3::new(lat_shift, hip_drop, fwd_shift);

    let trunk_pitch = (memo.trunk_pitch_base + 0.08 * strength * react) * load;
    let trunk_roll = memo.trunk_roll_amp * load;
    let trunk_yaw = memo.trunk_yaw_amp * load;
    let hip_pitch = trunk_pitch * 0.706 - 0.021 * load;
    let hip_yaw = trunk_yaw * 0.55;
    let head_yaw = memo.head_yaw_amp * load;
    let head_pitch = 0.444 * trunk_pitch * 0.6 + 0.05 * load;

    let mut pose = Pose {
        root_pos: Vec3::new(0.0, DEFAULT_HIPS_Y_M, 0.0) + pelvis_offset,
        rotations: [glam::Quat::IDENTITY; crate::types::JointId::COUNT],
    };

    let q_hips = orient_yzx(hip_pitch, hip_yaw, trunk_roll * 0.55);
    let q_upper_chest_w = orient_yzx(trunk_pitch, trunk_yaw, trunk_roll);
    let q_head_w = orient_yzx(head_pitch, head_yaw, -trunk_roll * 0.649);
    let (q_hips, q_upper_chest_w) = set_midline_chain(&mut pose, q_hips, q_upper_chest_w, q_head_w);

    for side in [-1.0_f32, 1.0_f32] {
        let brace_w = 0.5 * (1.0 + side * signed_turn);
        let brace_gain = mix(0.80, 1.15, brace_w);
        let ankle_x = side * (0.095 + 0.045 * turn_mag * brace_gain * load);
        let ankle_z = mix(-0.035, 0.045, brace_w) * strength * load;
        let pole_outward_x = 0.14 + 0.10 * turn_mag * brace_gain * load;

        solve_leg_ik(
            &mut pose,
            q_hips,
            side,
            (ankle_x, ankle_z),
            0.0,
            0.0,
            pole_outward_x,
            0.0,
            hip_yaw * 0.5 + side * 0.08 * load,
            0.0,
        );
    }

    for side in [-1.0_f32, 1.0_f32] {
        let counter_w = 0.5 * (1.0 - side * signed_turn);
        let out = mix(0.18, 0.34, counter_w);
        let upper_pitch_amp =
            (mix(0.18, -0.35, counter_w) * (0.5 + 0.5 * strength)).clamp(-1.0, 0.8);
        let upper_pitch = upper_pitch_amp * load;
        let upper_roll = side * (0.10 + out * (0.4 + 0.6 * strength) * load);
        let elbow_flex = -(0.28 + 0.42 * strength * mix(1.1, 0.7, counter_w)) * load;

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

/// Evaluates an analytical, zero-allocation direction-reversal / balance-recovery pose
/// ported from `balance12.py` and `misstep12.py`.
///
/// - `speed_mps`: incoming speed magnitude in m/s (sanitized to `[0.0, 5.5]`).
/// - `yaw_delta_rad`: requested heading change in radians (wrapped to `[-PI, PI)`).
/// - `u`: normalized recovery progress in `[0.0, 1.0]` (C1-smoothly fades in from `u = 0`
///   and recovers to neutral at `u = 1`).
pub fn sample_reversal(speed_mps: f32, yaw_delta_rad: f32, u: f32) -> RecoverySample {
    let memo = ReversalMemo::new(speed_mps, yaw_delta_rad);
    sample_reversal_from_memo(&memo, u)
}

/// Evaluates a direction-reversal / balance-recovery pose with zero-allocation
/// [`Held<ReversalMemo>`] memoization across steady `(speed_mps, yaw_delta_rad)` windows.
///
/// Output is bit-for-bit identical to [`sample_reversal`].
pub fn sample_reversal_held(
    speed_mps: f32,
    yaw_delta_rad: f32,
    u: f32,
    held: &mut Held<ReversalMemo>,
) -> RecoverySample {
    let key = ReversalParams {
        speed_mps,
        yaw_delta_rad,
    };
    let memo = held.get_or_compute(&key, |k| ReversalMemo::new(k.speed_mps, k.yaw_delta_rad));
    sample_reversal_from_memo(memo, u)
}

/// Steady-window parameter key for [`sample_crouch_move_held`].
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct CrouchMoveParams {
    pub crouch_01: f32,
}

impl SteadyKey<DEFAULT_KEY_WORDS> for CrouchMoveParams {
    fn steady_key(&self) -> [u32; DEFAULT_KEY_WORDS] {
        let mut p = KeyPacker::<DEFAULT_KEY_WORDS>::new();
        p.push_f32(self.crouch_01);
        p.finish()
    }
}

/// Phase-invariant crouched locomotion scalars cached in [`Held<CrouchMoveMemo>`].
#[derive(Debug, Clone, Copy)]
pub struct CrouchMoveMemo {
    crouch: f32,
    target_y_delta: f32,
    z_shift_base: f32,
    ankle_x_mag: f32,
    pole_outward_x: f32,
    foot_yaw_mag: f32,
}

impl CrouchMoveMemo {
    /// Precomputes phase-invariant crouch parameters from `crouch_01`.
    #[inline]
    pub fn new(crouch_01: f32) -> Self {
        let crouch = sanitize_f32(crouch_01, 0.0, 0.0, 1.0);
        Self {
            crouch,
            target_y_delta: mix(DEFAULT_HIPS_Y_M, 0.583, crouch) - DEFAULT_HIPS_Y_M,
            z_shift_base: -0.074 * crouch,
            ankle_x_mag: 0.095 + 0.032 * crouch,
            pole_outward_x: 0.16 + 0.22 * crouch,
            foot_yaw_mag: 0.09 * crouch,
        }
    }
}

fn sample_crouch_move_from_memo(memo: &CrouchMoveMemo, phase: f32) -> RecoverySample {
    let crouch = memo.crouch;
    let p = if phase.is_finite() {
        phase.rem_euclid(1.0)
    } else {
        0.0
    };
    let phi = p * TAU;

    let vertical_osc = 0.007 * (2.0 * phi + 0.52).cos() * crouch;
    let sway = 0.026 * (phi - 0.12).sin() * crouch;
    let z_shift = memo.z_shift_base + 0.012 * (2.0 * phi).sin() * crouch;
    let pelvis_offset = Vec3::new(sway, memo.target_y_delta + vertical_osc, z_shift);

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

    for side in [-1.0_f32, 1.0_f32] {
        let leg_phi = if side > 0.0 {
            phi
        } else {
            (phi + PI).rem_euclid(TAU)
        };
        let swing = 0.5 * (1.0 - leg_phi.cos());
        let swing_sq = swing * swing;
        let lift_m = 0.055 * swing_sq * crouch;
        let ankle_x = side * memo.ankle_x_mag;
        let ankle_z = z_shift - 0.14 * leg_phi.sin() * crouch;
        let foot_pitch = 0.14 * swing_sq * crouch;
        let toe_pitch = -0.14 * swing_sq * crouch;

        solve_leg_ik(
            &mut pose,
            q_hips,
            side,
            (ankle_x, ankle_z),
            0.0,
            lift_m,
            memo.pole_outward_x,
            foot_pitch,
            side * memo.foot_yaw_mag,
            toe_pitch,
        );
    }

    for side in [-1.0_f32, 1.0_f32] {
        let arm_phi = if side > 0.0 {
            phi
        } else {
            (phi + PI).rem_euclid(TAU)
        };
        let hue = (arm_phi - 0.068 * TAU).cos();
        let upper_pitch = (0.14 + 0.28 * hue) * crouch;
        let upper_roll = side * (0.18 + 0.06 * hue * hue) * crouch;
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

/// Evaluates an analytical, zero-allocation crouched locomotion pose ported from
/// `crouch_move12.py` (`carry_low`, `feet_low`, `low_arms`).
///
/// - `crouch_01`: crouch depth in `[0.0, 1.0]` (`0.0` = upright, `1.0` = full low stride at
///   `0.583 m` hip height matching `CrouchMove.level`).
/// - `phase`: periodic 2-step stride phase in `[0.0, 1.0)`, C1 continuous across `0.0 == 1.0`.
///   Feet are IK-grounded to the floor plane with outward knee clearance.
pub fn sample_crouch_move(crouch_01: f32, phase: f32) -> RecoverySample {
    let memo = CrouchMoveMemo::new(crouch_01);
    sample_crouch_move_from_memo(&memo, phase)
}

/// Evaluates a crouched locomotion pose with zero-allocation [`Held<CrouchMoveMemo>`]
/// memoization across steady `crouch_01` windows.
///
/// Output is bit-for-bit identical to [`sample_crouch_move`].
pub fn sample_crouch_move_held(
    crouch_01: f32,
    phase: f32,
    held: &mut Held<CrouchMoveMemo>,
) -> RecoverySample {
    let key = CrouchMoveParams { crouch_01 };
    let memo = held.get_or_compute(&key, |k| CrouchMoveMemo::new(k.crouch_01));
    sample_crouch_move_from_memo(memo, phase)
}
