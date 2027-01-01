//! Zero-allocation analytical stair ascent and descent evaluator ported from
//! Ajian Motion `v6.5.0` `skills65/engine/stairs12.py`.
//!
//! Evaluates one periodic 2-step stair cycle (`phase` in `[0, 1)`, C1 continuous across
//! the wrap boundary) with tread/riser clearance, ascent/descent trunk lean, ankle rocker,
//! and alternating arm counterbalance.

use core::f32::consts::{PI, TAU};

use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::rig::orient_yzx;
use crate::skills::kin::{
    ease, mix, sanitize_f32, set_arm_chain, set_leg_chain, set_midline_chain, smoother,
};
use crate::types::{DEFAULT_HIPS_Y_M, Pose};

/// Configuration for analytical stair traversal matching `stairs12.py::Stairs`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StairParams {
    /// Horizontal tread depth in metres (default: `0.31`, clamped to `[0.249, 0.463]`).
    pub tread_m: f32,
    /// Vertical riser height in metres; positive ascends, negative descends
    /// (default: `0.176`, clamped to `[-0.232, 0.232]`).
    pub rise_m: f32,
    /// Forward traversal speed in metres/second (default: `1.154`, clamped to `[0.688, 3.15]`).
    pub speed_mps: f32,
    /// Walk-to-run stair blend in `[0, 1]` (default: `0.0`).
    pub run_blend: f32,
    /// Steps taken per foot placement (`1` or `2`, default: `1`).
    pub skip: u8,
    /// Whether the left foot leads the first half-cycle (default: `true`).
    pub left_lead: bool,
    /// Step assertiveness in `[0, 1]` (default: `0.71`).
    pub assertive: f32,
    /// Upper-body arm/trunk emphasis in `[0, 1.3]` (default: `1.0`).
    pub emphasis: f32,
}

impl Default for StairParams {
    fn default() -> Self {
        Self {
            tread_m: 0.31,
            rise_m: 0.176,
            speed_mps: 1.154,
            run_blend: 0.0,
            skip: 1,
            left_lead: true,
            assertive: 0.71,
            emphasis: 1.0,
        }
    }
}

/// Output sample of [`sample_stair_phase`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StairSample {
    /// Full 22-joint humanoid pose for this stair phase.
    pub pose: Pose,
    /// Pelvis offset relative to rest standing hip position `(0, DEFAULT_HIPS_Y_M, 0)`.
    pub pelvis_offset: Vec3,
    /// Left foot vertical clearance lift above the interpolated stair plane (metres).
    pub left_foot_lift_m: f32,
    /// Right foot vertical clearance lift above the interpolated stair plane (metres).
    pub right_foot_lift_m: f32,
    /// Left foot stance lock weight in `[0, 1]`.
    pub left_contact: f32,
    /// Right foot stance lock weight in `[0, 1]`.
    pub right_contact: f32,
    /// Forward trunk pitch in radians (`+` leans forward).
    pub trunk_pitch_rad: f32,
    /// Phase wrapped into `[0, 1)`.
    pub phase_wrapped: f32,
}

/// Evaluates an analytical, zero-allocation stair ascent/descent pose at cycle `phase`.
///
/// `phase` is periodic with period `1.0` (one left step + one right step) and C1 continuous
/// across `phase = 0.0 == 1.0`. Non-finite inputs are safely sanitized.
pub fn sample_stair_phase(params: &StairParams, phase: f32) -> StairSample {
    let tread = sanitize_f32(params.tread_m, 0.31, 0.249, 0.463);
    let rise = sanitize_f32(params.rise_m, 0.176, -0.232, 0.232);
    let speed = sanitize_f32(params.speed_mps, 1.154, 0.688, 3.15);
    let run = sanitize_f32(params.run_blend, 0.0, 0.0, 1.0);
    let skip = if params.skip >= 2 { 2.0_f32 } else { 1.0_f32 };
    let assertive = sanitize_f32(params.assertive, 0.71, 0.0, 1.0);
    let emphasis = sanitize_f32(params.emphasis, 1.0, 0.0, 1.3);

    let p = if phase.is_finite() {
        phase.rem_euclid(1.0)
    } else {
        0.0
    };
    let phi = p * TAU;
    let lead_sign = if params.left_lead { 1.0_f32 } else { -1.0_f32 };

    let step_rise = rise * skip;
    let abs_rise = step_rise.abs();
    let ascending = step_rise >= 0.0;
    let slope_ratio = (abs_rise / (tread * skip).max(0.1)).clamp(0.0, 1.2);
    let speed_norm = ((speed - 0.688) / (3.15 - 0.688)).clamp(0.0, 1.0);

    // Trunk pitch: steeper forward lean ascending (`stairs12.py::apply` forward limit [-0.047, 0.482]),
    // slightly more upright / controlled posture descending.
    let base_lean = if ascending {
        (0.08 + 0.36 * slope_ratio + 0.10 * run + 0.04 * assertive).clamp(0.0, 0.482)
    } else {
        (0.03 + 0.10 * slope_ratio + 0.08 * run).clamp(-0.047, 0.32)
    };
    let trunk_pitch = base_lean + (0.025 + 0.015 * run) * (2.0 * phi - 0.35).cos() * emphasis;
    let hip_pitch = (trunk_pitch * 0.68 - 0.042 + 0.146 * run).clamp(-0.233, 0.341);

    // Midline sway, yaw, and roll (odd harmonics negate cleanly across half-cycle).
    let sway_amp = (0.022 + 0.012 * slope_ratio) * (1.0 - 0.25 * run);
    let sway = lead_sign * sway_amp * (phi - 0.15).sin();
    let vertical_osc = -(0.038 + 0.16 * abs_rise)
        + (0.018 + 0.045 * abs_rise) * (2.0 * phi - 0.40).cos()
        - 0.012 * run;
    let shift_z = mix(0.029, 0.085, run) + 0.018 * (2.0 * phi).sin();

    let pelvis_offset = Vec3::new(sway, vertical_osc, shift_z);

    let hip_yaw = -lead_sign * (0.09 + 0.05 * slope_ratio) * (phi - 0.10).cos() * emphasis;
    let hip_roll = lead_sign * (0.055 + 0.045 * slope_ratio) * (phi + 0.25).sin() * emphasis;
    let chest_yaw = lead_sign * (0.075 + 0.055 * run) * (phi - 0.28).cos() * emphasis;
    let chest_roll = -lead_sign * (0.040 + 0.025 * slope_ratio) * (phi + 0.15).sin() * emphasis;
    // Eyes look down slightly at upcoming treads (more when descending).
    let head_pitch = if ascending {
        (0.10 + 0.18 * slope_ratio).clamp(-0.021, 0.421)
    } else {
        (0.18 + 0.22 * slope_ratio).clamp(-0.021, 0.421)
    };
    let head_yaw = lead_sign * 0.035 * (phi - 0.5).cos();

    let mut pose = Pose {
        root_pos: Vec3::new(0.0, DEFAULT_HIPS_Y_M, 0.0) + pelvis_offset,
        rotations: [glam::Quat::IDENTITY; crate::types::JointId::COUNT],
    };

    let q_hips = orient_yzx(hip_pitch, hip_yaw, hip_roll);
    let q_upper_chest_w = orient_yzx(trunk_pitch, chest_yaw, chest_roll);
    let q_head_w = orient_yzx(head_pitch, head_yaw, -chest_roll * 0.4);
    let (q_hips, q_upper_chest_w) = set_midline_chain(&mut pose, q_hips, q_upper_chest_w, q_head_w);

    // Per-leg analytical swing and riser-clearance trajectory matching `stairs12.py::stair_foot`.
    let mut left_lift = 0.0_f32;
    let mut right_lift = 0.0_f32;
    let mut left_contact = 1.0_f32;
    let mut right_contact = 1.0_f32;

    for side in [-1.0_f32, 1.0_f32] {
        // Left foot swings on first half when `left_lead == true`, offset by 0.5 otherwise.
        let half_offset = if (side < 0.0) == params.left_lead {
            0.0_f32
        } else {
            0.5_f32
        };
        let u = (p + half_offset).rem_euclid(1.0);
        // Map u in [0, 1) to signed fraction in [-1, 1) centered at u = 0.5 (mid-swing at 0.0).
        let frac = 2.0 * u - 1.0;

        // Upstream `stairs12.py::stair_foot` swing progression & strike envelope:
        let go = smoother(frac, -0.54 - 0.192 * run, 0.502 + 0.18 * run);
        let strike = ease(frac, -0.522 - 0.205 * run, -0.193 - 0.074 * run)
            * (1.0 - ease(frac, 0.228 + 0.102 * run, 0.479 + 0.224 * run));
        let contact = (1.0 - strike).clamp(0.0, 1.0);

        // Smooth riser clearance loft (protects tread nosing with upstream 0.009 + 0.00118 margin).
        let clearance = abs_rise + 0.01018 + 0.035 * run;
        let bell = (PI * go).sin().max(0.0);
        let loft = (clearance * (0.45 + 0.55 * bell) * strike).clamp(0.0, 0.441);

        if side < 0.0 {
            left_lift = loft;
            left_contact = contact;
        } else {
            right_lift = loft;
            right_contact = contact;
        }

        // Leg kinematics: high hip flexion & knee fold on stair ascent, controlled lowering on descent.
        // Uses periodic `sin(u * TAU)` for the stance-to-swing sweep so `u = 0 == 1` is C1 continuous.
        let swing_arc = (PI * go).sin().max(0.0) * strike;
        let cycle_sweep = (u * TAU).sin();
        let thigh_pitch = if ascending {
            -(0.18 + 0.62 * slope_ratio) * swing_arc
                + (0.24 + 0.16 * slope_ratio) * cycle_sweep * (1.0 - 0.25 * strike)
        } else {
            -(0.10 + 0.28 * slope_ratio) * swing_arc + (0.14 + 0.10 * slope_ratio) * cycle_sweep
        };
        let knee_flex = if ascending {
            (0.24 + 0.85 * slope_ratio * swing_arc + 0.28 * contact * slope_ratio)
                .clamp(0.171, 2.358)
        } else {
            (0.22 + 0.52 * slope_ratio * swing_arc + 0.42 * contact * slope_ratio)
                .clamp(0.171, 2.358)
        };
        let foot_pitch = if ascending {
            (-0.18 * swing_arc + 0.24 * (1.0 - go) * strike).clamp(-0.23, 1.126)
        } else {
            (0.26 * swing_arc + 0.14 * contact * slope_ratio).clamp(-0.23, 1.126)
        };
        let toe_pitch = (-0.28 * (1.0 - go) * strike).clamp(-0.611, 0.164);
        let hip_abduction = -side * (0.04 + 0.03 * swing_arc);
        let hip_yaw_leg = side * (0.06 + 0.03 * run);

        set_leg_chain(
            &mut pose,
            q_hips,
            side,
            thigh_pitch,
            hip_yaw_leg,
            hip_abduction,
            knee_flex,
            foot_pitch,
            toe_pitch,
        );
    }

    // Contralateral arm swing with shin-guard lateral clearance (`stairs12.py::guard_shin`).
    let arm_amp = (0.70 + 0.35 * speed_norm + 0.20 * run) * emphasis;
    for side in [-1.0_f32, 1.0_f32] {
        let arm_phi = if (side > 0.0) == params.left_lead {
            phi
        } else {
            (phi + PI).rem_euclid(TAU)
        };
        let upper_pitch = (0.08 + 0.34 * arm_phi.cos() * arm_amp).clamp(-1.22, 0.73);
        let upper_roll = side * (0.14 + 0.07 * slope_ratio + 0.04 * arm_phi.sin().abs());
        let upper_yaw = -side * (0.08 - 0.10 * arm_phi.cos()) * arm_amp;
        let elbow_flex = -(0.38 + 0.45 * run + 0.22 * (1.0 - arm_phi.cos()) * 0.5) * emphasis;
        let wrist_pitch = -0.06 + 0.08 * (arm_phi - 0.4).cos();

        set_arm_chain(
            &mut pose,
            q_upper_chest_w,
            side,
            -side * 0.06 * arm_phi.cos(),
            side * 0.03 * arm_phi.sin(),
            upper_pitch,
            upper_yaw,
            upper_roll,
            elbow_flex,
            wrist_pitch,
        );
    }

    StairSample {
        pose,
        pelvis_offset,
        left_foot_lift_m: left_lift,
        right_foot_lift_m: right_lift,
        left_contact,
        right_contact,
        trunk_pitch_rad: trunk_pitch,
        phase_wrapped: p,
    }
}
