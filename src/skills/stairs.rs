//! Zero-allocation analytical stair ascent and descent evaluator ported from
//! Ajian Motion `v6.5.0` `skills65/engine/stairs12.py`.
//!
//! Evaluates one periodic 2-step stair cycle (`phase` in `[0, 1)`, C1 continuous across
//! the wrap boundary) with IK-grounded stance feet, tread/riser clearance, ascent/descent
//! trunk lean, and alternating arm counterbalance.

use core::f32::consts::{PI, TAU};

use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::held::{DEFAULT_KEY_WORDS, Held, KeyPacker, SteadyKey};
use crate::rig::orient_yzx;
use crate::skills::kin::{
    ease, mix, sanitize_f32, set_arm_chain, set_midline_chain, smoother, solve_leg_ik,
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
    /// Left foot vertical clearance lift above the support plane (metres).
    pub left_foot_lift_m: f32,
    /// Right foot vertical clearance lift above the support plane (metres).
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

impl SteadyKey<DEFAULT_KEY_WORDS> for StairParams {
    fn steady_key(&self) -> [u32; DEFAULT_KEY_WORDS] {
        let mut p = KeyPacker::<DEFAULT_KEY_WORDS>::new();
        p.push_f32(self.tread_m)
            .push_f32(self.rise_m)
            .push_f32(self.speed_mps)
            .push_f32(self.run_blend)
            .push_u32(u32::from(self.skip))
            .push_bool(self.left_lead)
            .push_f32(self.assertive)
            .push_f32(self.emphasis);
        p.finish()
    }
}

/// Phase-invariant stair geometry cached in [`Held<StairMemo>`] across steady parameter windows.
#[derive(Debug, Clone, Copy)]
pub struct StairMemo {
    run: f32,
    left_lead: bool,
    lead_sign: f32,
    emphasis: f32,
    ascending: bool,
    slope_ratio: f32,
    base_lean: f32,
    sway_amp: f32,
    clearance: f32,
    stride_half: f32,
    arm_amp: f32,
    head_pitch: f32,
    shift_z_base: f32,
    vertical_base: f32,
    vertical_amp: f32,
}

impl StairMemo {
    /// Precomputes phase-invariant stair terms from `params`.
    #[inline]
    pub fn new(params: &StairParams) -> Self {
        let tread = sanitize_f32(params.tread_m, 0.31, 0.249, 0.463);
        let rise = sanitize_f32(params.rise_m, 0.176, -0.232, 0.232);
        let speed = sanitize_f32(params.speed_mps, 1.154, 0.688, 3.15);
        let run = sanitize_f32(params.run_blend, 0.0, 0.0, 1.0);
        let skip = if params.skip >= 2 { 2.0_f32 } else { 1.0_f32 };
        let assertive = sanitize_f32(params.assertive, 0.71, 0.0, 1.0);
        let emphasis = sanitize_f32(params.emphasis, 1.0, 0.0, 1.3);

        let lead_sign = if params.left_lead { 1.0_f32 } else { -1.0_f32 };
        let step_rise = rise * skip;
        let abs_rise = step_rise.abs();
        let ascending = step_rise >= 0.0;
        let slope_ratio = (abs_rise / (tread * skip).max(0.1)).clamp(0.0, 1.2);
        let speed_norm = ((speed - 0.688) / (3.15 - 0.688)).clamp(0.0, 1.0);

        let base_lean = if ascending {
            (0.08 + 0.36 * slope_ratio + 0.10 * run + 0.04 * assertive).clamp(0.0, 0.482)
        } else {
            (0.03 + 0.10 * slope_ratio + 0.08 * run).clamp(-0.047, 0.32)
        };
        let sway_amp = (0.022 + 0.012 * slope_ratio) * (1.0 - 0.25 * run);
        let head_pitch = if ascending {
            (0.10 + 0.18 * slope_ratio).clamp(-0.021, 0.421)
        } else {
            (0.18 + 0.22 * slope_ratio).clamp(-0.021, 0.421)
        };
        let clearance = (abs_rise + 0.01018 + 0.035 * run).clamp(0.0, 0.441);
        let stride_half = (0.42 * tread * skip).clamp(0.08, 0.24);
        let arm_amp = (0.70 + 0.35 * speed_norm + 0.20 * run) * emphasis;

        Self {
            run,
            left_lead: params.left_lead,
            lead_sign,
            emphasis,
            ascending,
            slope_ratio,
            base_lean,
            sway_amp,
            clearance,
            stride_half,
            arm_amp,
            head_pitch,
            shift_z_base: mix(0.029, 0.085, run),
            vertical_base: -(0.045 + 0.14 * abs_rise),
            vertical_amp: 0.016 + 0.032 * abs_rise,
        }
    }
}

fn sample_stair_from_memo(memo: &StairMemo, phase: f32) -> StairSample {
    let run = memo.run;
    let lead_sign = memo.lead_sign;
    let emphasis = memo.emphasis;
    let ascending = memo.ascending;
    let slope_ratio = memo.slope_ratio;

    let p = if phase.is_finite() {
        phase.rem_euclid(1.0)
    } else {
        0.0
    };
    let phi = p * TAU;

    let trunk_pitch = memo.base_lean + (0.025 + 0.015 * run) * (2.0 * phi - 0.35).cos() * emphasis;
    let hip_pitch = (trunk_pitch * 0.68 - 0.042 + 0.146 * run).clamp(-0.233, 0.341);

    // Midline sway, yaw, and roll (odd harmonics negate cleanly across half-cycle).
    let sway = lead_sign * memo.sway_amp * (phi - 0.15).sin();
    let vertical_osc =
        memo.vertical_base + memo.vertical_amp * (2.0 * phi - 0.40).cos() - 0.012 * run;
    let shift_z = memo.shift_z_base + 0.018 * (2.0 * phi).sin();

    let pelvis_offset = Vec3::new(sway, vertical_osc, shift_z);

    let hip_yaw = -lead_sign * (0.09 + 0.05 * slope_ratio) * (phi - 0.10).cos() * emphasis;
    let hip_roll = lead_sign * (0.055 + 0.045 * slope_ratio) * (phi + 0.25).sin() * emphasis;
    let chest_yaw = lead_sign * (0.075 + 0.055 * run) * (phi - 0.28).cos() * emphasis;
    let chest_roll = -lead_sign * (0.040 + 0.025 * slope_ratio) * (phi + 0.15).sin() * emphasis;
    let head_yaw = lead_sign * 0.035 * (phi - 0.5).cos();

    let mut pose = Pose {
        root_pos: Vec3::new(0.0, DEFAULT_HIPS_Y_M, 0.0) + pelvis_offset,
        rotations: [glam::Quat::IDENTITY; crate::types::JointId::COUNT],
    };

    let q_hips = orient_yzx(hip_pitch, hip_yaw, hip_roll);
    let q_upper_chest_w = orient_yzx(trunk_pitch, chest_yaw, chest_roll);
    let q_head_w = orient_yzx(memo.head_pitch, head_yaw, -chest_roll * 0.4);
    let (q_hips, q_upper_chest_w) = set_midline_chain(&mut pose, q_hips, q_upper_chest_w, q_head_w);

    // Per-leg IK-grounded swing and riser-clearance trajectory matching `stairs12.py::stair_foot`.
    let mut left_lift = 0.0_f32;
    let mut right_lift = 0.0_f32;
    let mut left_contact = 1.0_f32;
    let mut right_contact = 1.0_f32;

    for side in [-1.0_f32, 1.0_f32] {
        let half_offset = if (side < 0.0) == memo.left_lead {
            0.0_f32
        } else {
            0.5_f32
        };
        let u = (p + half_offset).rem_euclid(1.0);
        let frac = 2.0 * u - 1.0;

        // Upstream `stairs12.py::stair_foot` swing progression & strike envelope.
        let go = smoother(frac, -0.54 - 0.192 * run, 0.502 + 0.18 * run);
        let strike = ease(frac, -0.522 - 0.205 * run, -0.193 - 0.074 * run)
            * (1.0 - ease(frac, 0.228 + 0.102 * run, 0.479 + 0.224 * run));
        let contact = (1.0 - strike).clamp(0.0, 1.0);

        let sin_go = (PI * go).sin();
        let bell = sin_go * sin_go;
        let loft = memo.clearance * (0.45 + 0.55 * bell) * strike;

        if side < 0.0 {
            left_lift = loft;
            left_contact = contact;
        } else {
            right_lift = loft;
            right_contact = contact;
        }

        // Periodic fore-aft foot placement so `u = 0 == 1` is C1 continuous.
        let ankle_x = side * (0.090 + 0.014 * strike);
        let ankle_z = shift_z - memo.stride_half * (u * TAU).sin();
        let foot_pitch = if ascending {
            (-0.14 * bell + 0.18 * (1.0 - go)) * strike
        } else {
            0.20 * bell * strike
        };
        let toe_pitch = (-0.22 * (1.0 - go) * strike).clamp(-0.611, 0.164);
        let foot_yaw = side * (0.06 + 0.03 * run);
        let pole_outward_x = 0.14 + 0.06 * strike;

        solve_leg_ik(
            &mut pose,
            q_hips,
            side,
            (ankle_x, ankle_z),
            0.0,
            loft,
            pole_outward_x,
            foot_pitch,
            foot_yaw,
            toe_pitch,
        );
    }

    // Contralateral arm swing with C1-smooth shin-guard lateral clearance (`stairs12.py::guard_shin`).
    let arm_amp = memo.arm_amp;
    for side in [-1.0_f32, 1.0_f32] {
        let arm_phi = if (side > 0.0) == memo.left_lead {
            phi
        } else {
            (phi + PI).rem_euclid(TAU)
        };
        let sin_arm = arm_phi.sin();
        let pitch_amp = (0.34 * arm_amp).clamp(0.0, 0.65);
        let upper_pitch = 0.08 + pitch_amp * arm_phi.cos();
        let upper_roll = side * (0.14 + 0.07 * slope_ratio + 0.04 * sin_arm * sin_arm);
        let upper_yaw = -side * (0.08 - 0.10 * arm_phi.cos()) * arm_amp;
        let elbow_flex = -(0.38 + 0.45 * run + 0.22 * (1.0 - arm_phi.cos()) * 0.5) * emphasis;
        let wrist_pitch = -0.06 + 0.08 * (arm_phi - 0.4).cos();

        set_arm_chain(
            &mut pose,
            q_upper_chest_w,
            side,
            -side * 0.06 * arm_phi.cos(),
            side * 0.03 * sin_arm,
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

/// Evaluates an analytical, zero-allocation stair ascent/descent pose at cycle `phase`.
///
/// `phase` is periodic with period `1.0` (one left step + one right step) and C1 continuous
/// across `phase = 0.0 == 1.0`. Planted feet (`contact == 1`) are IK-grounded to the support
/// plane with zero floor penetration. Non-finite inputs are safely sanitized.
pub fn sample_stair_phase(params: &StairParams, phase: f32) -> StairSample {
    let memo = StairMemo::new(params);
    sample_stair_from_memo(&memo, phase)
}

/// Evaluates a stair ascent/descent pose with zero-allocation [`Held<StairMemo>`] memoization
/// across steady [`StairParams`] windows.
///
/// Output is bit-for-bit identical to [`sample_stair_phase`].
pub fn sample_stair_phase_held(
    params: &StairParams,
    phase: f32,
    held: &mut Held<StairMemo>,
) -> StairSample {
    let memo = held.get_or_compute(params, StairMemo::new);
    sample_stair_from_memo(memo, phase)
}
