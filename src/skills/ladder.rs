//! Zero-allocation analytical 4-limb rung-locked periodic ladder climbing evaluator
//! ([`sample_ladder_climb`] / [`sample_ladder_climb_held`]).
//!
//! Coordinate frame: metres, `+Y` up, `+Z` forward (toward the ladder), `+X` actor right.
//!
//! Rung-lock periodicity contract:
//! - One cycle `phase` in `[0, 1)` climbs 2 rungs (`2 * rung_spacing_m`) along the ladder axis
//!   `e_lad = (0, cos(pitch), sin(pitch))`.
//! - Each limb uses the 1-periodic C2-continuous formula `-u + smoother(u, 0.56, 0.94) + 0.25`,
//!   which is strictly linear with slope `-2 * rung_spacing_m` during the 62% stance window
//!   (`u in [0, 0.56] U [0.94, 1.0]`), cancelling `cycle_displacement_m` to achieve `0.0 m`
//!   world-space rung slip.

use core::f32::consts::{PI, TAU};

use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};

use crate::held::{DEFAULT_KEY_WORDS, Held, KeyPacker, SteadyKey};
use crate::rig::{DEFAULT_ANKLE_HEIGHT_M, orient_yzx};
use crate::skills::kin::{
    ArmIkTarget, ease, palm_grip_offset_local, sanitize_f32, set_midline_chain, smoother,
    solve_arm_ik, solve_leg_ik, upper_chest_world_frame,
};
use crate::types::{JointId, Pose};

/// Climber pelvis anchor height in body-centered ladder space (metres).
const LADDER_HIPS_Y_M: f32 = 0.87;

/// Midpoint along the ladder axis between foot and hand rung centers (metres).
const LADDER_MID_RUNG_Y_M: f32 = 0.835;

/// Maximum combined vertical rung span plus peak cycle hand excursion (`k * S + 1.40 * S`)
/// that stays comfortably inside 4-limb IK reach across wide/deep/tilted ladders (metres).
const MAX_HAND_FOOT_EXCURSION_M: f32 = 1.36;

/// Phase lag applied to hands relative to feet so hands trail feet slightly while still gripping
/// the exact same discrete rung lattice via phase-lag compensation in `r_rel`.
const HAND_PHASE_LAG: f32 = 0.04;

/// Four-limb climbing gait coordination pattern.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum LadderCoordination {
    /// Contralateral diagonal pairing: left foot + right hand advance together,
    /// alternating half a cycle later with right foot + left hand (default).
    #[default]
    Diagonal,
    /// Homolateral lateral pairing: left foot + left hand alternate with right foot + right hand.
    Lateral,
}

/// Parameters for [`sample_ladder_climb`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LadderParams {
    /// Vertical distance between adjacent rungs in metres (default: `0.30`, clamped `[0.20, 0.42]`).
    pub rung_spacing_m: f32,
    /// Horizontal grip/foot span across the ladder in metres (default: `0.36`, clamped `[0.24, 0.54]`).
    pub ladder_width_m: f32,
    /// Horizontal `+Z` distance from climber pelvis plane to rung center plane in metres
    /// (default: `0.34`, clamped `[0.22, 0.48]`).
    pub ladder_z_m: f32,
    /// Ladder tilt from vertical in radians (`0.0` = vertical, `+` = tilted forward at top;
    /// default: `0.06`, clamped `[-0.08, 0.42]`).
    pub pitch_rad: f32,
    /// Signed climb speed along ladder axis in m/s (`> 0` ascending, `< 0` descending,
    /// `0` static rung hold; default: `0.60`, clamped `[-1.50, 1.50]`).
    pub climb_speed_mps: f32,
    /// Four-limb coordination mode (default: [`LadderCoordination::Diagonal`]).
    pub coordination: LadderCoordination,
    /// Whether the left foot leads at `phase = 0.0` (default: `true`).
    pub left_lead: bool,
}

impl Default for LadderParams {
    fn default() -> Self {
        Self {
            rung_spacing_m: 0.30,
            ladder_width_m: 0.36,
            ladder_z_m: 0.34,
            pitch_rad: 0.06,
            climb_speed_mps: 0.60,
            coordination: LadderCoordination::Diagonal,
            left_lead: true,
        }
    }
}

impl SteadyKey<DEFAULT_KEY_WORDS> for LadderParams {
    fn steady_key(&self) -> [u32; DEFAULT_KEY_WORDS] {
        // 7 words packed losslessly (< DEFAULT_KEY_WORDS = 16).
        let mut p = KeyPacker::<DEFAULT_KEY_WORDS>::new();
        p.push_f32(self.rung_spacing_m)
            .push_f32(self.ladder_width_m)
            .push_f32(self.ladder_z_m)
            .push_f32(self.pitch_rad)
            .push_f32(self.climb_speed_mps)
            .push_u32(match self.coordination {
                LadderCoordination::Diagonal => 0,
                LadderCoordination::Lateral => 1,
            })
            .push_bool(self.left_lead);
        p.finish()
    }
}

/// Output sample of [`sample_ladder_climb`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LadderSample {
    /// Periodic 22-joint body-centered pose (`phase` in `[0, 1)` is 1-periodic & C1 continuous).
    pub pose: Pose,
    /// Cumulative world displacement over `phase` within the current 2-rung cycle
    /// (`e_lad * (dir * 2 * rung_spacing_m * phase_wrapped)` when climbing, `Vec3::ZERO` when static).
    pub cycle_displacement_m: Vec3,
    /// Total displacement of one complete `phase: 0 -> 1` cycle (2 rungs).
    pub full_cycle_delta_m: Vec3,
    pub left_foot_contact: f32,
    pub right_foot_contact: f32,
    pub left_hand_contact: f32,
    pub right_hand_contact: f32,
    pub phase_wrapped: f32,
}

/// Frame-invariant ladder geometry and precomputed static hold pose for [`Held<LadderMemo>`].
#[derive(Debug, Clone, Copy)]
pub struct LadderMemo {
    rung_spacing: f32,
    foot_rung_center: f32,
    hand_rung_center: f32,
    ladder_width: f32,
    ladder_z: f32,
    pitch_rad: f32,
    e_lad: Vec3,
    n_lad: Vec3,
    dir_sign: f32,
    is_static: bool,
    sway_activity: f32,
    lead_sign: f32,
    coordination: LadderCoordination,
    left_lead: bool,
    full_cycle_delta_m: Vec3,
    base_hold_pose: Pose,
}

impl LadderMemo {
    /// Precomputes sanitized ladder geometry, exact discrete rung centers (`hand - foot = k * S`),
    /// unit frame axes, and the static 4-limb hold pose.
    pub fn new(params: &LadderParams) -> Self {
        let rung_spacing = sanitize_f32(params.rung_spacing_m, 0.30, 0.20, 0.42);
        let ladder_width = sanitize_f32(params.ladder_width_m, 0.36, 0.24, 0.54);
        let ladder_z = sanitize_f32(params.ladder_z_m, 0.34, 0.22, 0.48);
        let pitch_rad = sanitize_f32(params.pitch_rad, 0.06, -0.08, 0.42);
        let speed = sanitize_f32(params.climb_speed_mps, 0.60, -1.50, 1.50);

        let hand_rung_steps = ((MAX_HAND_FOOT_EXCURSION_M / rung_spacing) - 1.40)
            .floor()
            .max(2.0);
        let span = hand_rung_steps * rung_spacing;
        let foot_rung_center = LADDER_MID_RUNG_Y_M - 0.5 * span;
        let hand_rung_center = foot_rung_center + span;

        let (sin_p, cos_p) = pitch_rad.sin_cos();
        let e_lad = Vec3::new(0.0, cos_p, sin_p);
        let n_lad = Vec3::new(0.0, sin_p, -cos_p);
        let dir_sign = if speed >= 0.0 { 1.0_f32 } else { -1.0_f32 };
        let is_static = speed.abs() <= 1e-6;
        // Speed modulates phase rate externally, never rung spacing: any non-zero climb advances
        // an exact 2-rung displacement per cycle so slow climbs still grip discrete rungs.
        let sway_activity = if is_static {
            0.0
        } else {
            smoother(speed.abs(), 0.0, 0.12)
        };
        let lead_sign = if params.left_lead { 1.0_f32 } else { -1.0_f32 };
        let full_cycle_delta_m = if is_static {
            Vec3::ZERO
        } else {
            e_lad * (dir_sign * 2.0 * rung_spacing)
        };

        let mut memo = Self {
            rung_spacing,
            foot_rung_center,
            hand_rung_center,
            ladder_width,
            ladder_z,
            pitch_rad,
            e_lad,
            n_lad,
            dir_sign,
            is_static,
            sway_activity,
            lead_sign,
            coordination: params.coordination,
            left_lead: params.left_lead,
            full_cycle_delta_m,
            base_hold_pose: Pose::default(),
        };

        if is_static {
            memo.base_hold_pose = eval_ladder_pose_raw(&memo, 0.0).0;
        }
        memo
    }
}

/// Evaluates the periodic rung-locked kinematic pose and 4-limb contact weights at wrapped
/// `p in [0, 1)`.
#[inline]
fn eval_ladder_pose_raw(memo: &LadderMemo, p: f32) -> (Pose, [f32; 4]) {
    let phi = p * TAU;
    let m = if memo.is_static { 0.0_f32 } else { 1.0_f32 };
    let sway_a = memo.sway_activity;
    let sigma = memo.dir_sign;
    let two_s = 2.0 * memo.rung_spacing;

    // Compensate body-to-ladder Z for deeper, tilted, or wider ladders so both upper
    // and lower rungs remain comfortably inside arm and leg IK reach with zero slip.
    let width_extra = (memo.ladder_width - 0.36).max(0.0);
    let z_bias = ((memo.ladder_z - 0.28) * 0.85 + memo.pitch_rad * 0.17 + width_extra * 0.28)
        .clamp(-0.05, 0.30);

    // Pelvis sway and fore-aft breathing synchronized to the 2-rung cycle.
    let x_hips = memo.lead_sign * 0.022 * phi.sin() * sway_a;
    let y_hips = LADDER_HIPS_Y_M + 0.010 * (2.0 * phi).cos() * sway_a;
    let z_hips = z_bias + 0.012 * (2.0 * phi).cos() * sway_a;

    let hip_pitch = memo.pitch_rad * 0.80 + 0.04;
    let hip_yaw = -memo.lead_sign * 0.055 * phi.cos() * sway_a;
    let hip_roll = memo.lead_sign * 0.040 * phi.sin() * sway_a;

    let trunk_pitch = memo.pitch_rad + 0.16;
    let chest_yaw = memo.lead_sign * 0.045 * phi.cos() * sway_a;
    let chest_roll = -memo.lead_sign * 0.028 * phi.sin() * sway_a;

    let head_pitch = if sigma > 0.0 {
        -0.22 * sway_a + memo.pitch_rad * 0.3
    } else {
        0.20 * sway_a + memo.pitch_rad * 0.3
    };
    let head_yaw = memo.lead_sign * 0.030 * phi.cos() * sway_a;

    let mut pose = Pose {
        root_pos: Vec3::new(x_hips, y_hips, z_hips),
        rotations: [Quat::IDENTITY; JointId::COUNT],
    };

    let q_hips = orient_yzx(hip_pitch, hip_yaw, hip_roll);
    let q_upper_chest_w = orient_yzx(trunk_pitch, chest_yaw, chest_roll);
    let q_head_w = orient_yzx(head_pitch, head_yaw, 0.0);
    let (q_hips, q_upper_chest_w) = set_midline_chain(&mut pose, q_hips, q_upper_chest_w, q_head_w);

    // Phase offsets guarantee >= 2 limbs have contact == 1.0 at every instant:
    // Diagonal: (LF=0.00, RH=0.04) vs (RF=0.50, LH=0.54).
    // Lateral:  (LF=0.00, LH=0.04) vs (RF=0.50, RH=0.54).
    // Hands add `+ HAND_PHASE_LAG` inside `r_rel` so `HAND_PHASE_LAG` cancels out identically
    // in world space, placing all 4 limbs on the exact same discrete rung lattice.
    let lead_shift = if memo.left_lead { 0.0_f32 } else { 0.5_f32 };
    let lf_off = lead_shift;
    let rf_off = (0.5 + lead_shift).rem_euclid(1.0);
    let (lh_off, rh_off) = match memo.coordination {
        LadderCoordination::Diagonal => (
            (0.5 + HAND_PHASE_LAG + lead_shift).rem_euclid(1.0),
            (HAND_PHASE_LAG + lead_shift).rem_euclid(1.0),
        ),
        LadderCoordination::Lateral => (
            (HAND_PHASE_LAG + lead_shift).rem_euclid(1.0),
            (0.5 + HAND_PHASE_LAG + lead_shift).rem_euclid(1.0),
        ),
    };

    // Rung plane reference anchored at pelvis height so tilted ladders remain comfortably
    // reachable across the full `pitch_rad in [-0.08, 0.42]` range.
    let rung_origin = Vec3::new(0.0, LADDER_HIPS_Y_M, memo.ladder_z);

    // --- Feet (LF, RF) ---
    let foot_x_mag = 0.36 * memo.ladder_width;
    let mut foot_contacts = [1.0_f32; 2];

    for (idx, (side, delta, static_stagger)) in
        [(-1.0_f32, lf_off, -0.5_f32), (1.0_f32, rf_off, 0.5_f32)]
            .into_iter()
            .enumerate()
    {
        let u = (p + delta).rem_euclid(1.0);
        let g = smoother(u, 0.56, 0.94);
        let swing_env = ease(u, 0.55, 0.63) * (1.0 - ease(u, 0.87, 0.95));
        let contact = if memo.is_static {
            1.0
        } else {
            (1.0 - swing_env).clamp(0.0, 1.0)
        };
        foot_contacts[idx] = contact;

        // Centered periodic rung coordinate: `-u + g(u) + 0.25` spans `[-0.31, +0.31]`,
        // with exact slope `-1` across the 62% stance window (`g(u) in {0, 1}`).
        let r_rel = memo.foot_rung_center
            + m * sigma * two_s * (-u + g + 0.25)
            + (1.0 - m) * (static_stagger * memo.rung_spacing);

        let sin_g = (PI * g).sin();
        let d_perp = 0.088 * m * (sin_g * sin_g);

        // Forefoot rests on the rung, placing the ankle 0.075 m behind the rung centerline.
        let ankle_pos = rung_origin
            + memo.e_lad * (r_rel - LADDER_HIPS_Y_M)
            + memo.n_lad * (0.075 + d_perp)
            + Vec3::X * (side * foot_x_mag);

        // Foot stays level during stance (constant toe offset -> zero ankle height drift),
        // dipping slightly only during swing clearance.
        let foot_pitch = 0.14 * m * (sin_g * sin_g);

        solve_leg_ik(
            &mut pose,
            q_hips,
            side,
            (ankle_pos.x, ankle_pos.z),
            ankle_pos.y - DEFAULT_ANKLE_HEIGHT_M,
            0.0,
            0.17,
            foot_pitch,
            side * 0.05,
            0.0,
        );
    }

    // --- Hands (LH, RH) ---
    let (uc_pos, _) = upper_chest_world_frame(&pose);
    let hand_x_mag = 0.50 * memo.ladder_width;
    let mut hand_contacts = [1.0_f32; 2];

    for (idx, (side, delta, static_stagger)) in
        [(-1.0_f32, lh_off, -0.5_f32), (1.0_f32, rh_off, 0.5_f32)]
            .into_iter()
            .enumerate()
    {
        let u = (p + delta).rem_euclid(1.0);
        let g = smoother(u, 0.56, 0.94);
        let swing_env = ease(u, 0.55, 0.63) * (1.0 - ease(u, 0.87, 0.95));
        let contact = if memo.is_static {
            1.0
        } else {
            (1.0 - swing_env).clamp(0.0, 1.0)
        };
        hand_contacts[idx] = contact;

        let r_rel = memo.hand_rung_center
            + m * sigma * two_s * (-u + g + 0.25 + HAND_PHASE_LAG)
            + (1.0 - m) * (static_stagger * memo.rung_spacing);

        let sin_g = (PI * g).sin();
        let d_perp = 0.088 * m * (sin_g * sin_g);

        let grip_pos = rung_origin
            + memo.e_lad * (r_rel - LADDER_HIPS_Y_M)
            + memo.n_lad * d_perp
            + Vec3::X * (side * hand_x_mag);

        // Constant rung-gripping palm orientation during stance ensures both wrist FK and
        // palm-grip world position track the rung with zero drift.
        let q_hand_target = orient_yzx(-1.15 - memo.pitch_rad * 0.4, 0.0, side * 0.08);
        let wrist_target = grip_pos - q_hand_target * palm_grip_offset_local(side);

        solve_arm_ik(
            &mut pose,
            q_upper_chest_w,
            uc_pos,
            ArmIkTarget {
                side,
                wrist_world: wrist_target,
                hand_world_rot: q_hand_target,
                elbow_pole_local: Vec3::new(side * 0.62, -0.62, -0.48),
                weight: 1.0,
            },
        );
    }

    (
        pose,
        [
            foot_contacts[0],
            foot_contacts[1],
            hand_contacts[0],
            hand_contacts[1],
        ],
    )
}

#[inline]
fn eval_ladder_from_memo(memo: &LadderMemo, phase: f32) -> LadderSample {
    let p = if phase.is_finite() {
        let wrapped = phase.rem_euclid(1.0);
        if wrapped.is_finite() { wrapped } else { 0.0 }
    } else {
        0.0
    };

    let (pose, contacts) = if memo.is_static {
        (memo.base_hold_pose, [1.0, 1.0, 1.0, 1.0])
    } else {
        eval_ladder_pose_raw(memo, p)
    };

    LadderSample {
        pose,
        cycle_displacement_m: memo.full_cycle_delta_m * p,
        full_cycle_delta_m: memo.full_cycle_delta_m,
        left_foot_contact: contacts[0],
        right_foot_contact: contacts[1],
        left_hand_contact: contacts[2],
        right_hand_contact: contacts[3],
        phase_wrapped: p,
    }
}

/// Evaluates 4-limb rung-locked periodic ladder climbing at normalized `phase` in `[0.0, 1.0)`.
pub fn sample_ladder_climb(params: &LadderParams, phase: f32) -> LadderSample {
    let memo = LadderMemo::new(params);
    eval_ladder_from_memo(&memo, phase)
}

/// Memoized variant of [`sample_ladder_climb`] caching sanitized ladder geometry and static
/// hold posture in [`Held<LadderMemo>`].
pub fn sample_ladder_climb_held(
    params: &LadderParams,
    phase: f32,
    held: &mut Held<LadderMemo>,
) -> LadderSample {
    let memo = held.get_or_compute(params, LadderMemo::new);
    eval_ladder_from_memo(memo, phase)
}
