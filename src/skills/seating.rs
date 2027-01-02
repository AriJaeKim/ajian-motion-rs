//! Zero-allocation analytical seating skill (`sit_down`, `seated_idle`, `stand_up`),
//! stateful [`SeatingState`] controller, and [`blend_seating_with_gait`] transition helper.
//!
//! Coordinate frame: metres, `+Y` up, `+Z` forward, `+X` actor right.
//!
//! Continuity contract:
//! - `sample_sit_down(p, 1.0).pose == sample_seated_idle(p, 0.0).pose == sample_stand_up(p, 0.0).pose`
//!   bit-for-bit with zero first-derivative jump across phase handoffs.
//! - `sample_seated_idle` reuses the pre-solved `SeatingMemo::base_seated_pose` leg IK so
//!   steady seated idle performs zero leg IK solves and zero heap allocations.

use core::f32::consts::{PI, TAU};

use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};

use crate::held::{DEFAULT_KEY_WORDS, Held, KeyPacker, SteadyKey};
use crate::rig::{DEFAULT_ANKLE_HEIGHT_M, RestRig, orient_yzx};
use crate::skills::kin::{
    ArmIkTarget, mix, qtime_sign_continuity, sanitize_f32, sanitize_quat, set_midline_chain,
    smooth_min, smoother, solve_arm_ik, solve_leg_ik, upper_chest_world_frame,
};
use crate::types::{DEFAULT_HIPS_Y_M, JointId, Pose};

/// Vertical distance from seat top surface to [`JointId::Hips`] center in metres.
const SEAT_PELVIS_CUSHION_M: f32 = 0.065;

/// Default standing ankle lateral half-width in metres.
const STAND_ANKLE_X_M: f32 = 0.091;

/// Seated hand/forearm rest placement.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SeatedArmPose {
    /// Hands rest relaxed on mid-thighs (default).
    #[default]
    Lap,
    /// Forearms rest on lateral chair armrests (`height_above_seat_m` clamped `[0.12, 0.34]`,
    /// `half_span_m` clamped `[0.18, 0.36]`).
    Armrest {
        height_above_seat_m: f32,
        half_span_m: f32,
    },
    /// Forward-attentive posture with wrists resting near knees.
    Knees,
}

/// Parameters for [`sample_sit_down`], [`sample_seated_idle`], and [`sample_stand_up`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SeatingParams {
    /// Seat top surface height above `floor_y_m` in metres (default: `0.46`, clamped `[0.24, 0.78]`).
    pub seat_height_m: f32,
    /// Ground elevation under the feet in metres (default: `0.0`, clamped `[-4.0, 4.0]`).
    pub floor_y_m: f32,
    /// Seated hip Z anchor relative to standing entry origin (`< 0` shifts backward onto seat;
    /// default: `-0.22`, clamped `[-0.36, 0.05]`).
    pub seat_back_z_m: f32,
    /// Seated ankle Z plant target relative to standing origin (default: `0.04`, clamped
    /// `[-0.22, 0.28]` and further bounded against `seat_back_z_m` within the seated leg-reach
    /// envelope so ankles remain grounded without hyperextension).
    pub foot_plant_z_m: f32,
    /// Half-width `|x|` of planted ankles in metres (default: `0.105`, clamped `[0.065, 0.24]`).
    pub stance_width_m: f32,
    /// Steady seated trunk pitch in radians (`+` forward lean, `-` backrest recline;
    /// default: `0.04`, clamped `[-0.38, 0.55]`).
    pub torso_lean_rad: f32,
    /// Seated arm rest placement (default: [`SeatedArmPose::Lap`]).
    pub arm_pose: SeatedArmPose,
    /// Seated idle breathing frequency in Hz (default: `0.23`, clamped `[0.0, 0.80]`).
    pub breath_rate_hz: f32,
    /// Postural weight-transfer emphasis (default: `1.0`, clamped `[0.40, 1.40]`).
    pub emphasis: f32,
}

impl Default for SeatingParams {
    fn default() -> Self {
        Self {
            seat_height_m: 0.46,
            floor_y_m: 0.0,
            seat_back_z_m: -0.22,
            foot_plant_z_m: 0.04,
            stance_width_m: 0.105,
            torso_lean_rad: 0.04,
            arm_pose: SeatedArmPose::Lap,
            breath_rate_hz: 0.23,
            emphasis: 1.0,
        }
    }
}

impl SteadyKey<DEFAULT_KEY_WORDS> for SeatingParams {
    fn steady_key(&self) -> [u32; DEFAULT_KEY_WORDS] {
        // 11 words packed losslessly (< DEFAULT_KEY_WORDS = 16).
        let mut p = KeyPacker::<DEFAULT_KEY_WORDS>::new();
        p.push_f32(self.seat_height_m)
            .push_f32(self.floor_y_m)
            .push_f32(self.seat_back_z_m)
            .push_f32(self.foot_plant_z_m)
            .push_f32(self.stance_width_m)
            .push_f32(self.torso_lean_rad);
        match self.arm_pose {
            SeatedArmPose::Lap => {
                p.push_u32(0).push_u32(0).push_u32(0);
            }
            SeatedArmPose::Armrest {
                height_above_seat_m,
                half_span_m,
            } => {
                p.push_u32(1)
                    .push_f32(height_above_seat_m)
                    .push_f32(half_span_m);
            }
            SeatedArmPose::Knees => {
                p.push_u32(2).push_u32(0).push_u32(0);
            }
        }
        p.push_f32(self.breath_rate_hz).push_f32(self.emphasis);
        p.finish()
    }
}

/// Active phase of the continuous seating state machine.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum SeatingPhase {
    /// Standing-to-seated transition (`u` in `[0.0, 1.0]`).
    SitDown { u: f32 },
    /// Continuous seated idle at elapsed seconds `t_s >= 0.0`.
    SeatedIdle { t_s: f32 },
    /// Seated-to-standing transition (`u` in `[0.0, 1.0]`).
    StandUp { u: f32 },
}

/// Per-frame output of seating evaluators.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SeatingSample {
    pub pose: Pose,
    /// Ischial seat support contact weight in `[0.0, 1.0]`.
    pub seat_contact: f32,
    /// Left foot floor contact weight in `[0.0, 1.0]`.
    pub left_foot_contact: f32,
    /// Right foot floor contact weight in `[0.0, 1.0]`.
    pub right_foot_contact: f32,
    /// Smooth `[0.0, 1.0]` override weight against locomotion (`0.0` standing gait, `1.0` seated).
    pub gait_blend_weight: f32,
    /// World pelvis Y height in metres.
    pub hip_height_m: f32,
    /// Thoracic forward pitch in radians.
    pub trunk_pitch_rad: f32,
}

/// Frame-invariant seating geometry and pre-solved base seated pose for [`Held`].
#[derive(Debug, Clone, Copy)]
pub struct SeatingMemo {
    seat_height: f32,
    floor_y: f32,
    seat_back_z: f32,
    foot_plant_z: f32,
    stance_width: f32,
    torso_lean: f32,
    arm_pose: SeatedArmPose,
    breath_rate_hz: f32,
    emphasis: f32,
    y_stand: f32,
    y_seat: f32,
    peak_bow_sit: f32,
    peak_bow_stand: f32,
    hip_pitch_seated: f32,
    head_pitch_seated: f32,
    step_lift_scale: f32,
    base_seated_pose: Pose,
}

impl SeatingMemo {
    /// Precomputes sanitized seating geometry and the exact seated base pose (including leg
    /// and arm IK) so steady `seated_idle` skips both leg IK passes.
    pub fn new(params: &SeatingParams) -> Self {
        let seat_height = sanitize_f32(params.seat_height_m, 0.46, 0.24, 0.78);
        let floor_y = sanitize_f32(params.floor_y_m, 0.0, -4.0, 4.0);
        let seat_back_z = sanitize_f32(params.seat_back_z_m, -0.22, -0.36, 0.05);
        let raw_foot_plant_z = sanitize_f32(params.foot_plant_z_m, 0.04, -0.22, 0.28);
        let stance_width = sanitize_f32(params.stance_width_m, 0.105, 0.065, 0.24);
        let torso_lean = sanitize_f32(params.torso_lean_rad, 0.04, -0.38, 0.55);
        let breath_rate_hz = sanitize_f32(params.breath_rate_hz, 0.23, 0.0, 0.80);
        let emphasis = sanitize_f32(params.emphasis, 1.0, 0.40, 1.40);
        let arm_pose = match params.arm_pose {
            SeatedArmPose::Lap => SeatedArmPose::Lap,
            SeatedArmPose::Armrest {
                height_above_seat_m,
                half_span_m,
            } => SeatedArmPose::Armrest {
                height_above_seat_m: sanitize_f32(height_above_seat_m, 0.22, 0.12, 0.34),
                half_span_m: sanitize_f32(half_span_m, 0.25, 0.18, 0.36),
            },
            SeatedArmPose::Knees => SeatedArmPose::Knees,
        };

        let y_stand = floor_y + DEFAULT_HIPS_Y_M;
        let y_seat = smooth_min(
            floor_y + seat_height + SEAT_PELVIS_CUSHION_M,
            y_stand - 0.045,
            0.015,
        );
        // Clamp `foot_plant_z` inside the physically reachable seated hip-to-ankle span so
        // extreme `seat_back_z` + `foot_plant_z` + tall `seat_height` combinations never pull
        // feet off their planted target.
        let dy_seated = (y_seat - (floor_y + DEFAULT_ANKLE_HEIGHT_M)).max(0.0);
        let dx_seated = (stance_width - 0.078).abs();
        let max_dz = (0.815_f32 * 0.815_f32 - dy_seated * dy_seated - dx_seated * dx_seated)
            .max(0.04 * 0.04)
            .sqrt();
        let foot_plant_z = raw_foot_plant_z.clamp(seat_back_z - max_dz, seat_back_z + max_dz);
        let drop_norm = ((y_stand - y_seat) / 0.42).clamp(0.05, 1.35);
        let peak_bow_sit = (0.30 + 0.26 * drop_norm) * emphasis;
        let peak_bow_stand = 1.18 * peak_bow_sit;
        let hip_pitch_seated = -0.14 + 0.55 * torso_lean;
        let head_pitch_seated = 0.15 * torso_lean;

        let dx = stance_width - STAND_ANKLE_X_M;
        let dz = foot_plant_z;
        let step_dist = (dx * dx + dz * dz).sqrt();
        let step_lift_scale = smoother(step_dist, 0.015, 0.08);

        let mut memo = Self {
            seat_height,
            floor_y,
            seat_back_z,
            foot_plant_z,
            stance_width,
            torso_lean,
            arm_pose,
            breath_rate_hz,
            emphasis,
            y_stand,
            y_seat,
            peak_bow_sit,
            peak_bow_stand,
            hip_pitch_seated,
            head_pitch_seated,
            step_lift_scale,
            base_seated_pose: Pose::default(),
        };

        // Pre-solve exact seated pose at sit_down(u = 1.0) so `sit_down(1.0)`, `seated_idle(0.0)`,
        // and `stand_up(0.0)` share the exact same bit-for-bit seated posture.
        memo.base_seated_pose = eval_sit_down_from_memo(&memo, 1.0).pose;
        memo
    }

    #[inline]
    fn seated_arm_target(&self, side: f32, hip_y: f32, hip_z: f32) -> (Vec3, Quat, Vec3) {
        let s = if side < 0.0 { -1.0_f32 } else { 1.0_f32 };
        match self.arm_pose {
            SeatedArmPose::Lap => (
                Vec3::new(s * 0.11, hip_y + 0.09, hip_z + 0.22),
                orient_yzx(-0.22, -s * 0.18, s * 0.10),
                Vec3::new(s * 0.55, -0.58, -0.60),
            ),
            SeatedArmPose::Armrest {
                height_above_seat_m,
                half_span_m,
            } => (
                Vec3::new(
                    s * half_span_m,
                    self.floor_y + self.seat_height + height_above_seat_m,
                    hip_z + 0.14,
                ),
                orient_yzx(-0.28, -s * 0.06, s * 0.08),
                Vec3::new(s * 0.72, -0.45, -0.52),
            ),
            SeatedArmPose::Knees => (
                Vec3::new(s * 0.12, hip_y + 0.06, hip_z + 0.34),
                orient_yzx(-0.32, -s * 0.12, s * 0.06),
                Vec3::new(s * 0.58, -0.52, -0.62),
            ),
        }
    }
}

#[inline]
fn standing_neutral_wrist(side: f32, floor_y: f32) -> Vec3 {
    let rig = RestRig::default();
    let (sh, ua, la, hand) = if side < 0.0 {
        (
            JointId::LeftShoulder,
            JointId::LeftUpperArm,
            JointId::LeftLowerArm,
            JointId::LeftHand,
        )
    } else {
        (
            JointId::RightShoulder,
            JointId::RightUpperArm,
            JointId::RightLowerArm,
            JointId::RightHand,
        )
    };
    Vec3::new(0.0, floor_y + DEFAULT_HIPS_Y_M, 0.0)
        + rig.offset(JointId::Spine)
        + rig.offset(JointId::Chest)
        + rig.offset(JointId::UpperChest)
        + rig.offset(sh)
        + rig.offset(ua)
        + rig.offset(la)
        + rig.offset(hand)
}

#[inline]
fn slerp_shortest(a: Quat, b: Quat, t: f32) -> Quat {
    let a = sanitize_quat(a);
    let b = qtime_sign_continuity(a, b);
    sanitize_quat(a.slerp(b, t))
}

#[inline]
fn eval_sit_down_from_memo(memo: &SeatingMemo, u_raw: f32) -> SeatingSample {
    let u = sanitize_f32(u_raw, 0.0, 0.0, 1.0);
    let w_gait = smoother(u, 0.0, 1.0);
    let descent = smoother(u, 0.16, 0.84);
    let settle = -0.011 * memo.emphasis * smoother(u, 0.68, 0.82) * (1.0 - smoother(u, 0.83, 0.98));

    let hip_y = mix(memo.y_stand, memo.y_seat, descent) + settle;
    let hip_z = memo.seat_back_z * smoother(u, 0.12, 0.84);

    let bow_pulse = smoother(u, 0.08, 0.46) * (1.0 - smoother(u, 0.54, 0.96));
    let settle_lean = smoother(u, 0.48, 0.98);
    let trunk_pitch = memo.peak_bow_sit * bow_pulse + memo.torso_lean * settle_lean;
    let hip_pitch = 0.44 * memo.peak_bow_sit * bow_pulse + memo.hip_pitch_seated * settle_lean;
    let head_pitch = -0.18 * bow_pulse + memo.head_pitch_seated * settle_lean;

    let mut pose = Pose {
        root_pos: Vec3::new(0.0, hip_y, hip_z),
        rotations: [Quat::IDENTITY; JointId::COUNT],
    };

    let q_hips = orient_yzx(hip_pitch, 0.0, 0.0);
    let q_upper_chest_w = orient_yzx(trunk_pitch, 0.0, 0.0);
    let q_head_w = orient_yzx(head_pitch, 0.0, 0.0);
    let (q_hips, q_upper_chest_w) = set_midline_chain(&mut pose, q_hips, q_upper_chest_w, q_head_w);

    // Bilateral foot adjustment over early phase `[0.02, 0.34]`, strictly planted thereafter.
    let left_step = smoother(u, 0.02, 0.26);
    let right_step = smoother(u, 0.10, 0.34);
    let pole_outward_x = mix(0.12, 0.20, descent);

    let mut left_foot_contact = 1.0_f32;
    let mut right_foot_contact = 1.0_f32;

    for (side, step_t) in [(-1.0_f32, left_step), (1.0_f32, right_step)] {
        let sin_s = (PI * step_t).sin();
        let step_arc = sin_s * sin_s;
        let lift_m = 0.022 * memo.step_lift_scale * step_arc;
        let contact = (1.0 - 0.85 * memo.step_lift_scale * step_arc).clamp(0.0, 1.0);
        if side < 0.0 {
            left_foot_contact = contact;
        } else {
            right_foot_contact = contact;
        }

        let ankle_x = side * mix(STAND_ANKLE_X_M, memo.stance_width, step_t);
        let ankle_z = mix(0.0, memo.foot_plant_z, step_t);
        let foot_yaw = side * mix(0.04, 0.08, step_t);

        solve_leg_ik(
            &mut pose,
            q_hips,
            side,
            (ankle_x, ankle_z),
            memo.floor_y,
            lift_m,
            pole_outward_x,
            0.0,
            foot_yaw,
            0.0,
        );
    }

    // Smooth arm trajectory from neutral standing hang (`u = 0`) through guide waypoint (`u = 0.50`)
    // to exact `SeatedArmPose` anchor (`u = 1.0`).
    let (uc_pos, _) = upper_chest_world_frame(&pose);
    let arm_weight = smoother(u, 0.0, 0.28);
    let arm_prog = smoother(u, 0.12, 0.94);
    let guide_bell = smoother(u, 0.18, 0.52) * (1.0 - smoother(u, 0.56, 0.92));

    for side in [-1.0_f32, 1.0_f32] {
        let stand_wrist = standing_neutral_wrist(side, memo.floor_y);
        let (seat_wrist, seat_hand_rot, elbow_pole) = memo.seated_arm_target(side, hip_y, hip_z);
        let guide_offset = Vec3::new(side * 0.045, -0.025, 0.035) * guide_bell;
        let wrist_world = stand_wrist.lerp(seat_wrist, arm_prog) + guide_offset;
        let hand_world_rot = slerp_shortest(Quat::IDENTITY, seat_hand_rot, arm_prog);

        solve_arm_ik(
            &mut pose,
            q_upper_chest_w,
            uc_pos,
            ArmIkTarget {
                side,
                wrist_world,
                hand_world_rot,
                elbow_pole_local: elbow_pole,
                weight: arm_weight,
            },
        );
    }

    SeatingSample {
        pose,
        seat_contact: smoother(u, 0.70, 0.90),
        left_foot_contact,
        right_foot_contact,
        gait_blend_weight: w_gait,
        hip_height_m: hip_y,
        trunk_pitch_rad: trunk_pitch,
    }
}

#[inline]
fn eval_seated_idle_from_memo(memo: &SeatingMemo, t_s: f32) -> SeatingSample {
    let mut pose = memo.base_seated_pose;

    // Periodic C2-joined breathing & micro-sway waves:
    // `b(0) = b'(0) = 0`, `s(0) = s'(0) = 0`, period `T_idle = 2 / breath_rate_hz`.
    let (b, s) = if t_s.is_finite() && t_s.abs() <= 1e7 && memo.breath_rate_hz > 1e-6 {
        let phase_s = (t_s * (0.5 * memo.breath_rate_hz)).rem_euclid(1.0);
        let theta_s = TAU * phase_s;
        let theta_b = 2.0 * theta_s;
        let breath = 0.5 * (1.0 - theta_b.cos());
        let half_sin = (0.5 * theta_s).sin();
        let sway = half_sin * half_sin * theta_s.sin();
        (breath, sway)
    } else {
        (0.0, 0.0)
    };

    let trunk_pitch = memo.torso_lean - 0.018 * memo.emphasis * b;
    if b != 0.0 || s != 0.0 {
        let q_hips = orient_yzx(memo.hip_pitch_seated, 0.0, 0.0);
        let q_upper_chest_w = orient_yzx(
            trunk_pitch,
            0.022 * memo.emphasis * s,
            -0.010 * memo.emphasis * s,
        );
        let q_head_w = orient_yzx(
            memo.head_pitch_seated + 0.010 * memo.emphasis * b,
            0.030 * memo.emphasis * s,
            0.008 * memo.emphasis * s,
        );
        set_midline_chain(&mut pose, q_hips, q_upper_chest_w, q_head_w);

        // Subtle thoracic clavicle lift on inhale; legs remain copied from `base_seated_pose`
        // (zero leg IK passes during steady seated idle).
        let clav_lift = 0.014 * memo.emphasis * b;
        let q_l = sanitize_quat(pose.rot(JointId::LeftShoulder) * orient_yzx(0.0, 0.0, -clav_lift));
        let q_r = sanitize_quat(pose.rot(JointId::RightShoulder) * orient_yzx(0.0, 0.0, clav_lift));
        pose.set_rot(JointId::LeftShoulder, q_l);
        pose.set_rot(JointId::RightShoulder, q_r);
    }

    SeatingSample {
        pose,
        seat_contact: 1.0,
        left_foot_contact: 1.0,
        right_foot_contact: 1.0,
        gait_blend_weight: 1.0,
        hip_height_m: memo.y_seat,
        trunk_pitch_rad: trunk_pitch,
    }
}

#[inline]
fn eval_stand_up_from_memo(memo: &SeatingMemo, u_raw: f32) -> SeatingSample {
    let u = sanitize_f32(u_raw, 0.0, 0.0, 1.0);
    let rise = smoother(u, 0.20, 0.88);
    let pre_dip =
        -0.008 * memo.emphasis * smoother(u, 0.05, 0.18) * (1.0 - smoother(u, 0.19, 0.32));

    let hip_y = mix(memo.y_seat, memo.y_stand, rise) + pre_dip;
    let hip_z = memo.seat_back_z * (1.0 - smoother(u, 0.16, 0.86));

    let bow_pulse_up = smoother(u, 0.04, 0.36) * (1.0 - smoother(u, 0.44, 0.94));
    let hold_lean = 1.0 - smoother(u, 0.04, 0.52);

    let trunk_pitch = memo.torso_lean * hold_lean + memo.peak_bow_stand * bow_pulse_up;
    let hip_pitch = memo.hip_pitch_seated * hold_lean + 0.44 * memo.peak_bow_stand * bow_pulse_up;
    let head_pitch = memo.head_pitch_seated * hold_lean - 0.18 * bow_pulse_up;

    let mut pose = Pose {
        root_pos: Vec3::new(0.0, hip_y, hip_z),
        rotations: [Quat::IDENTITY; JointId::COUNT],
    };

    let q_hips = orient_yzx(hip_pitch, 0.0, 0.0);
    let q_upper_chest_w = orient_yzx(trunk_pitch, 0.0, 0.0);
    let q_head_w = orient_yzx(head_pitch, 0.0, 0.0);
    let (q_hips, q_upper_chest_w) = set_midline_chain(&mut pose, q_hips, q_upper_chest_w, q_head_w);

    // Feet stay planted at seated stance through rise, then optionally recover to neutral width.
    let left_recover = smoother(u, 0.66, 0.90);
    let right_recover = smoother(u, 0.74, 0.98);
    let pole_outward_x = mix(0.20, 0.12, rise);

    let mut left_foot_contact = 1.0_f32;
    let mut right_foot_contact = 1.0_f32;

    for (side, step_t) in [(-1.0_f32, left_recover), (1.0_f32, right_recover)] {
        let sin_s = (PI * step_t).sin();
        let step_arc = sin_s * sin_s;
        let lift_m = 0.022 * memo.step_lift_scale * step_arc;
        let contact = (1.0 - 0.85 * memo.step_lift_scale * step_arc).clamp(0.0, 1.0);
        if side < 0.0 {
            left_foot_contact = contact;
        } else {
            right_foot_contact = contact;
        }

        let ankle_x = side * mix(memo.stance_width, STAND_ANKLE_X_M, step_t);
        let ankle_z = mix(memo.foot_plant_z, 0.0, step_t);
        let foot_yaw = side * mix(0.08, 0.04, step_t);

        solve_leg_ik(
            &mut pose,
            q_hips,
            side,
            (ankle_x, ankle_z),
            memo.floor_y,
            lift_m,
            pole_outward_x,
            0.0,
            foot_yaw,
            0.0,
        );
    }

    // Arms start at exact seated anchor (`u = 0.0`, weight = 1.0) and smoothly release to neutral
    // standing hang at `u = 1.0` (`weight = 0.0`).
    let (uc_pos, _) = upper_chest_world_frame(&pose);
    let arm_weight = 1.0 - smoother(u, 0.72, 1.0);
    let arm_release = smoother(u, 0.10, 0.88);
    let push_bell = smoother(u, 0.06, 0.34) * (1.0 - smoother(u, 0.38, 0.76));

    for side in [-1.0_f32, 1.0_f32] {
        let stand_wrist = standing_neutral_wrist(side, memo.floor_y);
        let (seat_wrist, seat_hand_rot, elbow_pole) = memo.seated_arm_target(side, hip_y, hip_z);
        let push_offset = Vec3::new(side * 0.040, -0.020, 0.045) * push_bell;
        let wrist_world = seat_wrist.lerp(stand_wrist, arm_release) + push_offset;
        let hand_world_rot = slerp_shortest(seat_hand_rot, Quat::IDENTITY, arm_release);

        solve_arm_ik(
            &mut pose,
            q_upper_chest_w,
            uc_pos,
            ArmIkTarget {
                side,
                wrist_world,
                hand_world_rot,
                elbow_pole_local: elbow_pole,
                weight: arm_weight,
            },
        );
    }

    SeatingSample {
        pose,
        seat_contact: 1.0 - smoother(u, 0.14, 0.34),
        left_foot_contact,
        right_foot_contact,
        gait_blend_weight: 1.0 - smoother(u, 0.0, 1.0),
        hip_height_m: hip_y,
        trunk_pitch_rad: trunk_pitch,
    }
}

/// Evaluates standing-to-seated transition at normalized progress `u` in `[0.0, 1.0]`.
pub fn sample_sit_down(params: &SeatingParams, u: f32) -> SeatingSample {
    let memo = SeatingMemo::new(params);
    eval_sit_down_from_memo(&memo, u)
}

/// Evaluates continuous seated idle with periodic C2-joined breathing and subtle micro-sway
/// at elapsed time `t_s >= 0.0` seconds.
pub fn sample_seated_idle(params: &SeatingParams, t_s: f32) -> SeatingSample {
    let memo = SeatingMemo::new(params);
    eval_seated_idle_from_memo(&memo, t_s)
}

/// Evaluates seated-to-standing transition at normalized progress `u` in `[0.0, 1.0]`.
pub fn sample_stand_up(params: &SeatingParams, u: f32) -> SeatingSample {
    let memo = SeatingMemo::new(params);
    eval_stand_up_from_memo(&memo, u)
}

/// Memoized seating evaluator for any [`SeatingPhase`], reusing `SeatingMemo::base_seated_pose`
/// across steady-parameter windows with zero heap allocations.
pub fn sample_seating_held(
    params: &SeatingParams,
    phase: SeatingPhase,
    held: &mut Held<SeatingMemo>,
) -> SeatingSample {
    let memo = held.get_or_compute(params, SeatingMemo::new);
    match phase {
        SeatingPhase::SitDown { u } => eval_sit_down_from_memo(memo, u),
        SeatingPhase::SeatedIdle { t_s } => eval_seated_idle_from_memo(memo, t_s),
        SeatingPhase::StandUp { u } => eval_stand_up_from_memo(memo, u),
    }
}

/// Memoized convenience wrapper for [`sample_sit_down`].
#[inline]
pub fn sample_sit_down_held(
    params: &SeatingParams,
    u: f32,
    held: &mut Held<SeatingMemo>,
) -> SeatingSample {
    sample_seating_held(params, SeatingPhase::SitDown { u }, held)
}

/// Memoized convenience wrapper for [`sample_seated_idle`].
#[inline]
pub fn sample_seated_idle_held(
    params: &SeatingParams,
    t_s: f32,
    held: &mut Held<SeatingMemo>,
) -> SeatingSample {
    sample_seating_held(params, SeatingPhase::SeatedIdle { t_s }, held)
}

/// Memoized convenience wrapper for [`sample_stand_up`].
#[inline]
pub fn sample_stand_up_held(
    params: &SeatingParams,
    u: f32,
    held: &mut Held<SeatingMemo>,
) -> SeatingSample {
    sample_seating_held(params, SeatingPhase::StandUp { u }, held)
}

/// Blends a live gait pose smoothly into/out of a seating sample using `seating.gait_blend_weight`
/// with quaternion hemisphere alignment (`0` heap allocations).
pub fn blend_seating_with_gait(gait_pose: &Pose, seating: &SeatingSample) -> Pose {
    let w = sanitize_f32(seating.gait_blend_weight, 0.0, 0.0, 1.0);

    let gait_root = if gait_pose.root_pos.is_finite() {
        gait_pose.root_pos
    } else {
        Vec3::new(0.0, DEFAULT_HIPS_Y_M, 0.0)
    };
    let seat_root = if seating.pose.root_pos.is_finite() {
        seating.pose.root_pos
    } else {
        Vec3::new(0.0, DEFAULT_HIPS_Y_M, 0.0)
    };

    if w <= 0.0 {
        let mut out = Pose {
            root_pos: gait_root,
            rotations: [Quat::IDENTITY; JointId::COUNT],
        };
        for i in 0..JointId::COUNT {
            let q = gait_pose.rotations[i];
            out.rotations[i] = if q.is_finite() && (q.length_squared() - 1.0).abs() <= 1e-5 {
                q
            } else {
                sanitize_quat(q)
            };
        }
        return out;
    }

    if w >= 1.0 {
        let mut out = Pose {
            root_pos: seat_root,
            rotations: [Quat::IDENTITY; JointId::COUNT],
        };
        for i in 0..JointId::COUNT {
            let q = seating.pose.rotations[i];
            out.rotations[i] = if q.is_finite() && (q.length_squared() - 1.0).abs() <= 1e-5 {
                q
            } else {
                sanitize_quat(q)
            };
        }
        return out;
    }

    let mut out = Pose {
        root_pos: gait_root.lerp(seat_root, w),
        rotations: [Quat::IDENTITY; JointId::COUNT],
    };
    for i in 0..JointId::COUNT {
        out.rotations[i] = slerp_shortest(gait_pose.rotations[i], seating.pose.rotations[i], w);
    }
    out
}

/// Crossfade duration (seconds) when reversing mid-`SitDown`/`StandUp` transition.
const REVERSAL_BLEND_DURATION_S: f32 = 0.25;

/// Crossfade duration (seconds) when damping `SeatedIdle` breath/sway into `StandUp`.
const BREATH_HANDOFF_BLEND_DURATION_S: f32 = 0.20;

/// Maps normalized progress `u` between `SitDown` (`descent` on `[0.16, 0.84]`) and `StandUp`
/// (`rise` on `[0.20, 0.88]`) so pelvis height matches across mid-transition reversals while
/// preserving exact endpoint mapping (`0.0 <-> 1.0`).
#[inline]
fn map_reversal_progress(u: f32) -> f32 {
    let u_clamped = sanitize_f32(u, 0.0, 0.0, 1.0);
    let interior = smoother(u_clamped, 0.0, 0.16) * (1.0 - smoother(u_clamped, 0.84, 1.0));
    ((1.0 - u_clamped) + 0.04 * interior).clamp(0.0, 1.0)
}

/// Zero-allocation inertialization offset capturing the exact pose difference `from - target_0`
/// at a transition boundary, decayed smoothly to identity/zero over `blend_duration_s`.
#[derive(Debug, Clone, Copy, PartialEq)]
struct SeatingBlendOffset {
    pos_delta: Vec3,
    rot_deltas: [Quat; JointId::COUNT],
    seat_contact_delta: f32,
    left_foot_contact_delta: f32,
    right_foot_contact_delta: f32,
    gait_blend_delta: f32,
    hip_height_delta: f32,
    trunk_pitch_delta: f32,
}

impl SeatingBlendOffset {
    #[inline]
    fn from_samples(from: &SeatingSample, target_0: &SeatingSample) -> Self {
        let mut rot_deltas = [Quat::IDENTITY; JointId::COUNT];
        for (i, slot) in rot_deltas.iter_mut().enumerate() {
            let qt = sanitize_quat(target_0.pose.rotations[i]);
            let qf = qtime_sign_continuity(qt, from.pose.rotations[i]);
            let dq = sanitize_quat(qt.conjugate() * qf);
            *slot = qtime_sign_continuity(Quat::IDENTITY, dq);
        }
        Self {
            pos_delta: from.pose.root_pos - target_0.pose.root_pos,
            rot_deltas,
            seat_contact_delta: from.seat_contact - target_0.seat_contact,
            left_foot_contact_delta: from.left_foot_contact - target_0.left_foot_contact,
            right_foot_contact_delta: from.right_foot_contact - target_0.right_foot_contact,
            gait_blend_delta: from.gait_blend_weight - target_0.gait_blend_weight,
            hip_height_delta: from.hip_height_m - target_0.hip_height_m,
            trunk_pitch_delta: from.trunk_pitch_rad - target_0.trunk_pitch_rad,
        }
    }

    #[inline]
    fn apply(&self, target: &SeatingSample, decay: f32) -> SeatingSample {
        let d = sanitize_f32(decay, 0.0, 0.0, 1.0);
        if d <= 0.0 {
            return *target;
        }
        let mut pose = Pose {
            root_pos: target.pose.root_pos + self.pos_delta * d,
            rotations: [Quat::IDENTITY; JointId::COUNT],
        };
        for i in 0..JointId::COUNT {
            let dq = slerp_shortest(Quat::IDENTITY, self.rot_deltas[i], d);
            pose.rotations[i] = sanitize_quat(sanitize_quat(target.pose.rotations[i]) * dq);
        }
        SeatingSample {
            pose,
            seat_contact: (target.seat_contact + self.seat_contact_delta * d).clamp(0.0, 1.0),
            left_foot_contact: (target.left_foot_contact + self.left_foot_contact_delta * d)
                .clamp(0.0, 1.0),
            right_foot_contact: (target.right_foot_contact + self.right_foot_contact_delta * d)
                .clamp(0.0, 1.0),
            gait_blend_weight: (target.gait_blend_weight + self.gait_blend_delta * d)
                .clamp(0.0, 1.0),
            hip_height_m: target.hip_height_m + self.hip_height_delta * d,
            trunk_pitch_rad: target.trunk_pitch_rad + self.trunk_pitch_delta * d,
        }
    }
}

/// Stateful zero-allocation seating controller driving `SitDown -> SeatedIdle -> StandUp`
/// with smooth zero-pop inertialization across mid-transition reversals and mid-breath stand-ups.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SeatingState {
    pub phase: SeatingPhase,
    pub sit_duration_s: f32,
    pub stand_duration_s: f32,
    #[serde(skip)]
    last_phase: Option<SeatingPhase>,
    #[serde(skip)]
    last_sample: Option<SeatingSample>,
    #[serde(skip)]
    pending_from_phase: Option<SeatingPhase>,
    #[serde(skip)]
    pending_from_sample: Option<SeatingSample>,
    #[serde(skip)]
    pending_target_phase: Option<SeatingPhase>,
    #[serde(skip)]
    blend_offset: Option<SeatingBlendOffset>,
    #[serde(skip)]
    blend_elapsed_s: f32,
    #[serde(skip)]
    blend_duration_s: f32,
}

impl Default for SeatingState {
    fn default() -> Self {
        Self::new(1.10, 1.00)
    }
}

impl SeatingState {
    /// Creates a new seating controller starting at `SitDown { u: 0.0 }`.
    pub fn new(sit_duration_s: f32, stand_duration_s: f32) -> Self {
        Self {
            phase: SeatingPhase::SitDown { u: 0.0 },
            sit_duration_s: sanitize_f32(sit_duration_s, 1.10, 0.25, 6.0),
            stand_duration_s: sanitize_f32(stand_duration_s, 1.00, 0.25, 6.0),
            last_phase: None,
            last_sample: None,
            pending_from_phase: None,
            pending_from_sample: None,
            pending_target_phase: None,
            blend_offset: None,
            blend_elapsed_s: 0.0,
            blend_duration_s: 0.0,
        }
    }

    #[inline]
    fn start_crossfade(
        &mut self,
        from_phase: SeatingPhase,
        target_phase: SeatingPhase,
        duration_s: f32,
    ) {
        if self.last_phase == Some(from_phase) && self.last_sample.is_some() {
            self.pending_from_sample = self.last_sample;
            self.pending_from_phase = None;
        } else {
            self.pending_from_phase = Some(from_phase);
            self.pending_from_sample = None;
        }
        self.pending_target_phase = Some(target_phase);
        self.blend_offset = None;
        self.blend_elapsed_s = 0.0;
        self.blend_duration_s = duration_s;
    }

    /// Initiates or resumes sitting down, smoothly inertializing when reversing mid-`StandUp`.
    pub fn begin_sit(&mut self) {
        let old_phase = self.phase;
        self.phase = match old_phase {
            SeatingPhase::SitDown { u } => SeatingPhase::SitDown {
                u: sanitize_f32(u, 0.0, 0.0, 1.0),
            },
            SeatingPhase::SeatedIdle { t_s } => SeatingPhase::SeatedIdle {
                t_s: if t_s.is_finite() && t_s >= 0.0 {
                    t_s
                } else {
                    0.0
                },
            },
            SeatingPhase::StandUp { u } => {
                let u_clamped = sanitize_f32(u, 1.0, 0.0, 1.0);
                let next_phase = SeatingPhase::SitDown {
                    u: map_reversal_progress(u_clamped),
                };
                if u_clamped > 1e-4 && u_clamped < 1.0 - 1e-4 {
                    self.start_crossfade(old_phase, next_phase, REVERSAL_BLEND_DURATION_S);
                }
                next_phase
            }
        };
    }

    #[inline]
    fn has_active_blend(&self) -> bool {
        self.blend_duration_s > 1e-6 && self.blend_elapsed_s < self.blend_duration_s - 1e-6
    }

    /// Initiates standing up from seated idle (smoothly damping active breath/sway) or
    /// smoothly inertializing an in-progress `SitDown` reversal.
    pub fn begin_stand(&mut self) {
        let old_phase = self.phase;
        let stand_dur = sanitize_f32(self.stand_duration_s, 1.00, 0.25, 6.0);
        self.phase = match old_phase {
            SeatingPhase::SitDown { u } => {
                let u_clamped = sanitize_f32(u, 0.0, 0.0, 1.0);
                let next_u = map_reversal_progress(u_clamped);
                let next_phase = SeatingPhase::StandUp { u: next_u };
                let remaining_s = (1.0 - next_u).max(0.0) * stand_dur;
                let blend_dur = REVERSAL_BLEND_DURATION_S.min(remaining_s);
                if u_clamped > 1e-4 && u_clamped < 1.0 - 1e-4 && blend_dur > 1e-6 {
                    self.start_crossfade(old_phase, next_phase, blend_dur);
                }
                next_phase
            }
            SeatingPhase::SeatedIdle { t_s } => {
                let next_phase = SeatingPhase::StandUp { u: 0.0 };
                let blend_dur = BREATH_HANDOFF_BLEND_DURATION_S.min(stand_dur);
                if t_s.is_finite() && t_s > 1e-6 && blend_dur > 1e-6 {
                    self.start_crossfade(old_phase, next_phase, blend_dur);
                }
                next_phase
            }
            SeatingPhase::StandUp { u } => SeatingPhase::StandUp {
                u: sanitize_f32(u, 0.0, 0.0, 1.0),
            },
        };
    }

    /// Returns `true` when the character has finished standing back up (`StandUp { u >= 1.0 }`)
    /// and any active reversal/breath inertialization blend offset has decayed to zero.
    #[inline]
    pub fn is_standing_complete(&self) -> bool {
        matches!(self.phase, SeatingPhase::StandUp { u } if u.is_finite() && u >= 1.0 - 1e-6)
            && !self.has_active_blend()
    }

    /// Advances the seating state machine by `dt_s` seconds and evaluates the pose using `held`.
    pub fn step(
        &mut self,
        params: &SeatingParams,
        dt_s: f32,
        held: &mut Held<SeatingMemo>,
    ) -> SeatingSample {
        let dt = sanitize_f32(dt_s, 0.0, 0.0, 10.0);
        let sit_dur = sanitize_f32(self.sit_duration_s, 1.10, 0.25, 6.0);
        let stand_dur = sanitize_f32(self.stand_duration_s, 1.00, 0.25, 6.0);

        if self.blend_duration_s > 0.0 {
            if self.blend_offset.is_none()
                && let Some(target_phase) = self.pending_target_phase.take()
            {
                let from_sample = if let Some(s) = self.pending_from_sample.take() {
                    Some(s)
                } else {
                    self.pending_from_phase
                        .take()
                        .map(|fp| sample_seating_held(params, fp, held))
                };
                if let Some(from) = from_sample {
                    let target_0 = sample_seating_held(params, target_phase, held);
                    self.blend_offset = Some(SeatingBlendOffset::from_samples(&from, &target_0));
                }
            }
            self.blend_elapsed_s += dt;
        }

        self.phase = match self.phase {
            SeatingPhase::SitDown { u } => {
                let cur = sanitize_f32(u, 0.0, 0.0, 1.0);
                let next = cur + dt / sit_dur;
                if next >= 1.0 {
                    SeatingPhase::SeatedIdle {
                        t_s: (next - 1.0) * sit_dur,
                    }
                } else {
                    SeatingPhase::SitDown { u: next }
                }
            }
            SeatingPhase::SeatedIdle { t_s } => {
                let cur = if t_s.is_finite() && t_s >= 0.0 {
                    t_s
                } else {
                    0.0
                };
                SeatingPhase::SeatedIdle { t_s: cur + dt }
            }
            SeatingPhase::StandUp { u } => {
                let cur = sanitize_f32(u, 0.0, 0.0, 1.0);
                SeatingPhase::StandUp {
                    u: (cur + dt / stand_dur).min(1.0),
                }
            }
        };

        let target = sample_seating_held(params, self.phase, held);
        let out = if self.blend_duration_s > 0.0 {
            if self.blend_elapsed_s >= self.blend_duration_s - 1e-6 {
                self.blend_offset = None;
                self.pending_from_sample = None;
                self.pending_from_phase = None;
                self.pending_target_phase = None;
                self.blend_elapsed_s = 0.0;
                self.blend_duration_s = 0.0;
                target
            } else if let Some(offset) = self.blend_offset {
                let decay = 1.0 - smoother(self.blend_elapsed_s, 0.0, self.blend_duration_s);
                offset.apply(&target, decay)
            } else {
                target
            }
        } else {
            target
        };

        self.last_phase = Some(self.phase);
        self.last_sample = Some(out);
        out
    }
}
