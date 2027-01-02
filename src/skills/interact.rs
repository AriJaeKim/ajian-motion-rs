//! Zero-allocation analytical interaction skills: [`sample_door_open`] (`Pull`/`Push`
//! hinge-arc trajectory with latch pronation and CoM weight transfer) and
//! [`sample_pickup_reach`] (C∞ floor-squat / table-stoop / high-shelf heel-rise continuum,
//! single-hand or bilateral `two_handed`, optional `carry_at_end`).
//!
//! Coordinate frame: metres, `+Y` up, `+Z` forward, `+X` actor right.

use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};

use crate::compose::Side;
use crate::held::{DEFAULT_KEY_WORDS, Held, KeyPacker, SteadyKey};
use crate::rig::orient_yzx;
use crate::skills::kin::{
    ArmIkTarget, palm_grip_offset_local, sanitize_f32, sanitize_quat, set_midline_chain,
    smooth_max, smoother, solve_arm_ik, solve_leg_ik, upper_chest_world_frame,
};
use crate::types::{DEFAULT_HIPS_Y_M, JointId, Pose};

/// Rest head center world position in neutral standing pose (`(0, 1.448, 0.017)`).
const REST_HEAD_POS: Vec3 = Vec3::new(0.0, 1.448, 0.017);

/// Helper constructors for character-relative world target offsets `(dx, dy, dz)` in metres.
///
/// Canonical convention: `(0, 0, 0)` is the ground point directly beneath the standing actor's
/// pelvis (`+X` actor right, `+Y` height above floor, `+Z` forward in front of actor).
pub struct ReachOffset;

impl ReachOffset {
    /// Target offset specified relative to the actor's ground origin `(0, 0, 0)`.
    #[inline]
    pub const fn from_ground(dx: f32, dy: f32, dz: f32) -> Vec3 {
        Vec3::new(dx, dy, dz)
    }

    /// Converts a hip-relative offset `(dx, dy_from_hips, dz)` into canonical ground-origin metres.
    #[inline]
    pub fn from_hips_delta(delta_from_hips_m: Vec3) -> Vec3 {
        Vec3::new(
            delta_from_hips_m.x,
            DEFAULT_HIPS_Y_M + delta_from_hips_m.y,
            delta_from_hips_m.z,
        )
    }
}

/// Door swing direction relative to the actor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum DoorAction {
    /// Reach, twist latch, pull door leaf toward actor while shifting weight aft.
    #[default]
    Pull,
    /// Reach, depress/twist latch, push door leaf forward while leaning weight forward.
    Push,
}

/// Parameters for [`sample_door_open`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DoorOpenParams {
    /// Reaching hand (`Side::Left` or `Side::Right`; default `Side::Right`).
    pub hand: Side,
    /// Handle world offset `(dx, dy, dz)` from actor ground origin in metres
    /// (default: `(0.16, 1.00, 0.56)`; sanitized to `dx: [-0.75, 0.75]`, `dy: [0.45, 1.75]`,
    /// `dz: [0.22, 0.95]`).
    pub handle_offset_m: Vec3,
    /// Pull or push traversal (default: [`DoorAction::Pull`]).
    pub action: DoorAction,
    /// Handle hinge-arc displacement in metres during pull/push (default: `0.22`, clamped `[0.05, 0.42]`).
    pub swing_arc_m: f32,
    /// Latch/knob pronation twist angle in radians (default: `0.48`, clamped `[0.0, 1.05]`).
    pub latch_twist_rad: f32,
}

impl Default for DoorOpenParams {
    fn default() -> Self {
        Self {
            hand: Side::Right,
            handle_offset_m: Vec3::new(0.16, 1.00, 0.56),
            action: DoorAction::Pull,
            swing_arc_m: 0.22,
            latch_twist_rad: 0.48,
        }
    }
}

impl SteadyKey<DEFAULT_KEY_WORDS> for DoorOpenParams {
    fn steady_key(&self) -> [u32; DEFAULT_KEY_WORDS] {
        // 7 words packed losslessly (< DEFAULT_KEY_WORDS = 16).
        let mut p = KeyPacker::<DEFAULT_KEY_WORDS>::new();
        p.push_u32(match self.hand {
            Side::Left => 0,
            Side::Right => 1,
        })
        .push_vec3(self.handle_offset_m)
        .push_u32(match self.action {
            DoorAction::Pull => 0,
            DoorAction::Push => 1,
        })
        .push_f32(self.swing_arc_m)
        .push_f32(self.latch_twist_rad);
        p.finish()
    }
}

/// Output sample of [`sample_door_open`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DoorSample {
    pub pose: Pose,
    /// Actual solved grip point of the reaching palm in world metres.
    pub hand_world_pos: Vec3,
    /// Sanitized moving handle target position at phase `u` in world metres.
    pub handle_target_pos: Vec3,
    /// Handle grasp weight in `[0.0, 1.0]` (`1.0` while latched onto handle).
    pub hand_contact: f32,
    pub trunk_pitch_rad: f32,
    pub trunk_yaw_rad: f32,
    /// Overall skill envelope in `[0.0, 1.0]` (`0.0` at `u <= 0` and `u >= 1`).
    pub engagement: f32,
}

/// Frame-invariant door interaction parameters cached in [`Held<DoorMemo>`].
#[derive(Debug, Clone, Copy)]
pub struct DoorMemo {
    side: f32,
    handle: Vec3,
    dir: f32,
    swing_arc: f32,
    latch_twist: f32,
    sh_rest: Vec3,
}

impl DoorMemo {
    /// Precomputes sanitized handle offset, direction sign, and shoulder pivot.
    #[inline]
    pub fn new(params: &DoorOpenParams) -> Self {
        let side = params.hand.sign();
        let handle = Vec3::new(
            sanitize_f32(params.handle_offset_m.x, 0.16 * side, -0.75, 0.75),
            sanitize_f32(params.handle_offset_m.y, 1.00, 0.45, 1.75),
            sanitize_f32(params.handle_offset_m.z, 0.56, 0.22, 0.95),
        );
        let dir = match params.action {
            DoorAction::Pull => -1.0_f32,
            DoorAction::Push => 1.0_f32,
        };
        let swing_arc = sanitize_f32(params.swing_arc_m, 0.22, 0.05, 0.42);
        let latch_twist = sanitize_f32(params.latch_twist_rad, 0.48, 0.0, 1.05);
        Self {
            side,
            handle,
            dir,
            swing_arc,
            latch_twist,
            sh_rest: Vec3::new(side * 0.116, 1.281, 0.017),
        }
    }
}

#[inline]
fn set_off_hand_counterbalance(
    pose: &mut Pose,
    side: f32,
    weight: f32,
    upper_pitch: f32,
    upper_roll_mag: f32,
    elbow_flex: f32,
) {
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
    let w = weight.clamp(0.0, 1.0);
    pose.set_rot(sh, orient_yzx(0.0, side * 0.06 * w, 0.0));
    pose.set_rot(
        ua,
        orient_yzx(upper_pitch * w, -side * 0.08 * w, side * upper_roll_mag * w),
    );
    pose.set_rot(la, orient_yzx(elbow_flex * w, -side * 0.06 * w, 0.0));
    pose.set_rot(hand, orient_yzx(0.0, 0.0, -side * 0.04 * w));
}

#[inline]
fn solved_palm_world(pose: &Pose, q_upper_chest_w: Quat, side: f32, wrist_world: Vec3) -> Vec3 {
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
    let q_hand_w = sanitize_quat(
        q_upper_chest_w * pose.rot(sh) * pose.rot(ua) * pose.rot(la) * pose.rot(hand),
    );
    wrist_world + q_hand_w * palm_grip_offset_local(side)
}

#[inline]
fn eval_door_open_from_memo(memo: &DoorMemo, u_raw: f32) -> DoorSample {
    let u = sanitize_f32(u_raw, 0.0, 0.0, 1.0);
    let s = memo.side;
    let dir = memo.dir;

    // C2-smooth engagement and sub-phase envelopes (zero value & slope at u = 0 and u = 1).
    let env = smoother(u, 0.0, 0.28) * (1.0 - smoother(u, 0.76, 1.0));
    let hand_contact = smoother(u, 0.24, 0.33) * (1.0 - smoother(u, 0.70, 0.80));
    let twist = smoother(u, 0.27, 0.39) * (1.0 - smoother(u, 0.52, 0.66));
    let swing = smoother(u, 0.38, 0.72);

    // Moving handle hinge-arc trajectory in world space.
    let live_handle = memo.handle
        + Vec3::new(
            -s * 0.26 * memo.swing_arc * swing,
            0.0,
            dir * memo.swing_arc * swing,
        );

    let to_handle = live_handle - memo.sh_rest;
    let reach_dist = (to_handle.length_squared() + 1e-6).sqrt();
    let stretch = smooth_max(reach_dist - 0.32, 0.0, 0.03);

    // Weight transfer: Pull shifts pelvis aft (-Z) as the leaf swings inward; Push drives
    // pelvis forward (+Z) into the door so the reaching arm tracks the full forward arc.
    let pelvis_z_pull_push = if dir < 0.0 {
        (-0.085 * swing + 0.075 * stretch * (1.0 - 0.75 * swing)) * env
    } else {
        (0.105 * swing + 0.14 * stretch) * env
    };
    let pelvis_z = pelvis_z_pull_push.clamp(-0.12, 0.16);
    let pelvis_x = (0.14 * live_handle.x).clamp(-0.07, 0.07) * env;
    // Slight knee-unlock drop scales with pelvis horizontal shift so planted ankles stay
    // strictly inside leg reach with zero horizontal drift.
    let pelvis_y = DEFAULT_HIPS_Y_M
        - (0.036 + 0.12 * smooth_max(0.85 - live_handle.y, 0.0, 0.04) + 0.45 * pelvis_z * pelvis_z)
            * env;

    let raw_pitch =
        (0.48 * stretch + 0.22 * (1.05 - live_handle.y) + dir * 0.12 * swing).clamp(-0.18, 0.62);
    let trunk_pitch = raw_pitch * env;
    let handle_az = live_handle.x.atan2(live_handle.z.max(0.15));
    let raw_yaw = (-s * (0.32 * stretch + 0.14) + 0.34 * handle_az).clamp(-0.68, 0.68);
    let trunk_yaw = raw_yaw * env;

    let hip_pitch = 0.42 * trunk_pitch;
    let hip_yaw = 0.35 * trunk_yaw;
    let hip_roll = -0.05 * s * swing * env;

    let to_handle_head = live_handle - REST_HEAD_POS;
    let head_yaw =
        (0.55 * to_handle_head.x.atan2(to_handle_head.z.max(0.15))).clamp(-0.65, 0.65) * env;
    let head_pitch =
        (-0.55 * to_handle_head.y.atan2(to_handle_head.z.max(0.15))).clamp(-0.45, 0.55) * env;

    let mut pose = Pose {
        root_pos: Vec3::new(pelvis_x, pelvis_y, pelvis_z),
        rotations: [Quat::IDENTITY; JointId::COUNT],
    };

    let q_hips = orient_yzx(hip_pitch, hip_yaw, hip_roll);
    let q_upper_chest_w = orient_yzx(trunk_pitch, trunk_yaw, -0.5 * hip_roll);
    let q_head_w = orient_yzx(head_pitch, head_yaw, 0.0);
    let (q_hips, q_upper_chest_w) = set_midline_chain(&mut pose, q_hips, q_upper_chest_w, q_head_w);

    // Fixed planted feet (constant XZ across u in [0, 1]) guarantee zero foot slide.
    for leg_side in [-1.0_f32, 1.0_f32] {
        let ankle_x = leg_side * 0.095;
        let ankle_z = 0.010 + leg_side * s * 0.016;
        solve_leg_ik(
            &mut pose,
            q_hips,
            leg_side,
            (ankle_x, ankle_z),
            0.0,
            0.0,
            0.13 + 0.04 * env,
            0.0,
            leg_side * 0.05,
            0.0,
        );
    }

    // Off-hand counterbalance stays C2-smooth and scales to exact identity when `env == 0`.
    set_off_hand_counterbalance(&mut pose, -s, env, 0.14, 0.14, -0.24);

    // Reaching arm solved via `solve_arm_ik` with forward-reaching palm orientation and
    // latch pronation twist.
    let (uc_pos, _) = upper_chest_world_frame(&pose);
    let hand_pitch = -0.96 - 0.35 * ((live_handle.y - 1.0) / 0.5).tanh();
    let q_hand_target = orient_yzx(hand_pitch, trunk_yaw * 0.5, s * memo.latch_twist * twist);
    let wrist_target = live_handle - q_hand_target * palm_grip_offset_local(s);

    let wrist_solved = solve_arm_ik(
        &mut pose,
        q_upper_chest_w,
        uc_pos,
        ArmIkTarget {
            side: s,
            wrist_world: wrist_target,
            hand_world_rot: q_hand_target,
            elbow_pole_local: Vec3::new(s * 0.65, -0.58, -0.48),
            weight: env,
        },
    );
    let hand_world_pos = solved_palm_world(&pose, q_upper_chest_w, s, wrist_solved);

    DoorSample {
        pose,
        hand_world_pos,
        handle_target_pos: live_handle,
        hand_contact,
        trunk_pitch_rad: trunk_pitch,
        trunk_yaw_rad: trunk_yaw,
        engagement: env,
    }
}

/// Evaluates analytical door opening (`Pull` or `Push`) at normalized phase `u` in `[0.0, 1.0]`.
pub fn sample_door_open(params: &DoorOpenParams, u: f32) -> DoorSample {
    let memo = DoorMemo::new(params);
    eval_door_open_from_memo(&memo, u)
}

/// Memoized variant of [`sample_door_open`] caching invariant handle geometry in [`Held<DoorMemo>`].
pub fn sample_door_open_held(
    params: &DoorOpenParams,
    u: f32,
    held: &mut Held<DoorMemo>,
) -> DoorSample {
    let memo = held.get_or_compute(params, DoorMemo::new);
    eval_door_open_from_memo(memo, u)
}

/// Parameters for [`sample_pickup_reach`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PickupParams {
    /// Primary reaching hand (`Side::Left` or `Side::Right`; default `Side::Right`).
    pub hand: Side,
    /// Object world offset `(dx, dy, dz)` from actor ground origin in metres
    /// (default: `(0.12, 0.12, 0.40)`; sanitized to `dx: [-0.80, 0.80]`, `dy: [0.0, 1.85]`,
    /// `dz: [0.12, 0.95]`).
    pub object_offset_m: Vec3,
    /// Bilateral two-hand crate/pot pickup when `true` (default: `false`).
    pub two_handed: bool,
    /// Settle into a waist-level carry hold at `u = 1.0` instead of neutral side-hang (default: `false`).
    pub carry_at_end: bool,
}

impl Default for PickupParams {
    fn default() -> Self {
        Self {
            hand: Side::Right,
            object_offset_m: Vec3::new(0.12, 0.12, 0.40),
            two_handed: false,
            carry_at_end: false,
        }
    }
}

impl SteadyKey<DEFAULT_KEY_WORDS> for PickupParams {
    fn steady_key(&self) -> [u32; DEFAULT_KEY_WORDS] {
        // 6 words packed losslessly (< DEFAULT_KEY_WORDS = 16).
        let mut p = KeyPacker::<DEFAULT_KEY_WORDS>::new();
        p.push_u32(match self.hand {
            Side::Left => 0,
            Side::Right => 1,
        })
        .push_vec3(self.object_offset_m)
        .push_bool(self.two_handed)
        .push_bool(self.carry_at_end);
        p.finish()
    }
}

/// Output sample of [`sample_pickup_reach`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PickupSample {
    pub pose: Pose,
    /// Primary reaching palm grip world position in metres.
    pub hand_world_pos: Vec3,
    /// Sanitized object world position in metres.
    pub object_target_pos: Vec3,
    /// Grasp engagement in `[0.0, 1.0]` (peaks at `u = 0.50`, stays `1.0` for `u >= 0.50` when
    /// `carry_at_end` is `true`).
    pub grasp_weight: f32,
    /// Vertical pelvis squat drop in metres (`>= 0.0`).
    pub squat_depth_m: f32,
    pub trunk_pitch_rad: f32,
    pub trunk_yaw_rad: f32,
}

/// Frame-invariant pickup continuum parameters cached in [`Held<PickupMemo>`].
#[derive(Debug, Clone, Copy)]
pub struct PickupMemo {
    side: f32,
    obj: Vec3,
    two_handed: bool,
    carry_at_end: bool,
    low_w: f32,
    mid_stoop_w: f32,
    high_w: f32,
    squat_amp: f32,
    hip_z_amp: f32,
    hip_x_amp: f32,
    trunk_pitch_amp: f32,
    hip_pitch_amp: f32,
    trunk_yaw_amp: f32,
    ankle_x_const: f32,
}

impl PickupMemo {
    /// Precomputes the C∞ floor-squat / table-stoop / high-shelf continuum coefficients.
    #[inline]
    pub fn new(params: &PickupParams) -> Self {
        let side = params.hand.sign();
        let obj = Vec3::new(
            sanitize_f32(params.object_offset_m.x, 0.12 * side, -0.80, 0.80),
            sanitize_f32(params.object_offset_m.y, 0.12, 0.0, 1.85),
            sanitize_f32(params.object_offset_m.z, 0.40, 0.12, 0.95),
        );

        let low_w = 1.0 - smoother(obj.y, 0.05, 0.78);
        let high_w = smoother(obj.y, 1.30, 1.85);
        let mid_stoop_w = (1.0 - low_w) * (1.0 - high_w);

        let horiz_dist = (obj.x * obj.x + obj.z * obj.z + 1e-4).sqrt();
        let fwd_stretch = smooth_max(horiz_dist - 0.32, 0.0, 0.03);

        // Deep crouch for floor objects (`~0.55 m` drop so a 0.44 m arm reaches y = 0.06 m
        // cleanly without shortfall), shallow knee unlock for table height (`< 0.04 m`),
        // and tiptoe heel rise for high shelves (`y > 1.35 m`).
        let squat_amp = (0.55 * low_w + 0.06 * fwd_stretch * (1.0 - high_w)).clamp(0.0, 0.58);
        let hip_z_amp = (-0.025 * low_w + 0.26 * fwd_stretch + 0.04 * mid_stoop_w + 0.04 * high_w)
            .clamp(-0.08, 0.16);
        let hip_x_amp = (0.16 * obj.x).clamp(-0.08, 0.08);

        let trunk_pitch_amp = (1.36 * low_w + 0.68 * fwd_stretch + 0.30 * mid_stoop_w
            - 0.10 * high_w)
            .clamp(-0.14, 1.45);
        let hip_pitch_amp = (0.72 * low_w + 0.36 * fwd_stretch + 0.14 * mid_stoop_w
            - 0.04 * high_w)
            .clamp(-0.10, 0.78);

        let az = obj.x.atan2(obj.z.max(0.12));
        let trunk_yaw_amp = if params.two_handed {
            (0.45 * az).clamp(-0.45, 0.45)
        } else {
            (-side * (0.18 + 0.26 * fwd_stretch) + 0.38 * az).clamp(-0.72, 0.72)
        };

        let ankle_x_const = 0.098 + 0.026 * low_w;

        Self {
            side,
            obj,
            two_handed: params.two_handed,
            carry_at_end: params.carry_at_end,
            low_w,
            mid_stoop_w,
            high_w,
            squat_amp,
            hip_z_amp,
            hip_x_amp,
            trunk_pitch_amp,
            hip_pitch_amp,
            trunk_yaw_amp,
            ankle_x_const,
        }
    }
}

#[inline]
fn pickup_hand_pitch(target_y: f32) -> f32 {
    // Smoothly transitions from downward floor grip (~ -0.06 rad) through forward table grip
    // (~ -0.40 rad) to upward high-shelf grip (~ -2.0 rad).
    let rel_y = target_y - 1.25;
    -1.15 - 1.10 * (rel_y / 0.45).tanh()
}

#[inline]
fn eval_pickup_reach_from_memo(memo: &PickupMemo, u_raw: f32) -> PickupSample {
    let u = sanitize_f32(u_raw, 0.0, 0.0, 1.0);
    let s = memo.side;

    let bell = smoother(u, 0.0, 0.46) * (1.0 - smoother(u, 0.54, 1.0));
    let carry_tail = if memo.carry_at_end {
        smoother(u, 0.48, 0.96)
    } else {
        0.0
    };
    let grasp_weight = if memo.carry_at_end {
        smoother(u, 0.42, 0.50)
    } else {
        smoother(u, 0.40, 0.47) * (1.0 - smoother(u, 0.53, 0.62))
    };

    let squat_depth = memo.squat_amp * bell;
    let heel_rise = 0.036 * memo.high_w * bell;
    let hip_y = DEFAULT_HIPS_Y_M - squat_depth + 0.85 * heel_rise - 0.015 * carry_tail;
    let hip_z = memo.hip_z_amp * bell;
    let hip_x = memo.hip_x_amp * bell;

    let trunk_pitch = memo.trunk_pitch_amp * bell + 0.05 * carry_tail;
    let hip_pitch = memo.hip_pitch_amp * bell + 0.02 * carry_tail;
    let trunk_yaw = memo.trunk_yaw_amp * bell;

    // Gaze tracks the pickup object smoothly, leveling out toward forward horizon during carry.
    let gaze_w = bell;
    let to_obj = memo.obj - Vec3::new(0.0, 1.38 - 0.45 * squat_depth, 0.04 + 0.15 * bell);
    let head_yaw = (0.55 * to_obj.x.atan2(to_obj.z.max(0.15))).clamp(-0.65, 0.65) * gaze_w;
    let head_pitch = (-0.42 * to_obj.y.atan2(to_obj.z.max(0.15))).clamp(-0.55, 0.58) * gaze_w;

    let mut pose = Pose {
        root_pos: Vec3::new(hip_x, hip_y, hip_z),
        rotations: [Quat::IDENTITY; JointId::COUNT],
    };

    let q_hips = orient_yzx(hip_pitch, 0.32 * trunk_yaw, 0.0);
    let q_upper_chest_w = orient_yzx(trunk_pitch, trunk_yaw, 0.0);
    let q_head_w = orient_yzx(head_pitch, head_yaw, 0.0);
    let (q_hips, q_upper_chest_w) = set_midline_chain(&mut pose, q_hips, q_upper_chest_w, q_head_w);

    // Fixed planted feet (constant XZ across u) with outward knee splay on low squats and
    // plantarflexed tiptoe heel rise on high shelves.
    let foot_pitch = 0.26 * memo.high_w * bell;
    let toe_pitch = -0.26 * memo.high_w * bell;
    let pole_outward_x = 0.14 + 0.34 * memo.low_w * bell + 0.05 * memo.mid_stoop_w * bell;

    for leg_side in [-1.0_f32, 1.0_f32] {
        solve_leg_ik(
            &mut pose,
            q_hips,
            leg_side,
            (leg_side * memo.ankle_x_const, 0.010),
            0.0,
            heel_rise,
            pole_outward_x,
            foot_pitch,
            leg_side * (0.06 + 0.12 * memo.low_w),
            toe_pitch,
        );
    }

    // Arm target smoothly blends from object grip point (`bell`) to waist-level carry hold
    // when `carry_at_end` is enabled.
    let arm_weight = (bell + carry_tail * (1.0 - bell)).clamp(0.0, 1.0);
    let carry_blend = if memo.carry_at_end {
        smoother(u, 0.52, 0.96)
    } else {
        0.0
    };
    let carry_center = Vec3::new(if memo.two_handed { 0.0 } else { s * 0.10 }, 0.96, 0.24);
    let live_center = memo.obj.lerp(carry_center, carry_blend);

    let (uc_pos, _) = upper_chest_world_frame(&pose);

    let mut primary_palm_pos = Vec3::ZERO;

    if memo.two_handed {
        for arm_side in [-1.0_f32, 1.0_f32] {
            let target_pos = live_center + Vec3::X * (arm_side * 0.105);
            let h_pitch = pickup_hand_pitch(target_pos.y);
            let q_hand_target = orient_yzx(h_pitch, trunk_yaw * 0.5 - arm_side * 0.12, 0.0);
            let wrist_target = target_pos - q_hand_target * palm_grip_offset_local(arm_side);
            let wrist_solved = solve_arm_ik(
                &mut pose,
                q_upper_chest_w,
                uc_pos,
                ArmIkTarget {
                    side: arm_side,
                    wrist_world: wrist_target,
                    hand_world_rot: q_hand_target,
                    elbow_pole_local: Vec3::new(arm_side * 0.72, -0.45, -0.52),
                    weight: arm_weight,
                },
            );
            let palm_world = solved_palm_world(&pose, q_upper_chest_w, arm_side, wrist_solved);
            if (arm_side < 0.0) == (s < 0.0) {
                primary_palm_pos = palm_world;
            }
        }
    } else {
        // Off-hand counterbalance clears the torso and scales smoothly to identity at `bell == 0`.
        set_off_hand_counterbalance(
            &mut pose,
            -s,
            bell,
            0.22 * memo.low_w + 0.12,
            0.14 + 0.16 * bell,
            -0.28,
        );

        let h_pitch = pickup_hand_pitch(live_center.y);
        let q_hand_target = orient_yzx(h_pitch, trunk_yaw * 0.5, 0.0);
        let wrist_target = live_center - q_hand_target * palm_grip_offset_local(s);
        let wrist_solved = solve_arm_ik(
            &mut pose,
            q_upper_chest_w,
            uc_pos,
            ArmIkTarget {
                side: s,
                wrist_world: wrist_target,
                hand_world_rot: q_hand_target,
                elbow_pole_local: Vec3::new(s * 0.68, -0.48, -0.55),
                weight: arm_weight,
            },
        );
        primary_palm_pos = solved_palm_world(&pose, q_upper_chest_w, s, wrist_solved);
    }

    PickupSample {
        pose,
        hand_world_pos: primary_palm_pos,
        object_target_pos: memo.obj,
        grasp_weight,
        squat_depth_m: squat_depth,
        trunk_pitch_rad: trunk_pitch,
        trunk_yaw_rad: trunk_yaw,
    }
}

/// Evaluates analytical pickup reach across the floor-squat / table-stoop / high-shelf continuum
/// at normalized phase `u` in `[0.0, 1.0]`.
pub fn sample_pickup_reach(params: &PickupParams, u: f32) -> PickupSample {
    let memo = PickupMemo::new(params);
    eval_pickup_reach_from_memo(&memo, u)
}

/// Memoized variant of [`sample_pickup_reach`] caching invariant object geometry in
/// [`Held<PickupMemo>`].
pub fn sample_pickup_reach_held(
    params: &PickupParams,
    u: f32,
    held: &mut Held<PickupMemo>,
) -> PickupSample {
    let memo = held.get_or_compute(params, PickupMemo::new);
    eval_pickup_reach_from_memo(memo, u)
}
