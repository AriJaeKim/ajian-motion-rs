//! Zero-allocation uneven-terrain and slope pose adaptation ([`adapt_pose_to_terrain`],
//! [`adapt_pose_to_terrain_held`], and [`sample_slope_gait`]).
//!
//! Features:
//! - C∞ `tanh` walkable normal-cone sanitizer clamping surface normals within `42 deg` of `+Y`
//!   (immune to inverted or near-vertical wall normals).
//! - Exact bit-for-bit flat-ground identity on valid poses with C1-smooth transition across zero.
//! - Pelvis vertical grounding and reach soft-capping so the downhill leg never hyperextends.
//! - Twist-preserving delta two-bone leg IK and stance-weighted ankle slope alignment.

use glam::{Quat, Vec2, Vec3};
use serde::{Deserialize, Serialize};

use crate::gait::{GaitParams, evaluate_gait};
use crate::held::{DEFAULT_KEY_WORDS, Held, KeyPacker, SteadyKey};
use crate::rig::{
    DEFAULT_ANKLE_HEIGHT_M, RestRig, forward_kinematics, orient_yzx, solve_two_bone_positions,
};
use crate::skills::kin::{
    align_quat, mix, qtime_sign_continuity, sanitize_f32, sanitize_quat, sanitize_unit_vec3,
    smooth_max, smooth_min, smoother,
};
use crate::types::{DEFAULT_HIPS_Y_M, JointId, Pose};

/// Maximum horizontal component radius `sin(42 deg)` for walkable terrain normal sanitization.
const MAX_NORMAL_HORIZ_RADIUS: f32 = 0.669_130_6;

/// Terrain normal and bilateral step-height parameters for [`adapt_pose_to_terrain`]
/// and [`sample_slope_gait`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SlopeAdaptParams {
    /// Macro terrain unit normal under the character (default: `Vec3::Y`; sanitized to
    /// upward cone `<= 42 deg` from `+Y`).
    pub ground_normal: Vec3,
    /// Ground elevation under the left foot relative to actor origin in metres
    /// (default: `0.0`, clamped `[-0.55, 0.55]`).
    pub left_ground_y_m: f32,
    /// Ground elevation under the right foot relative to actor origin in metres
    /// (default: `0.0`, clamped `[-0.55, 0.55]`).
    pub right_ground_y_m: f32,
    /// Local surface normal under the left foot (default: `Vec3::Y`).
    pub left_normal: Vec3,
    /// Local surface normal under the right foot (default: `Vec3::Y`).
    pub right_normal: Vec3,
    /// Uphill trunk/CoM counter-lean gain (default: `1.0`, clamped `[0.0, 1.6]`).
    pub lean_gain: f32,
    /// Pelvis vertical grounding drop gain for uneven step heights (default: `1.0`, clamped `[0.0, 1.5]`).
    pub pelvis_drop_gain: f32,
}

impl Default for SlopeAdaptParams {
    fn default() -> Self {
        Self {
            ground_normal: Vec3::Y,
            left_ground_y_m: 0.0,
            right_ground_y_m: 0.0,
            left_normal: Vec3::Y,
            right_normal: Vec3::Y,
            lean_gain: 1.0,
            pelvis_drop_gain: 1.0,
        }
    }
}

impl SteadyKey<DEFAULT_KEY_WORDS> for SlopeAdaptParams {
    fn steady_key(&self) -> [u32; DEFAULT_KEY_WORDS] {
        // 13 words packed losslessly (< DEFAULT_KEY_WORDS = 16).
        let mut p = KeyPacker::<DEFAULT_KEY_WORDS>::new();
        p.push_vec3(self.ground_normal)
            .push_f32(self.left_ground_y_m)
            .push_f32(self.right_ground_y_m)
            .push_vec3(self.left_normal)
            .push_vec3(self.right_normal)
            .push_f32(self.lean_gain)
            .push_f32(self.pelvis_drop_gain);
        p.finish()
    }
}

/// Output sample of [`adapt_pose_to_terrain`] and [`sample_slope_gait`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SlopeAdaptSample {
    pub pose: Pose,
    /// Applied pelvis translation adjustment `(dx, dy, dz)` in metres.
    pub pelvis_delta_m: Vec3,
    /// Left ankle pitch/roll slope adaptation weight (`[0.0, 1.0]`).
    pub left_stance_weight: f32,
    /// Right ankle pitch/roll slope adaptation weight (`[0.0, 1.0]`).
    pub right_stance_weight: f32,
    /// Signed slope pitch angle along `+Z` travel axis in radians (`+` uphill, `-` downhill).
    pub longitudinal_slope_rad: f32,
    /// Signed cross-slope roll angle along `+X` lateral axis in radians.
    pub lateral_slope_rad: f32,
}

/// Frame-invariant sanitized terrain normals and slope angles cached in [`Held<SlopeMemo>`].
#[derive(Debug, Clone, Copy)]
pub struct SlopeMemo {
    ground_normal: Vec3,
    left_normal: Vec3,
    right_normal: Vec3,
    left_y: f32,
    right_y: f32,
    lean_gain: f32,
    pelvis_drop_gain: f32,
    longitudinal_slope_rad: f32,
    lateral_slope_rad: f32,
    terrain_act: f32,
    is_flat: bool,
}

/// Sanitizes an arbitrary surface normal into an upward unit vector within a smooth `42 deg`
/// `tanh` cone around `+Y`. Non-finite, zero, or inverted normals fall back cleanly.
#[inline]
fn sanitize_walkable_normal(raw: Vec3) -> Vec3 {
    let n = sanitize_unit_vec3(raw, Vec3::Y);
    let h = Vec2::new(n.x, n.z);
    let h_len = h.length();
    if h_len <= 1e-7 {
        return Vec3::Y;
    }
    let clamped_r = MAX_NORMAL_HORIZ_RADIUS * (h_len / MAX_NORMAL_HORIZ_RADIUS).tanh();
    let hc = h * (clamped_r / h_len);
    let ny = (1.0 - hc.length_squared()).max(0.0).sqrt();
    sanitize_unit_vec3(Vec3::new(hc.x, ny, hc.y), Vec3::Y)
}

impl SlopeMemo {
    /// Precomputes cone-clamped normals, slope angles, and flat-ground fast-path flag.
    #[inline]
    pub fn new(params: &SlopeAdaptParams) -> Self {
        let ground_normal = sanitize_walkable_normal(params.ground_normal);
        let left_normal = sanitize_walkable_normal(params.left_normal);
        let right_normal = sanitize_walkable_normal(params.right_normal);
        let left_y = sanitize_f32(params.left_ground_y_m, 0.0, -0.55, 0.55);
        let right_y = sanitize_f32(params.right_ground_y_m, 0.0, -0.55, 0.55);
        let lean_gain = sanitize_f32(params.lean_gain, 1.0, 0.0, 1.6);
        let pelvis_drop_gain = sanitize_f32(params.pelvis_drop_gain, 1.0, 0.0, 1.5);

        let longitudinal_slope_rad = (-ground_normal.z).atan2(ground_normal.y);
        let lateral_slope_rad = ground_normal.x.atan2(ground_normal.y);

        // Exact non-cancelling `(1 - n.y)` equivalent for upward unit normals:
        // `(nx^2 + nz^2) / (1 + ny)`.
        let ground_dev = (ground_normal.x * ground_normal.x + ground_normal.z * ground_normal.z)
            / (1.0 + ground_normal.y);
        let left_dev =
            (left_normal.x * left_normal.x + left_normal.z * left_normal.z) / (1.0 + left_normal.y);
        let right_dev = (right_normal.x * right_normal.x + right_normal.z * right_normal.z)
            / (1.0 + right_normal.y);

        let is_flat = left_y.abs() <= 1e-6
            && right_y.abs() <= 1e-6
            && ground_dev <= 1e-7
            && left_dev <= 1e-7
            && right_dev <= 1e-7;

        // C∞ Euclidean norm across step heights and normal deviations avoids hard-max
        // derivative jumps when near-flat terrain inputs exchange dominance.
        let terrain_mag =
            (left_y * left_y + right_y * right_y + ground_dev + left_dev + right_dev).sqrt();
        let terrain_act = smoother(terrain_mag, 0.0, 0.012);

        Self {
            ground_normal,
            left_normal,
            right_normal,
            left_y,
            right_y,
            lean_gain,
            pelvis_drop_gain,
            longitudinal_slope_rad,
            lateral_slope_rad,
            terrain_act,
            is_flat,
        }
    }
}

#[inline]
fn sanitize_pose_preserving_valid(pose: &Pose) -> Pose {
    let root_ok = pose.root_pos.is_finite()
        && pose
            .root_pos
            .x
            .abs()
            .max(pose.root_pos.y.abs())
            .max(pose.root_pos.z.abs())
            <= 1e6;
    let mut all_valid = root_ok;
    if all_valid {
        for q in &pose.rotations {
            if !q.is_finite() || (q.length_squared() - 1.0).abs() > 1e-5 {
                all_valid = false;
                break;
            }
        }
    }
    if all_valid {
        return *pose;
    }

    let mut out = Pose {
        root_pos: if root_ok {
            pose.root_pos
        } else {
            Vec3::new(0.0, DEFAULT_HIPS_Y_M, 0.0)
        },
        rotations: [Quat::IDENTITY; JointId::COUNT],
    };
    for i in 0..JointId::COUNT {
        out.rotations[i] = sanitize_quat(pose.rotations[i]);
    }
    out
}

/// C1-smooth upper cap: strictly returns `<= limit` for all `y`, equals `y` for `y <= limit - k`.
#[inline]
fn soft_cap_upper(y: f32, limit: f32, k: f32) -> f32 {
    let x = y - (limit - k);
    if x <= 0.0 { y } else { y - (x * x) / (x + k) }
}

#[inline]
fn eval_terrain_from_memo(base_pose: &Pose, memo: &SlopeMemo) -> SlopeAdaptSample {
    let clean_base = sanitize_pose_preserving_valid(base_pose);
    let rig = RestRig::default();
    let (wp, wr) = forward_kinematics(&rig, &clean_base);

    let lift_l = smooth_max(
        wp[JointId::LeftFoot as usize].y - DEFAULT_ANKLE_HEIGHT_M,
        0.0,
        0.002,
    );
    let lift_r = smooth_max(
        wp[JointId::RightFoot as usize].y - DEFAULT_ANKLE_HEIGHT_M,
        0.0,
        0.002,
    );
    let w_l = 1.0 - smoother(lift_l, 0.006, 0.055);
    let w_r = 1.0 - smoother(lift_r, 0.006, 0.055);

    if memo.is_flat {
        return SlopeAdaptSample {
            pose: clean_base,
            pelvis_delta_m: Vec3::ZERO,
            left_stance_weight: w_l,
            right_stance_weight: w_r,
            longitudinal_slope_rad: 0.0,
            lateral_slope_rad: 0.0,
        };
    }

    let mut pose = clean_base;

    // 1. Macro pelvis grounding & uphill CoM counter-shift.
    // Subtract `k_step` from the C∞ step-height norm so flat/equal-height terrain has exact zero
    // bias, and scale the macro offset by `terrain_act` for C1 continuity across the flat boundary.
    let k_step = 0.008_f32;
    let mean_y = 0.5 * (memo.left_y + memo.right_y);
    let diff_y = ((memo.left_y - memo.right_y).powi(2) + k_step * k_step).sqrt() - k_step;

    let dy_pelvis_raw = (mean_y - 0.48 * diff_y) * memo.pelvis_drop_gain;
    let dx_pelvis = -0.050 * memo.ground_normal.x * memo.lean_gain;
    let dz_pelvis = -0.055 * memo.ground_normal.z * memo.lean_gain;

    pose.root_pos += Vec3::new(dx_pelvis, dy_pelvis_raw, dz_pelvis) * memo.terrain_act;

    // 2. Uphill pelvis/trunk counter-lean distributed across Hips/Spine/Chest/UpperChest +
    //    horizon gaze stabilization on Neck/Head.
    let dpitch = 0.58 * memo.longitudinal_slope_rad * memo.lean_gain * memo.terrain_act;
    let droll = -0.42 * memo.lateral_slope_rad * memo.lean_gain * memo.terrain_act;

    for (joint, frac) in [
        (JointId::Hips, 0.35_f32),
        (JointId::Spine, 0.25_f32),
        (JointId::Chest, 0.22_f32),
        (JointId::UpperChest, 0.18_f32),
    ] {
        let delta_q = orient_yzx(dpitch * frac, 0.0, droll * frac);
        pose.set_rot(joint, sanitize_quat(delta_q * pose.rot(joint)));
    }
    for (joint, frac) in [(JointId::Neck, 0.45_f32), (JointId::Head, 0.55_f32)] {
        let delta_q = orient_yzx(-0.45 * dpitch * frac, 0.0, -0.45 * droll * frac);
        pose.set_rot(joint, sanitize_quat(delta_q * pose.rot(joint)));
    }

    // 3. Precompute bilateral foot targets and slope-aligned ankle orientations, then soft-cap
    //    `pose.root_pos.y` so neither leg exceeds `upper_len + lower_len - 0.0025`.
    let q_hips = sanitize_quat(pose.rot(JointId::Hips));
    let uphill_swing_lift = 0.03 * smooth_max(memo.longitudinal_slope_rad, 0.0, 0.02);

    let leg_specs = [
        (
            -1.0_f32,
            JointId::LeftUpperLeg,
            JointId::LeftLowerLeg,
            JointId::LeftFoot,
            JointId::LeftToe,
            memo.left_y,
            memo.left_normal,
            lift_l,
            w_l,
        ),
        (
            1.0_f32,
            JointId::RightUpperLeg,
            JointId::RightLowerLeg,
            JointId::RightFoot,
            JointId::RightToe,
            memo.right_y,
            memo.right_normal,
            lift_r,
            w_r,
        ),
    ];

    let mut ankle_targets = [Vec3::ZERO; 2];
    let mut foot_world_rots = [Quat::IDENTITY; 2];
    let mut upper_lens = [0.0_f32; 2];
    let mut lower_lens = [0.0_f32; 2];

    for (idx, &(_side, _upper, lower, foot, toe, ground_y, n_foot, lift, w_stance)) in
        leg_specs.iter().enumerate()
    {
        let q_tilt = align_quat(Vec3::Y, n_foot);
        let q_tilt_aligned = qtime_sign_continuity(Quat::IDENTITY, q_tilt);
        let q_tilt_weighted = sanitize_quat(Quat::IDENTITY.slerp(q_tilt_aligned, w_stance));
        let q_foot_new = sanitize_quat(q_tilt_weighted * wr[foot as usize]);
        foot_world_rots[idx] = q_foot_new;

        let toe_rest = rig.offset(toe);
        let toe_dy = (q_foot_new * toe_rest).y;
        let min_ankle_y = ground_y + smooth_max(DEFAULT_ANKLE_HEIGHT_M, -toe_dy + 0.005, 0.004);
        let adapted_y = min_ankle_y + lift + uphill_swing_lift * (1.0 - w_stance);

        let base_foot = wp[foot as usize];
        let target_y = mix(base_foot.y, adapted_y, memo.terrain_act);
        ankle_targets[idx] = Vec3::new(base_foot.x, target_y, base_foot.z);
        upper_lens[idx] = rig.offset(lower).length();
        lower_lens[idx] = rig.offset(foot).length();
    }

    // Soft-cap pelvis Y against both shifted hip sockets so downhill leg never hyperextends.
    let mut capped_root_y = pose.root_pos.y;
    for (idx, &(_, upper, _, _, _, _, _, _, _)) in leg_specs.iter().enumerate() {
        let hip_off_w = q_hips * rig.offset(upper);
        let hip_xz = Vec2::new(pose.root_pos.x + hip_off_w.x, pose.root_pos.z + hip_off_w.z);
        let ank = ankle_targets[idx];
        let horiz_sq = (ank.x - hip_xz.x).powi(2) + (ank.z - hip_xz.y).powi(2);
        let max_r = upper_lens[idx] + lower_lens[idx] - 0.0025;
        let max_dy = smooth_max(max_r * max_r - horiz_sq, 0.01, 0.005).sqrt();
        let max_root_y = ank.y + max_dy - hip_off_w.y;
        capped_root_y = soft_cap_upper(capped_root_y, max_root_y, 0.006);
    }
    pose.root_pos.y = mix(pose.root_pos.y, capped_root_y, memo.terrain_act);

    // 4. Twist-preserving delta two-bone IK per leg.
    for (idx, &(side, upper, lower, foot, _toe, _, _, _, _)) in leg_specs.iter().enumerate() {
        let hip_new = pose.root_pos + q_hips * rig.offset(upper);
        let upper_len = upper_lens[idx];
        let lower_len = lower_lens[idx];

        let base_hip = wp[upper as usize];
        let base_knee = wp[lower as usize];
        let base_ankle = wp[foot as usize];
        let base_thigh = base_knee - base_hip;
        let base_shin = base_ankle - base_knee;
        let base_chord = base_ankle - base_hip;

        // Extract base knee bend plane perpendicular to hip->ankle; blend smoothly to anatomical
        // forward-outward fallback only when the base knee is nearly straight (< 3 deg).
        let chord_dir = sanitize_unit_vec3(base_chord, Vec3::NEG_Y);
        let knee_perp = base_thigh - chord_dir * base_thigh.dot(chord_dir);
        let perp_len = knee_perp.length();
        let bend_weight = smoother(perp_len, 0.010, 0.032);
        let fallback_pole = sanitize_unit_vec3(
            wr[upper as usize] * Vec3::new(side * 0.12, 0.0, 1.0),
            Vec3::new(side * 0.12, 0.0, 1.0),
        );
        let extracted_pole = if perp_len > 1e-6 {
            knee_perp / perp_len
        } else {
            fallback_pole
        };
        let pole_base = sanitize_unit_vec3(
            fallback_pole.lerp(extracted_pole, bend_weight),
            fallback_pole,
        );

        // Soft-clamp distance inside [min_span, max_span] for C∞ reach stability.
        let delta = ankle_targets[idx] - hip_new;
        let dist = (delta.length_squared() + 1e-8).sqrt();
        let max_reach = upper_len + lower_len - 0.0015;
        let min_reach = (upper_len - lower_len).abs() + 0.04;
        let soft_dist = smooth_max(smooth_min(dist, max_reach, 0.0035), min_reach, 0.01);
        let ankle_clamped = hip_new + delta * (soft_dist / dist);

        let (knee_new, ankle_solved) =
            solve_two_bone_positions(hip_new, ankle_clamped, pole_base, upper_len, lower_len);

        let q_upper_new =
            sanitize_quat(align_quat(base_thigh, knee_new - hip_new) * wr[upper as usize]);
        let q_lower_new =
            sanitize_quat(align_quat(base_shin, ankle_solved - knee_new) * wr[lower as usize]);
        let q_foot_new = foot_world_rots[idx];

        let ik_upper = sanitize_quat(q_hips.conjugate() * q_upper_new);
        let ik_lower = sanitize_quat(q_upper_new.conjugate() * q_lower_new);
        let ik_foot = sanitize_quat(q_lower_new.conjugate() * q_foot_new);

        if memo.terrain_act >= 1.0 - 1e-6 {
            pose.set_rot(upper, ik_upper);
            pose.set_rot(lower, ik_lower);
            pose.set_rot(foot, ik_foot);
        } else {
            let t = memo.terrain_act;
            for (joint, target_q) in [(upper, ik_upper), (lower, ik_lower), (foot, ik_foot)] {
                let base_q = sanitize_quat(clean_base.rot(joint));
                let aligned = qtime_sign_continuity(base_q, target_q);
                pose.set_rot(joint, sanitize_quat(base_q.slerp(aligned, t)));
            }
        }
        // `Toe` local rotation is preserved from `clean_base`.
    }

    SlopeAdaptSample {
        pelvis_delta_m: pose.root_pos - clean_base.root_pos,
        pose,
        left_stance_weight: w_l,
        right_stance_weight: w_r,
        longitudinal_slope_rad: memo.longitudinal_slope_rad,
        lateral_slope_rad: memo.lateral_slope_rad,
    }
}

/// Adapts any 22-joint [`Pose`] to uneven bilateral foot elevations and sloped normals.
///
/// Invariant: On flat ground (`SlopeAdaptParams::default()`), returns `*base_pose` with exact
/// bit-for-bit identity on valid poses (`pelvis_delta_m == Vec3::ZERO`), and transitions
/// C1-smoothly across zero.
pub fn adapt_pose_to_terrain(base_pose: &Pose, params: &SlopeAdaptParams) -> SlopeAdaptSample {
    let memo = SlopeMemo::new(params);
    eval_terrain_from_memo(base_pose, &memo)
}

/// Memoized variant of [`adapt_pose_to_terrain`] caching sanitized slope normals and angles in
/// [`Held<SlopeMemo>`].
pub fn adapt_pose_to_terrain_held(
    base_pose: &Pose,
    params: &SlopeAdaptParams,
    held: &mut Held<SlopeMemo>,
) -> SlopeAdaptSample {
    let memo = held.get_or_compute(params, SlopeMemo::new);
    eval_terrain_from_memo(base_pose, memo)
}

/// Convenience realtime slope locomotion evaluator combining slope-modulated [`evaluate_gait`]
/// (shorter strides on steep uphill/downhill slopes) with [`adapt_pose_to_terrain`].
pub fn sample_slope_gait(
    gait_params: &GaitParams,
    terrain: &SlopeAdaptParams,
    phase_rad: f32,
    speed_mps: f32,
    turn_rad_s: f32,
) -> SlopeAdaptSample {
    let memo = SlopeMemo::new(terrain);
    let mut mod_gait = *gait_params;
    if !memo.is_flat {
        let uphill = smooth_max(memo.longitudinal_slope_rad, 0.0, 0.04);
        let downhill = smooth_max(-memo.longitudinal_slope_rad, 0.0, 0.04);
        let base_scale = sanitize_f32(gait_params.stride_scale, 1.0, 0.25, 2.0);
        let slope_factor = (1.0 - 0.22 * uphill - 0.16 * downhill).clamp(0.55, 1.0);
        mod_gait.stride_scale = base_scale * slope_factor;
    }
    let base_pose = evaluate_gait(&mod_gait, phase_rad, speed_mps, turn_rad_s);
    eval_terrain_from_memo(&base_pose, &memo)
}
