//! Core analytical kinematics, easing, orientation frames, quaternion sign continuity,
//! two-bone leg grounding IK, and finiteness sanitizers ported from Ajian Motion `v6.5.0`
//! `skills65/engine/kin12.py`.
//!
//! Coordinate frame: metres, `+Y` up, `+Z` forward, `+X` actor right.

use core::f32::consts::{PI, TAU};

use glam::{Mat3, Quat, Vec3};

use crate::rig::{DEFAULT_ANKLE_HEIGHT_M, RestRig, orient_yzx, solve_two_bone_positions};
use crate::types::{JointId, Pose};

/// Clamps `value` into `[min, max]`, substituting `default` when `value` is non-finite.
#[inline]
pub fn sanitize_f32(value: f32, default: f32, min: f32, max: f32) -> f32 {
    let lo = if min.is_finite() { min } else { f32::MIN };
    let hi = if max.is_finite() {
        max.max(lo)
    } else {
        f32::MAX
    };
    let raw = if value.is_finite() {
        value
    } else if default.is_finite() {
        default
    } else {
        lo
    };
    raw.clamp(lo, hi)
}

/// Overflow-safe normalization for arbitrary finite [`Vec3`] (handles components up to `f32::MAX`).
#[inline]
fn try_normalize_vec3(v: Vec3) -> Option<Vec3> {
    if !v.is_finite() {
        return None;
    }
    let scale = v.x.abs().max(v.y.abs()).max(v.z.abs());
    if scale <= 1e-6 {
        return None;
    }
    let s = v / scale;
    let len = s.length();
    if len.is_finite() && len > 1e-6 {
        Some(s / len)
    } else {
        None
    }
}

/// Overflow-safe normalization for arbitrary finite [`Quat`] (handles components up to `f32::MAX`).
#[inline]
fn try_normalize_quat(q: Quat) -> Option<Quat> {
    if !q.is_finite() {
        return None;
    }
    let scale = q.x.abs().max(q.y.abs()).max(q.z.abs()).max(q.w.abs());
    if scale <= 1e-6 {
        return None;
    }
    let sx = q.x / scale;
    let sy = q.y / scale;
    let sz = q.z / scale;
    let sw = q.w / scale;
    let len = (sx * sx + sy * sy + sz * sz + sw * sw).sqrt();
    if len.is_finite() && len > 1e-6 {
        Some(Quat::from_xyzw(sx / len, sy / len, sz / len, sw / len))
    } else {
        None
    }
}

/// Returns a unit-length [`Vec3`] or `fallback` (normalized, or [`Vec3::Z`]) when `v` is
/// zero-length or non-finite. Overflow-safe for arbitrarily large finite inputs.
#[inline]
pub fn sanitize_unit_vec3(v: Vec3, fallback: Vec3) -> Vec3 {
    if let Some(u) = try_normalize_vec3(v) {
        return u;
    }
    if let Some(u) = try_normalize_vec3(fallback) {
        return u;
    }
    Vec3::Z
}

/// Returns a normalized unit [`Quat`], falling back to [`Quat::IDENTITY`] if `q` is
/// non-finite or near-zero. Overflow-safe for arbitrarily large finite inputs.
#[inline]
pub fn sanitize_quat(q: Quat) -> Quat {
    try_normalize_quat(q).unwrap_or(Quat::IDENTITY)
}

/// Linear ramp clamped to `[0, 1]` matching `kin12.py::lin`.
#[inline]
pub fn lin(x: f32, a: f32, b: f32) -> f32 {
    if !x.is_finite() || !a.is_finite() || !b.is_finite() {
        return 0.0;
    }
    let span = b - a;
    if span.abs() <= 1e-7 {
        return if x >= b { 1.0 } else { 0.0 };
    }
    ((x - a) / span).clamp(0.0, 1.0)
}

/// Linear interpolation `a + (b - a) * u` matching `kin12.py::mix`.
#[inline]
pub fn mix(a: f32, b: f32, u: f32) -> f32 {
    if !a.is_finite() || !b.is_finite() || !u.is_finite() {
        return 0.0;
    }
    a + (b - a) * u
}

/// Cubic Hermite smoothstep (`3t^2 - 2t^3`) matching `kin12.py::ease`.
#[inline]
pub fn ease(x: f32, a: f32, b: f32) -> f32 {
    let t = lin(x, a, b);
    t * t * (3.0 - 2.0 * t)
}

/// Quintic Ken Perlin smoothstep (`t^3 * (10 - 15t + 6t^2)`) matching `kin12.py::smoother`.
#[inline]
pub fn smoother(x: f32, a: f32, b: f32) -> f32 {
    let t = lin(x, a, b);
    t * t * t * (10.0 + t * (-15.0 + 6.0 * t))
}

/// Wraps an angle in radians into `[-PI, PI)` matching `kin12.py::wrap`.
/// Non-finite inputs return `0.0`.
#[inline]
pub fn wrap_pi(rad: f32) -> f32 {
    if !rad.is_finite() {
        return 0.0;
    }
    let wrapped = (rad + PI).rem_euclid(TAU) - PI;
    if wrapped.is_finite() { wrapped } else { 0.0 }
}

/// Shortest-arc unit quaternion rotating direction `from` onto `to`, matching `kin12.py::align`.
///
/// Handles antiparallel vectors deterministically by rotating `PI` around an axis orthogonal
/// to `from` chosen from the smallest-magnitude cardinal axis. Overflow-safe for large finite
/// vectors; degenerate or non-finite inputs return [`Quat::IDENTITY`].
#[inline]
pub fn align_quat(from: Vec3, to: Vec3) -> Quat {
    let (Some(a), Some(b)) = (try_normalize_vec3(from), try_normalize_vec3(to)) else {
        return Quat::IDENTITY;
    };
    let c = a.dot(b).clamp(-1.0, 1.0);
    if c < -0.999_999 {
        let abs = a.abs();
        let cardinal = if abs.x <= abs.y && abs.x <= abs.z {
            Vec3::X
        } else if abs.y <= abs.z {
            Vec3::Y
        } else {
            Vec3::Z
        };
        let axis = sanitize_unit_vec3(a.cross(cardinal), Vec3::Y);
        return sanitize_quat(Quat::from_xyzw(axis.x, axis.y, axis.z, 0.0));
    }
    let v = a.cross(b);
    sanitize_quat(Quat::from_xyzw(v.x, v.y, v.z, 1.0 + c))
}

/// Constructs a right-handed orthonormal basis `[X, Y, Z]` from forward axis `z` and
/// up/lateral hint `hint`, matching `kin12.py::frame(z, hint)`.
///
/// Column 2 is `unit(z)`, column 0 is `unit(cross(hint, z))`, column 1 is `cross(z, x)`.
/// Overflow-safe for arbitrarily large finite inputs; degenerate or collinear inputs fall back
/// cleanly to an orthogonal cardinal axis.
#[inline]
pub fn frame_from_z_hint(z: Vec3, hint: Vec3) -> Mat3 {
    let Some(z_u) = try_normalize_vec3(z) else {
        return Mat3::IDENTITY;
    };
    let raw_x = try_normalize_vec3(hint)
        .map(|h| h.cross(z_u))
        .unwrap_or(Vec3::ZERO);
    let x_u = if let Some(u) = try_normalize_vec3(raw_x) {
        u
    } else {
        let abs = z_u.abs();
        let fallback_hint = if abs.y <= abs.x && abs.y <= abs.z {
            Vec3::Y
        } else if abs.x <= abs.z {
            Vec3::X
        } else {
            Vec3::Z
        };
        sanitize_unit_vec3(fallback_hint.cross(z_u), Vec3::X)
    };
    let y_u = sanitize_unit_vec3(z_u.cross(x_u), Vec3::Y);
    Mat3::from_cols(x_u, y_u, z_u)
}

/// Enforces quaternion double-cover sign continuity against `prev`, matching `kin12.py::qtime`.
///
/// Normalizes `curr` (falling back to normalized `prev` or [`Quat::IDENTITY`] if degenerate)
/// and flips its sign when `prev.dot(curr) < 0.0` so consecutive samples stay in the same
/// hemisphere. Overflow-safe for large finite inputs.
#[inline]
pub fn qtime_sign_continuity(prev: Quat, curr: Quat) -> Quat {
    let p = sanitize_quat(prev);
    let Some(c) = try_normalize_quat(curr) else {
        return p;
    };
    if p.dot(c) < 0.0 { -c } else { c }
}

/// Evaluates a piecewise C1 cubic Hermite spline defined by `(time, value, slope)` knots.
///
/// Clamps to endpoint values outside `[knots[0].0, knots[last].0]`. Strictly zero-allocation.
#[inline]
pub(crate) fn eval_hermite(t: f32, knots: &[(f32, f32, f32)]) -> f32 {
    if knots.is_empty() || !t.is_finite() {
        return 0.0;
    }
    if knots.len() == 1 || t <= knots[0].0 {
        return knots[0].1;
    }
    let last = knots.len() - 1;
    if t >= knots[last].0 {
        return knots[last].1;
    }
    let mut i = 0;
    while i + 1 < last && t >= knots[i + 1].0 {
        i += 1;
    }
    let (t0, y0, m0) = knots[i];
    let (t1, y1, m1) = knots[i + 1];
    let h = (t1 - t0).max(1e-6);
    let u = ((t - t0) / h).clamp(0.0, 1.0);
    let u2 = u * u;
    let u3 = u2 * u;
    let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
    let h10 = u3 - 2.0 * u2 + u;
    let h01 = -2.0 * u3 + 3.0 * u2;
    let h11 = u3 - u2;
    h00 * y0 + h10 * h * m0 + h01 * y1 + h11 * h * m1
}

/// Distributes pelvis, trunk, and head world orientations cleanly across the 6-joint midline
/// chain (`Hips -> Spine -> Chest -> UpperChest -> Neck -> Head`).
#[inline]
pub(crate) fn set_midline_chain(
    pose: &mut Pose,
    q_hips: Quat,
    q_upper_chest_w: Quat,
    q_head_w: Quat,
) -> (Quat, Quat) {
    let q_hips = sanitize_quat(q_hips);
    let q_upper_chest_w = sanitize_quat(q_upper_chest_w);
    let q_head_w = sanitize_quat(q_head_w);

    let q_spine_w = q_hips.slerp(q_upper_chest_w, 0.38);
    let q_chest_w = q_hips.slerp(q_upper_chest_w, 0.72);
    let q_neck_w = q_upper_chest_w.slerp(q_head_w, 0.46);

    pose.set_rot(JointId::Hips, q_hips);
    pose.set_rot(JointId::Spine, q_hips.conjugate() * q_spine_w);
    pose.set_rot(JointId::Chest, q_spine_w.conjugate() * q_chest_w);
    pose.set_rot(JointId::UpperChest, q_chest_w.conjugate() * q_upper_chest_w);
    pose.set_rot(JointId::Neck, q_upper_chest_w.conjugate() * q_neck_w);
    pose.set_rot(JointId::Head, q_neck_w.conjugate() * q_head_w);

    (q_hips, q_upper_chest_w)
}

/// C∞-smooth upper bound (`smooth_max(a, b, k) >= max(a, b)` for `k > 0`).
#[inline]
pub(crate) fn smooth_max(a: f32, b: f32, k: f32) -> f32 {
    let d = a - b;
    0.5 * (a + b + (d * d + k * k).sqrt())
}

/// C∞-smooth lower bound (`smooth_min(a, b, k) <= min(a, b)` for `k > 0`).
#[inline]
pub(crate) fn smooth_min(a: f32, b: f32, k: f32) -> f32 {
    let d = a - b;
    0.5 * (a + b - (d * d + k * k).sqrt())
}

/// Solves a single leg chain (`UpperLeg -> LowerLeg -> Foot -> Toe`) via analytical two-bone IK
/// against a world-space ankle target so grounded feet stay above `floor_y` without floor
/// penetration. Uses C1-smooth floor bounds and reach soft-clamping so neither foot-pitch
/// crossings nor straight-leg limits introduce interior angular-velocity jumps.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn solve_leg_ik(
    pose: &mut Pose,
    q_hips: Quat,
    side: f32,
    ankle_xz: (f32, f32),
    floor_y: f32,
    lift_m: f32,
    pole_outward_x: f32,
    foot_pitch: f32,
    foot_yaw: f32,
    toe_pitch: f32,
) {
    let rig = RestRig::default();
    let (upper, lower, foot, toe) = if side < 0.0 {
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

    let hip_off = rig.offset(upper);
    let thigh_rest = rig.offset(lower);
    let shin_rest = rig.offset(foot);
    let toe_rest = rig.offset(toe);

    let q_foot_w = orient_yzx(foot_pitch, foot_yaw, 0.0);
    // C1-smooth upper bound ensures neither ankle nor pitched toe dips below `floor_y`.
    let toe_dy = (q_foot_w * toe_rest).y;
    let min_ankle_y = floor_y + smooth_max(DEFAULT_ANKLE_HEIGHT_M, -toe_dy + 0.005, 0.004);
    let lift = smooth_max(lift_m, 0.0, 0.001);
    let raw_target = Vec3::new(ankle_xz.0, min_ankle_y + lift, ankle_xz.1);

    let hip_world = pose.root_pos + q_hips * hip_off;
    let upper_len = thigh_rest.length();
    let lower_len = shin_rest.length();
    // Tightly soft-clamp distance inside `(min_span, max_span)` so neutral standing (~0.835 m)
    // stays within 1-2 mm of `DEFAULT_ANKLE_HEIGHT_M` while never hitting the hard IK clamp.
    let delta = raw_target - hip_world;
    let dist = (delta.length_squared() + 1e-8).sqrt();
    let max_reach = upper_len + lower_len - 0.0012;
    let min_reach = (upper_len - lower_len).abs() + 0.04;
    let soft_dist = smooth_max(smooth_min(dist, max_reach, 0.0035), min_reach, 0.01);
    let ankle_target = hip_world + delta * (soft_dist / dist);

    let pole = Vec3::new(side * smooth_max(pole_outward_x, 0.0, 0.01), 0.0, 1.0);
    let (knee_world, ankle_solved) =
        solve_two_bone_positions(hip_world, ankle_target, pole, upper_len, lower_len);

    let thigh_dir = knee_world - hip_world;
    let shin_dir = ankle_solved - knee_world;

    // Align from a yaw-matched neutral frame so knee twist tracks `pole` smoothly without spin.
    let q_ref = orient_yzx(0.0, foot_yaw, 0.0);
    let q_upper_w = sanitize_quat(align_quat(q_ref * thigh_rest, thigh_dir) * q_ref);
    let q_lower_w = sanitize_quat(align_quat(q_upper_w * shin_rest, shin_dir) * q_upper_w);

    pose.set_rot(upper, q_hips.conjugate() * q_upper_w);
    pose.set_rot(lower, q_upper_w.conjugate() * q_lower_w);
    pose.set_rot(foot, q_lower_w.conjugate() * q_foot_w);
    pose.set_rot(toe, Quat::from_rotation_x(toe_pitch));
}

/// Sets a single arm chain (`Shoulder -> UpperArm -> LowerArm -> Hand`) from clavicle lift,
/// upper-arm pitch/yaw/roll, elbow flexion (`<= 0` bends forearm forward), and wrist pitch.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn set_arm_chain(
    pose: &mut Pose,
    q_upper_chest_w: Quat,
    side: f32,
    clavicle_yaw: f32,
    clavicle_roll: f32,
    upper_pitch: f32,
    upper_yaw: f32,
    upper_roll: f32,
    elbow_flex: f32,
    wrist_pitch: f32,
) {
    let (shoulder, upper, lower, hand) = if side < 0.0 {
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
    let q_shoulder_local = orient_yzx(0.0, clavicle_yaw, clavicle_roll);
    let q_shoulder_w = sanitize_quat(q_upper_chest_w * q_shoulder_local);
    let q_upper_w = orient_yzx(upper_pitch, upper_yaw, upper_roll);
    let q_upper_local = q_shoulder_w.conjugate() * q_upper_w;
    let q_lower_local = orient_yzx(elbow_flex.min(0.0), -side * 0.10, 0.0);
    let q_hand_local = orient_yzx(wrist_pitch, 0.0, -side * 0.05);

    pose.set_rot(shoulder, q_shoulder_local);
    pose.set_rot(upper, q_upper_local);
    pose.set_rot(lower, q_lower_local);
    pose.set_rot(hand, q_hand_local);
}

/// Palm grip center distance from the wrist joint (`LeftHand` / `RightHand`) in metres.
pub const PALM_GRIP_OFFSET_M: f32 = 0.072;

/// Local offset from wrist joint (`LeftHand` / `RightHand`) to palm grip center in metres
/// for `side` (`< 0.0` Left, `>= 0.0` Right).
#[inline]
pub fn palm_grip_offset_local(side: f32) -> Vec3 {
    let s = if side.is_finite() && side < 0.0 {
        -1.0
    } else {
        1.0
    };
    Vec3::new(s * 0.038, -0.058, 0.020)
}

/// Evaluates only the 4-joint midline spine chain (`Hips -> Spine -> Chest -> UpperChest`)
/// to obtain `(upper_chest_world_pos, upper_chest_world_rot)` without full 22-joint FK.
#[inline]
pub fn upper_chest_world_frame(pose: &Pose) -> (Vec3, Quat) {
    let rig = RestRig::default();
    let mut pos = if pose.root_pos.is_finite() {
        pose.root_pos
    } else {
        rig.offset(JointId::Hips)
    };
    let mut rot = sanitize_quat(pose.rot(JointId::Hips));
    for joint in [JointId::Spine, JointId::Chest, JointId::UpperChest] {
        pos += rot * rig.offset(joint);
        rot = sanitize_quat(rot * sanitize_quat(pose.rot(joint)));
    }
    (pos, rot)
}

/// Configuration for analytical 2-bone arm IK with scapulohumeral clavicle coupling.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArmIkTarget {
    /// Actor side (`-1.0` Left, `+1.0` Right).
    pub side: f32,
    /// Desired wrist (`LeftHand` / `RightHand`) world position in metres.
    pub wrist_world: Vec3,
    /// Desired world palm orientation (`Quat::IDENTITY` = neutral hang).
    pub hand_world_rot: Quat,
    /// Outward/downward/rearward elbow pole bias in chest-local space.
    pub elbow_pole_local: Vec3,
    /// `[0, 1]` blend weight from `pose`'s existing arm rotations into the IK solution.
    pub weight: f32,
}

#[inline]
fn slerp_shortest(a: Quat, b: Quat, t: f32) -> Quat {
    let a = sanitize_quat(a);
    let b = qtime_sign_continuity(a, b);
    sanitize_quat(a.slerp(b, t))
}

/// Solves `Shoulder -> UpperArm -> LowerArm -> Hand` analytically against `target.wrist_world`:
/// 1. Applies smooth scapulohumeral clavicle protraction/elevation (`<= 0.22 rad` yaw,
///    `[-0.12, 0.26] rad` roll) via `tanh`-bounded direction vector from shoulder base to
///    `target.wrist_world`.
/// 2. Soft-clamps shoulder-to-wrist span with `smooth_min(..., upper + lower - 0.002, 0.006)`
///    and `smooth_max(..., |upper - lower| + 0.035, 0.012)` so crossing the reach sphere is
///    strictly $C^\infty$ smooth.
/// 3. Solves elbow world position via [`solve_two_bone_positions`], aligns `UpperArm` and
///    `LowerArm`, and SLERPs local rotations by `target.weight`.
///
/// Zero heap allocations; guaranteed unit quaternions and finite output even on `NaN`,
/// `±INFINITY`, or extreme finite targets. Returns the actual solved wrist world position
/// in metres.
#[inline]
pub fn solve_arm_ik(
    pose: &mut Pose,
    q_upper_chest_w: Quat,
    upper_chest_pos: Vec3,
    target: ArmIkTarget,
) -> Vec3 {
    let rig = RestRig::default();
    let side = if target.side.is_finite() && target.side < 0.0 {
        -1.0_f32
    } else {
        1.0_f32
    };
    let (shoulder, upper, lower, hand) = if side < 0.0 {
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

    let q_chest_w = sanitize_quat(q_upper_chest_w);
    let chest_pos = if upper_chest_pos.is_finite() {
        // Guard against overflow when subtracting extreme chest positions.
        let max_c = upper_chest_pos
            .x
            .abs()
            .max(upper_chest_pos.y.abs())
            .max(upper_chest_pos.z.abs());
        if max_c > 1e6 {
            Vec3::new(0.0, 1.280, 0.017)
        } else {
            upper_chest_pos
        }
    } else {
        Vec3::new(0.0, 1.280, 0.017)
    };
    let weight = sanitize_f32(target.weight, 1.0, 0.0, 1.0);

    let sh_off = rig.offset(shoulder);
    let ua_off = rig.offset(upper);
    let la_off = rig.offset(lower);
    let hand_off = rig.offset(hand);
    let upper_len = la_off.length();
    let lower_len = hand_off.length();

    let sh_base_pos = chest_pos + q_chest_w * sh_off;
    let neutral_wrist = sh_base_pos + q_chest_w * (ua_off + la_off + hand_off);

    // Overflow-safe target vector and distance sanitization for arbitrary finite/non-finite inputs.
    let (wrist_target, to_wrist_dir, raw_dist) = if target.wrist_world.is_finite() {
        let d = target.wrist_world - sh_base_pos;
        if d.is_finite() {
            let max_c = d.x.abs().max(d.y.abs()).max(d.z.abs());
            if max_c > 1e6 {
                let s = d / max_c;
                let dir = sanitize_unit_vec3(s, Vec3::Z);
                (sh_base_pos + dir * 1e6, dir, 1e6)
            } else {
                let len = (d.length_squared() + 1e-8).sqrt();
                (target.wrist_world, d / len, len)
            }
        } else {
            let dir = sanitize_unit_vec3(target.wrist_world, Vec3::Z);
            (sh_base_pos + dir * 1e6, dir, 1e6)
        }
    } else {
        let d = neutral_wrist - sh_base_pos;
        let len = (d.length_squared() + 1e-8).sqrt();
        (neutral_wrist, d / len, len)
    };

    // 1. Scapulohumeral clavicle coupling (tanh-bounded, C∞ smooth):
    //    yaw in [-0.22, 0.22] rad, elevation roll in [-0.12, 0.26] rad.
    let reach_drive = (raw_dist / (upper_len + lower_len)).tanh();
    let dir_local = q_chest_w.conjugate() * to_wrist_dir;
    let protract_signal = dir_local.z + 0.35 * (-side * dir_local.x);
    let clav_yaw = -side * (0.22 * (protract_signal * 1.15 * reach_drive).tanh());
    let clav_elev = 0.26 * (1.3 * smooth_max(dir_local.y, 0.0, 0.08) * reach_drive).tanh()
        - 0.12 * (1.3 * smooth_max(-dir_local.y - 0.45, 0.0, 0.08) * reach_drive).tanh();
    let clav_roll = side * clav_elev;

    let q_shoulder_local = orient_yzx(0.0, clav_yaw, clav_roll);
    let q_shoulder_w = sanitize_quat(q_chest_w * q_shoulder_local);
    let sh_world = sh_base_pos + q_shoulder_w * ua_off;

    // 2. C∞ reach soft-clamping inside [|upper - lower| + 0.035, upper + lower - 0.002].
    let delta = wrist_target - sh_world;
    let max_d = delta.x.abs().max(delta.y.abs()).max(delta.z.abs());
    let fallback_dir = sanitize_unit_vec3(to_wrist_dir, q_chest_w * (la_off + hand_off));
    let (delta_dir, dist) = if max_d > 1e6 {
        (sanitize_unit_vec3(delta / max_d, fallback_dir), 1e6)
    } else {
        let raw_d = delta.length();
        if raw_d > 1e-4 {
            (delta / raw_d, raw_d)
        } else {
            (fallback_dir, raw_d)
        }
    };
    let max_reach = upper_len + lower_len - 0.002;
    let min_reach = (upper_len - lower_len).abs() + 0.035;
    let soft_dist = smooth_max(smooth_min(dist, max_reach, 0.006), min_reach, 0.012);
    let clamped_wrist = sh_world + delta_dir * soft_dist;

    // 3. Analytical 2-bone elbow solve and frame alignment.
    let pole_local = sanitize_unit_vec3(
        target.elbow_pole_local,
        Vec3::new(side * 0.65, -0.55, -0.52),
    );
    let pole_world = q_chest_w * pole_local;
    let (elbow_world, wrist_solved) =
        solve_two_bone_positions(sh_world, clamped_wrist, pole_world, upper_len, lower_len);

    let upper_dir = elbow_world - sh_world;
    let lower_dir = wrist_solved - elbow_world;
    let q_upper_w = sanitize_quat(align_quat(q_shoulder_w * la_off, upper_dir) * q_shoulder_w);
    let q_lower_w = sanitize_quat(align_quat(q_upper_w * hand_off, lower_dir) * q_upper_w);

    let ik_shoulder_local = q_shoulder_local;
    let ik_upper_local = sanitize_quat(q_shoulder_w.conjugate() * q_upper_w);
    let ik_lower_local = sanitize_quat(q_upper_w.conjugate() * q_lower_w);
    let q_hand_w = sanitize_quat(target.hand_world_rot);
    let ik_hand_local = sanitize_quat(q_lower_w.conjugate() * q_hand_w);

    if weight >= 1.0 - 1e-6 {
        pose.set_rot(shoulder, ik_shoulder_local);
        pose.set_rot(upper, ik_upper_local);
        pose.set_rot(lower, ik_lower_local);
        pose.set_rot(hand, ik_hand_local);
    } else if weight > 1e-6 {
        pose.set_rot(
            shoulder,
            slerp_shortest(pose.rot(shoulder), ik_shoulder_local, weight),
        );
        pose.set_rot(
            upper,
            slerp_shortest(pose.rot(upper), ik_upper_local, weight),
        );
        pose.set_rot(
            lower,
            slerp_shortest(pose.rot(lower), ik_lower_local, weight),
        );
        pose.set_rot(hand, slerp_shortest(pose.rot(hand), ik_hand_local, weight));
    } else {
        // Leave valid unit rotations bit-for-bit untouched when weight == 0;
        // only repair non-finite or non-unit rotations.
        for j in [shoulder, upper, lower, hand] {
            let q = pose.rot(j);
            if !q.is_finite() || (q.length_squared() - 1.0).abs() > 1e-5 {
                pose.set_rot(j, sanitize_quat(q));
            }
        }
    }

    // Recompute actual wrist world position from the final written local rotations.
    let final_sh_w = sanitize_quat(q_chest_w * pose.rot(shoulder));
    let final_ua_w = sanitize_quat(final_sh_w * pose.rot(upper));
    let final_la_w = sanitize_quat(final_ua_w * pose.rot(lower));
    sh_base_pos + final_sh_w * ua_off + final_ua_w * la_off + final_la_w * hand_off
}

/// Mirrors a [`Pose`] across the sagittal `YZ` plane (`X -> -X`), swapping left/right limbs.
pub(crate) fn mirror_pose_x(pose: &Pose) -> Pose {
    #[inline]
    fn mirror_q(q: Quat) -> Quat {
        sanitize_quat(Quat::from_xyzw(q.x, -q.y, -q.z, q.w))
    }

    let mut out = Pose {
        root_pos: Vec3::new(-pose.root_pos.x, pose.root_pos.y, pose.root_pos.z),
        rotations: [Quat::IDENTITY; JointId::COUNT],
    };

    for j in [
        JointId::Hips,
        JointId::Spine,
        JointId::Chest,
        JointId::UpperChest,
        JointId::Neck,
        JointId::Head,
    ] {
        out.set_rot(j, mirror_q(pose.rot(j)));
    }

    for (l, r) in [
        (JointId::LeftShoulder, JointId::RightShoulder),
        (JointId::LeftUpperArm, JointId::RightUpperArm),
        (JointId::LeftLowerArm, JointId::RightLowerArm),
        (JointId::LeftHand, JointId::RightHand),
        (JointId::LeftUpperLeg, JointId::RightUpperLeg),
        (JointId::LeftLowerLeg, JointId::RightLowerLeg),
        (JointId::LeftFoot, JointId::RightFoot),
        (JointId::LeftToe, JointId::RightToe),
    ] {
        out.set_rot(l, mirror_q(pose.rot(r)));
        out.set_rot(r, mirror_q(pose.rot(l)));
    }

    out
}
