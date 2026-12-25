//! Humanoid rest-pose proportions, zero-allocation forward kinematics, and safe
//! quaternion alignment helpers ported from Ajian Motion's MIT `movement/rig.py`
//! and `movement/neutral.py`.
//!
//! Coordinate frame: metres, `+Y` up, `+Z` forward, `+X` actor right (`-1` left, `+1` right).

use core::f32::consts::PI;

use glam::{EulerRot, Quat, Vec3};
use serde::{Deserialize, Serialize};

use crate::types::{JointId, Pose};

/// Strictly topological traversal order over all [`JointId::COUNT`] joints such that
/// every joint's parent is guaranteed to appear earlier in the slice than the joint itself.
///
/// Note that [`JointId::UpperChest`] has discriminant `21` while its children (`Neck`,
/// `LeftShoulder`, `RightShoulder`) have lower discriminants; iterating in this order
/// prevents stale-parent bugs during forward kinematics.
pub const TOPOLOGICAL_ORDER: [JointId; JointId::COUNT] = [
    JointId::Hips,
    JointId::Spine,
    JointId::Chest,
    JointId::UpperChest,
    JointId::Neck,
    JointId::Head,
    JointId::LeftShoulder,
    JointId::LeftUpperArm,
    JointId::LeftLowerArm,
    JointId::LeftHand,
    JointId::RightShoulder,
    JointId::RightUpperArm,
    JointId::RightLowerArm,
    JointId::RightHand,
    JointId::LeftUpperLeg,
    JointId::LeftLowerLeg,
    JointId::LeftFoot,
    JointId::LeftToe,
    JointId::RightUpperLeg,
    JointId::RightLowerLeg,
    JointId::RightFoot,
    JointId::RightToe,
];

/// Default humanoid standing hip height above the ground plane (`y = 0`) in metres.
pub const DEFAULT_HIPS_HEIGHT_M: f32 = 0.910;

/// Default humanoid rest-pose ankle height above the ground plane (`y = 0`) in metres.
pub const DEFAULT_ANKLE_HEIGHT_M: f32 = 0.075;

/// Zero-allocation rest-pose skeleton storing parent-relative bone offsets in metres.
///
/// For [`JointId::Hips`], `offsets[JointId::Hips as usize]` holds the standing pelvis
/// position above the ground plane (`[0.0, 0.91, 0.0]` by default).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RestRig {
    /// Local bone offsets relative to each joint's parent, indexed by `JointId as usize`.
    pub offsets: [Vec3; JointId::COUNT],
}

impl Default for RestRig {
    fn default() -> Self {
        let mut offsets = [Vec3::ZERO; JointId::COUNT];

        // Spine chain matching Ajian Motion's MIT `movement/neutral.py` proportions.
        // `UpperChest` splits the `chest -> neck` (0.148 m) and `chest -> shoulder` (0.115 m)
        // spans cleanly so all world rest heights match `neutral.py` exactly.
        offsets[JointId::Hips as usize] = Vec3::new(0.0, DEFAULT_HIPS_HEIGHT_M, 0.0);
        offsets[JointId::Spine as usize] = Vec3::new(0.0, 0.155, 0.008);
        offsets[JointId::Chest as usize] = Vec3::new(0.0, 0.130, 0.009);
        offsets[JointId::UpperChest as usize] = Vec3::new(0.0, 0.085, 0.0);
        offsets[JointId::Neck as usize] = Vec3::new(0.0, 0.063, 0.0);
        offsets[JointId::Head as usize] = Vec3::new(0.0, 0.105, 0.0);

        // Left arm (-X side).
        offsets[JointId::LeftShoulder as usize] = Vec3::new(-0.024, 0.030, 0.0);
        offsets[JointId::LeftUpperArm as usize] = Vec3::new(-0.092, -0.029, 0.0);
        offsets[JointId::LeftLowerArm as usize] = Vec3::new(-0.108, -0.207, 0.0);
        offsets[JointId::LeftHand as usize] = Vec3::new(-0.130, -0.155, 0.002);

        // Right arm (+X side).
        offsets[JointId::RightShoulder as usize] = Vec3::new(0.024, 0.030, 0.0);
        offsets[JointId::RightUpperArm as usize] = Vec3::new(0.092, -0.029, 0.0);
        offsets[JointId::RightLowerArm as usize] = Vec3::new(0.108, -0.207, 0.0);
        offsets[JointId::RightHand as usize] = Vec3::new(0.130, -0.155, 0.002);

        // Left leg (-X side).
        offsets[JointId::LeftUpperLeg as usize] = Vec3::new(-0.078, 0.0, 0.010);
        offsets[JointId::LeftLowerLeg as usize] = Vec3::new(-0.007, -0.415, 0.028);
        offsets[JointId::LeftFoot as usize] = Vec3::new(-0.005, -0.420, -0.038);
        offsets[JointId::LeftToe as usize] = Vec3::new(-0.006, -0.050, 0.104);

        // Right leg (+X side).
        offsets[JointId::RightUpperLeg as usize] = Vec3::new(0.078, 0.0, 0.010);
        offsets[JointId::RightLowerLeg as usize] = Vec3::new(0.007, -0.415, 0.028);
        offsets[JointId::RightFoot as usize] = Vec3::new(0.005, -0.420, -0.038);
        offsets[JointId::RightToe as usize] = Vec3::new(0.006, -0.050, 0.104);

        Self { offsets }
    }
}

impl RestRig {
    /// Returns a uniformly scaled copy of the default humanoid rig.
    ///
    /// Non-finite or non-positive scales fall back to `1.0`.
    #[inline]
    pub fn scaled(scale: f32) -> Self {
        let s = if scale.is_finite() && scale > 1e-4 {
            scale
        } else {
            1.0
        };
        let mut rig = Self::default();
        for offset in &mut rig.offsets {
            *offset *= s;
        }
        rig
    }

    /// Returns the local bone offset of `joint` relative to its parent in metres.
    #[inline]
    pub fn offset(&self, joint: JointId) -> Vec3 {
        self.offsets[joint as usize]
    }

    /// Returns the Euclidean length of the bone ending at `joint` in metres.
    #[inline]
    pub fn bone_length(&self, joint: JointId) -> f32 {
        self.offsets[joint as usize].length()
    }

    /// Returns total straight-leg reach from hip joint to ankle (`UpperLeg -> LowerLeg -> Foot`).
    #[inline]
    pub fn leg_length(&self) -> f32 {
        self.bone_length(JointId::LeftLowerLeg) + self.bone_length(JointId::LeftFoot)
    }

    /// Returns world-space joint positions for the neutral rest pose ([`Pose::default`]).
    #[inline]
    pub fn rest_positions(&self) -> [Vec3; JointId::COUNT] {
        forward_kinematics(self, &Pose::default()).0
    }
}

/// Safely normalizes a quaternion, returning [`Quat::IDENTITY`] on degenerate or non-finite input.
#[inline]
pub fn safe_normalize_quat(q: Quat) -> Quat {
    if q.is_finite() && q.length_squared() > 1e-12 {
        q.normalize()
    } else {
        Quat::IDENTITY
    }
}

/// Computes zero-allocation world-space joint positions and orientations for `pose` on `rig`.
///
/// `pose.root_pos` is interpreted as the root translation offset relative to
/// `rig.offset(JointId::Hips)` so that [`Pose::default`] evaluates directly to the
/// standing rest pose with feet grounded above `y = 0`.
pub fn forward_kinematics(
    rig: &RestRig,
    pose: &Pose,
) -> ([Vec3; JointId::COUNT], [Quat; JointId::COUNT]) {
    let mut world_pos = [Vec3::ZERO; JointId::COUNT];
    let mut world_rot = [Quat::IDENTITY; JointId::COUNT];

    let root_delta = if pose.root_pos.is_finite() {
        pose.root_pos
    } else {
        Vec3::ZERO
    };

    for &joint in &TOPOLOGICAL_ORDER {
        let idx = joint as usize;
        let local_rot = safe_normalize_quat(pose.rotations[idx]);

        match joint.parent() {
            None => {
                world_pos[idx] = rig.offsets[idx] + root_delta;
                world_rot[idx] = local_rot;
            }
            Some(parent) => {
                let p_idx = parent as usize;
                let p_rot = world_rot[p_idx];
                world_pos[idx] = world_pos[p_idx] + p_rot * rig.offsets[idx];
                world_rot[idx] = safe_normalize_quat(p_rot * local_rot);
            }
        }
    }

    (world_pos, world_rot)
}

/// Computes the shortest-arc unit quaternion rotating direction `from` onto direction `to`.
///
/// Ported from Ajian Motion's `movement/rig.py::align`:
/// - Returns [`Quat::IDENTITY`] if either vector is near-zero or non-finite (zero NaN).
/// - Uses a deterministic, maximally orthogonal cardinal fallback axis (`argmin(|from|)`)
///   when `from` and `to` are antiparallel (`dot(u, v) <= -1 + 1e-6`).
#[inline]
pub fn align_vectors(from: Vec3, to: Vec3) -> Quat {
    if !from.is_finite() || !to.is_finite() {
        return Quat::IDENTITY;
    }
    let from_len_sq = from.length_squared();
    let to_len_sq = to.length_squared();
    if from_len_sq <= 1e-12 || to_len_sq <= 1e-12 {
        return Quat::IDENTITY;
    }

    let u = from / from_len_sq.sqrt();
    let v = to / to_len_sq.sqrt();
    let dot = u.dot(v);

    if dot >= 1.0 - 1e-7 {
        return Quat::IDENTITY;
    }

    if 1.0 + dot < 1e-6 {
        // Antiparallel: pick the cardinal axis with smallest |u_i| so |u x cardinal| >= sqrt(2/3).
        let ax = u.x.abs();
        let ay = u.y.abs();
        let az = u.z.abs();
        let cardinal = if ax <= ay && ax <= az {
            Vec3::X
        } else if ay <= az {
            Vec3::Y
        } else {
            Vec3::Z
        };
        let axis = u.cross(cardinal).normalize();
        return Quat::from_axis_angle(axis, PI);
    }

    let cross = u.cross(v);
    let q = Quat::from_xyzw(cross.x, cross.y, cross.z, 1.0 + dot);
    safe_normalize_quat(q)
}

/// Builds a rotation from `(pitch_rad, yaw_rad, roll_rad)` using Ajian's `rig.py::turn`
/// `YZX` intrinsic Euler order (yaw around Y, roll around Z, pitch around X last).
#[inline]
pub fn orient_yzx(pitch_rad: f32, yaw_rad: f32, roll_rad: f32) -> Quat {
    if !pitch_rad.is_finite() || !yaw_rad.is_finite() || !roll_rad.is_finite() {
        return Quat::IDENTITY;
    }
    Quat::from_euler(EulerRot::YZX, yaw_rad, roll_rad, pitch_rad).normalize()
}

/// Analytical two-bone IK solver ported from Ajian's `movement/motor.py::ik`.
///
/// Given hip/shoulder position `root`, desired end-effector `target`, world-space `pole`
/// direction for the knee/elbow bend, and bone lengths `upper_len` / `lower_len`, returns
/// the solved `(mid_joint_pos, clamped_end_pos)` without allocating.
#[inline]
pub fn solve_two_bone_positions(
    root: Vec3,
    target: Vec3,
    pole: Vec3,
    upper_len: f32,
    lower_len: f32,
) -> (Vec3, Vec3) {
    let a = upper_len.max(1e-4);
    let b = lower_len.max(1e-4);
    let delta = target - root;
    let dist = delta.length();
    let dir = if dist > 1e-6 {
        delta / dist
    } else {
        Vec3::NEG_Y
    };

    let min_span = (a - b).abs() + 1e-3;
    let max_span = (a + b - 1e-4).max(min_span);
    let span = dist.clamp(min_span, max_span);

    let p = (a * a - b * b + span * span) / (2.0 * span);
    let h = (a * a - p * p).max(0.0).sqrt();

    let pole_proj = pole - dir * pole.dot(dir);
    let bend_dir = if pole_proj.length_squared() > 1e-10 {
        pole_proj.normalize()
    } else {
        // Fallback perpendicular direction if pole aligns with limb axis.
        let fallback = if dir.x.abs() < 0.9 { Vec3::X } else { Vec3::Z };
        dir.cross(fallback).normalize()
    };

    let mid = root + dir * p + bend_dir * h;
    let end = root + dir * span;
    (mid, end)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn topological_order_covers_all_joints_with_parents_first() {
        let mut seen = [false; JointId::COUNT];
        for &joint in &TOPOLOGICAL_ORDER {
            if let Some(parent) = joint.parent() {
                assert!(
                    seen[parent as usize],
                    "parent {:?} must precede child {:?} in TOPOLOGICAL_ORDER",
                    parent, joint
                );
            }
            assert!(
                !seen[joint as usize],
                "duplicate joint {:?} in TOPOLOGICAL_ORDER",
                joint
            );
            seen[joint as usize] = true;
        }
        assert!(seen.iter().all(|&s| s), "all 22 joints must be present");
    }

    #[test]
    fn fk_rest_pose_matches_ajian_proportions_and_symmetry() {
        let rig = RestRig::default();
        let (pos, rot) = forward_kinematics(&rig, &Pose::default());

        for j in JointId::ALL {
            assert!(pos[j as usize].is_finite(), "non-finite pos for {:?}", j);
            assert!(rot[j as usize].is_finite(), "non-finite rot for {:?}", j);
            assert!(
                rot[j as usize].abs_diff_eq(Quat::IDENTITY, 1e-6),
                "rest pose should have identity world rotation for {:?}",
                j
            );
        }

        // Exact heights from Ajian `movement/neutral.py`.
        assert!((pos[JointId::Hips as usize].y - 0.910).abs() < 1e-5);
        assert!((pos[JointId::Spine as usize].y - 1.065).abs() < 1e-5);
        assert!((pos[JointId::Chest as usize].y - 1.195).abs() < 1e-5);
        assert!((pos[JointId::UpperChest as usize].y - 1.280).abs() < 1e-5);
        assert!((pos[JointId::Neck as usize].y - 1.343).abs() < 1e-5);
        assert!((pos[JointId::Head as usize].y - 1.448).abs() < 1e-5);

        // Feet grounded above y = 0 at exact ankle (0.075 m) and toe (0.025 m) heights.
        assert!((pos[JointId::LeftFoot as usize].y - DEFAULT_ANKLE_HEIGHT_M).abs() < 1e-5);
        assert!((pos[JointId::RightFoot as usize].y - DEFAULT_ANKLE_HEIGHT_M).abs() < 1e-5);
        assert!((pos[JointId::LeftToe as usize].y - 0.025).abs() < 1e-5);
        assert!((pos[JointId::RightToe as usize].y - 0.025).abs() < 1e-5);

        // Bilateral mirror symmetry across X = 0.
        let pairs = [
            (JointId::LeftShoulder, JointId::RightShoulder),
            (JointId::LeftUpperArm, JointId::RightUpperArm),
            (JointId::LeftLowerArm, JointId::RightLowerArm),
            (JointId::LeftHand, JointId::RightHand),
            (JointId::LeftUpperLeg, JointId::RightUpperLeg),
            (JointId::LeftLowerLeg, JointId::RightLowerLeg),
            (JointId::LeftFoot, JointId::RightFoot),
            (JointId::LeftToe, JointId::RightToe),
        ];
        for (l, r) in pairs {
            let lp = pos[l as usize];
            let rp = pos[r as usize];
            assert!((lp.x + rp.x).abs() < 1e-5, "{:?}/{:?} X symmetry", l, r);
            assert!((lp.y - rp.y).abs() < 1e-5, "{:?}/{:?} Y symmetry", l, r);
            assert!((lp.z - rp.z).abs() < 1e-5, "{:?}/{:?} Z symmetry", l, r);
        }
    }

    #[test]
    fn fk_propagates_upper_chest_rotation_to_neck_and_shoulders() {
        let rig = RestRig::default();
        let mut pose = Pose::default();
        // Rotate UpperChest by 90 degrees around Y.
        let yaw90 = Quat::from_rotation_y(core::f32::consts::FRAC_PI_2);
        pose.set_rot(JointId::UpperChest, yaw90);

        let (pos, rot) = forward_kinematics(&rig, &pose);
        assert!(rot[JointId::Neck as usize].angle_between(yaw90) < 1e-5);
        assert!(rot[JointId::Head as usize].angle_between(yaw90) < 1e-5);
        assert!(rot[JointId::LeftShoulder as usize].angle_between(yaw90) < 1e-5);
        assert!(rot[JointId::RightShoulder as usize].angle_between(yaw90) < 1e-5);

        // Bone length between UpperChest and LeftShoulder must be preserved.
        let dist =
            (pos[JointId::LeftShoulder as usize] - pos[JointId::UpperChest as usize]).length();
        assert!((dist - rig.bone_length(JointId::LeftShoulder)).abs() < 1e-5);
    }

    #[test]
    fn fk_preserves_all_bone_lengths_under_arbitrary_rotations() {
        let rig = RestRig::default();
        let mut pose = Pose {
            root_pos: Vec3::new(0.25, -0.05, 1.3),
            rotations: [Quat::IDENTITY; JointId::COUNT],
        };
        for (i, &j) in JointId::ALL.iter().enumerate() {
            let a = (i as f32 + 1.0) * 0.17;
            pose.set_rot(j, orient_yzx(a * 0.3, a * 0.5, -a * 0.2));
        }

        let (pos, _) = forward_kinematics(&rig, &pose);
        for &j in &JointId::ALL {
            if let Some(p) = j.parent() {
                let d = (pos[j as usize] - pos[p as usize]).length();
                assert!(
                    (d - rig.bone_length(j)).abs() < 1e-5,
                    "bone length mismatch for {:?}: got {}, expected {}",
                    j,
                    d,
                    rig.bone_length(j)
                );
            }
        }
    }

    #[test]
    fn align_vectors_handles_parallel_orthogonal_antiparallel_and_degenerate() {
        let cases = [
            (Vec3::X, Vec3::X),
            (Vec3::X, Vec3::Y),
            (Vec3::Y, Vec3::NEG_Z),
            (Vec3::new(1.0, 2.0, -3.0), Vec3::new(-4.0, 0.5, 2.0)),
            // Antiparallel along all three cardinal axes + arbitrary diagonal.
            (Vec3::X, Vec3::NEG_X),
            (Vec3::Y, Vec3::NEG_Y),
            (Vec3::Z, Vec3::NEG_Z),
            (Vec3::new(1.0, -2.0, 3.0), Vec3::new(-1.0, 2.0, -3.0)),
        ];

        for (from, to) in cases {
            let q = align_vectors(from, to);
            assert!(q.is_finite(), "non-finite quat for {:?} -> {:?}", from, to);
            assert!((q.length() - 1.0).abs() < 1e-5);
            let rotated = q * from.normalize();
            let expected = to.normalize();
            assert!(
                (rotated - expected).length() < 1e-5,
                "failed alignment {:?} -> {:?}: got {:?}",
                from,
                to,
                rotated
            );
        }

        // Degenerate / NaN / infinite inputs must return finite IDENTITY without panicking.
        for (from, to) in [
            (Vec3::ZERO, Vec3::Y),
            (Vec3::X, Vec3::ZERO),
            (Vec3::NAN, Vec3::Y),
            (Vec3::Y, Vec3::INFINITY),
        ] {
            let q = align_vectors(from, to);
            assert!(q.is_finite());
            assert!(q.abs_diff_eq(Quat::IDENTITY, 1e-6));
        }
    }
}
