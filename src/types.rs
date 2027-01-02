//! Shared canonical humanoid skeleton & pose types for `ajian-motion`.

use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};

/// Canonical 22-bone humanoid rig matching Ajian Motion's MIT `movement/rig.py`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(usize)]
pub enum JointId {
    Hips = 0,
    Spine = 1,
    Chest = 2,
    Neck = 3,
    Head = 4,
    LeftShoulder = 5,
    LeftUpperArm = 6,
    LeftLowerArm = 7,
    LeftHand = 8,
    RightShoulder = 9,
    RightUpperArm = 10,
    RightLowerArm = 11,
    RightHand = 12,
    LeftUpperLeg = 13,
    LeftLowerLeg = 14,
    LeftFoot = 15,
    LeftToe = 16,
    RightUpperLeg = 17,
    RightLowerLeg = 18,
    RightFoot = 19,
    RightToe = 20,
    UpperChest = 21,
}

impl JointId {
    pub const COUNT: usize = 22;

    pub const ALL: [JointId; Self::COUNT] = [
        Self::Hips,
        Self::Spine,
        Self::Chest,
        Self::Neck,
        Self::Head,
        Self::LeftShoulder,
        Self::LeftUpperArm,
        Self::LeftLowerArm,
        Self::LeftHand,
        Self::RightShoulder,
        Self::RightUpperArm,
        Self::RightLowerArm,
        Self::RightHand,
        Self::LeftUpperLeg,
        Self::LeftLowerLeg,
        Self::LeftFoot,
        Self::LeftToe,
        Self::RightUpperLeg,
        Self::RightLowerLeg,
        Self::RightFoot,
        Self::RightToe,
        Self::UpperChest,
    ];

    pub const fn parent(self) -> Option<JointId> {
        match self {
            Self::Hips => None,
            Self::Spine => Some(Self::Hips),
            Self::Chest => Some(Self::Spine),
            Self::UpperChest => Some(Self::Chest),
            Self::Neck => Some(Self::UpperChest),
            Self::Head => Some(Self::Neck),
            Self::LeftShoulder => Some(Self::UpperChest),
            Self::LeftUpperArm => Some(Self::LeftShoulder),
            Self::LeftLowerArm => Some(Self::LeftUpperArm),
            Self::LeftHand => Some(Self::LeftLowerArm),
            Self::RightShoulder => Some(Self::UpperChest),
            Self::RightUpperArm => Some(Self::RightShoulder),
            Self::RightLowerArm => Some(Self::RightUpperArm),
            Self::RightHand => Some(Self::RightLowerArm),
            Self::LeftUpperLeg => Some(Self::Hips),
            Self::LeftLowerLeg => Some(Self::LeftUpperLeg),
            Self::LeftFoot => Some(Self::LeftLowerLeg),
            Self::LeftToe => Some(Self::LeftFoot),
            Self::RightUpperLeg => Some(Self::Hips),
            Self::RightLowerLeg => Some(Self::RightUpperLeg),
            Self::RightFoot => Some(Self::RightLowerLeg),
            Self::RightToe => Some(Self::RightFoot),
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Hips => "hips",
            Self::Spine => "spine",
            Self::Chest => "chest",
            Self::UpperChest => "upper_chest",
            Self::Neck => "neck",
            Self::Head => "head",
            Self::LeftShoulder => "left_shoulder",
            Self::LeftUpperArm => "left_upper_arm",
            Self::LeftLowerArm => "left_lower_arm",
            Self::LeftHand => "left_hand",
            Self::RightShoulder => "right_shoulder",
            Self::RightUpperArm => "right_upper_arm",
            Self::RightLowerArm => "right_lower_arm",
            Self::RightHand => "right_hand",
            Self::LeftUpperLeg => "left_upper_leg",
            Self::LeftLowerLeg => "left_lower_leg",
            Self::LeftFoot => "left_foot",
            Self::LeftToe => "left_toe",
            Self::RightUpperLeg => "right_upper_leg",
            Self::RightLowerLeg => "right_lower_leg",
            Self::RightFoot => "right_foot",
            Self::RightToe => "right_toe",
        }
    }
}

/// Default humanoid standing hip height above the ground plane (`y = 0`) in metres,
/// matching [`crate::rig::RestRig::default`]'s `Hips` offset `(0.0, 0.910, 0.0)`.
pub const DEFAULT_HIPS_Y_M: f32 = 0.910;

/// Strictly topological parent-before-child traversal order over all [`JointId::COUNT`]
/// joints.
///
/// Note that [`JointId::UpperChest`] has discriminant `21` while its children (`Neck`,
/// `LeftShoulder`, `RightShoulder`) have lower discriminants; kinematic passes must
/// iterate in this order rather than [`JointId::ALL`] to avoid stale-parent bugs.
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

/// Kinematic evaluation detail tier for LOD-aware pose synthesis, FK, hand overlays,
/// fitted stride generation, and VRM retargeting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Detail {
    /// Full 51-joint evaluation including all 30 three-segment finger/thumb joints
    /// (`9..=23` left digits, `28..=42` right digits) and 3D finger-derived palm frames.
    #[default]
    Full,
    /// Fast core-humanoid body evaluation: computes only the 21/22 core body joints
    /// (`Hips..Head`, `Shoulder..Hand`, `UpperLeg..Toe`), skipping all 30 digit
    /// kinematics, spline tables, and finger curl loops for distant LODs.
    Body,
}

impl Detail {
    #[inline]
    pub const fn includes_digits(self) -> bool {
        matches!(self, Self::Full)
    }
}

/// Zero-allocation stack-allocated humanoid pose at a single instant.
///
/// # Root Position Convention
/// [`Pose::root_pos`] is the **absolute hip (`JointId::Hips`) world position in metres**
/// in Ajian coordinates (`+X` actor right, `+Y` up, `+Z` forward).
///
/// In the canonical standing rest pose ([`Pose::default`]), `root_pos` equals
/// `(0.0, 0.910, 0.0)` (`RestRig::default().offset(JointId::Hips)` / [`DEFAULT_HIPS_Y_M`])
/// and all local joint rotations are [`Quat::IDENTITY`]. Every evaluator (`gait`, `gestures`,
/// `compose`), kinematics solver (`rig::forward_kinematics`), retargeter (`retarget`), and
/// exporter (`bvh`) uses this single absolute-world convention.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Pose {
    /// Absolute hip (`JointId::Hips`) world position in metres (`+Y` up; standing rest = `(0.0, 0.910, 0.0)`).
    pub root_pos: Vec3,
    /// Per-joint local rotations indexed by `JointId as usize`.
    pub rotations: [Quat; JointId::COUNT],
}

impl Default for Pose {
    fn default() -> Self {
        Self {
            root_pos: Vec3::new(0.0, DEFAULT_HIPS_Y_M, 0.0),
            rotations: [Quat::IDENTITY; JointId::COUNT],
        }
    }
}

impl Pose {
    #[inline]
    pub fn rot(&self, joint: JointId) -> Quat {
        self.rotations[joint as usize]
    }

    #[inline]
    pub fn set_rot(&mut self, joint: JointId, q: Quat) {
        self.rotations[joint as usize] = if q.is_finite() && q.length_squared() > 1e-12 {
            q.normalize()
        } else {
            Quat::IDENTITY
        };
    }

    /// Converts a pose between Ajian left-handed space (`+X` actor right, `+Y` up, `+Z` forward)
    /// and standard glTF / VRM 1.0 / Bevy right-handed space (`+X` actor left, `+Y` up, `+Z` forward)
    /// via `S = diag(-1, 1, 1)` reflection (`root_pos.x -> -root_pos.x`, `(qx, -qy, -qz, qw)`).
    ///
    /// Unlike `mirror_pose_x`, this preserves anatomical handedness (right arm stays on the
    /// actor's right side) while changing coordinate basis handedness. Involutive on valid unit
    /// poses (`p.to_right_handed().to_right_handed() == p`).
    #[inline]
    pub fn to_right_handed(&self) -> Self {
        let mut rotations = [Quat::IDENTITY; JointId::COUNT];
        for (dst, &q) in rotations.iter_mut().zip(self.rotations.iter()) {
            let cq = Quat::from_xyzw(q.x, -q.y, -q.z, q.w);
            let len_sq = cq.length_squared();
            *dst = if len_sq.is_finite() && len_sq > 1e-12 {
                cq / len_sq.sqrt()
            } else if cq.is_finite() {
                let scale = cq.x.abs().max(cq.y.abs()).max(cq.z.abs()).max(cq.w.abs());
                if scale > 0.0 {
                    let s = Quat::from_xyzw(cq.x / scale, cq.y / scale, cq.z / scale, cq.w / scale);
                    let len = s.length();
                    if len.is_finite() && len > 1e-6 {
                        s / len
                    } else {
                        Quat::IDENTITY
                    }
                } else {
                    Quat::IDENTITY
                }
            } else {
                Quat::IDENTITY
            };
        }
        Self {
            root_pos: if self.root_pos.is_finite() {
                Vec3::new(-self.root_pos.x, self.root_pos.y, self.root_pos.z)
            } else {
                Vec3::new(0.0, DEFAULT_HIPS_Y_M, 0.0)
            },
            rotations,
        }
    }
}
