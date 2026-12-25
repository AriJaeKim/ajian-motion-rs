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

/// Zero-allocation stack-allocated humanoid pose at a single instant.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Pose {
    /// Root (hips) world/local translation in metres (+Y up).
    pub root_pos: Vec3,
    /// Per-joint local rotations indexed by `JointId as usize`.
    pub rotations: [Quat; JointId::COUNT],
}

impl Default for Pose {
    fn default() -> Self {
        Self {
            root_pos: Vec3::ZERO,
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
}
