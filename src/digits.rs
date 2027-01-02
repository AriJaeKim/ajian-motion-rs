//! The public Ajian 51-joint exchange rig. Arrays use packed row order,
//! not sparse skeleton IDs. All operations here use fixed-size storage.

use crate::{Detail, JointId, Pose, compose::Side};
use glam::{DQuat, DVec3, EulerRot};

pub const JOINTS: usize = 51;
pub const ROW_LEN: usize = 3 + 4 * JOINTS;

/// Strictly topological packed indices of the 21 core humanoid body joints in [`Pose51`]
/// (skipping left digits `9..=23` and right digits `28..=42`).
pub const BODY_PACKED_INDICES: [usize; 21] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 24, 25, 26, 27, 43, 44, 45, 46, 47, 48, 49, 50,
];

/// Convert an Ajian skeleton ID (e.g. palm 9 or 35) to a packed index.
pub const fn index(id: usize) -> Option<usize> {
    match id {
        1..=24 => Some(id - 1),
        32..=50 => Some(id - 8),
        69..=72 => Some(id - 26),
        83..=86 => Some(id - 36),
        _ => None,
    }
}

pub const fn palm(side: Side) -> usize {
    match side {
        Side::Left => 8,
        Side::Right => 27,
    }
}

pub const LABELS: [&str; JOINTS] = [
    "hips",
    "spine",
    "chest",
    "neck",
    "head",
    "leftShoulder",
    "leftUpperArm",
    "leftLowerArm",
    "leftHand",
    "leftIndexProximal",
    "leftIndexIntermediate",
    "leftIndexDistal",
    "leftMiddleProximal",
    "leftMiddleIntermediate",
    "leftMiddleDistal",
    "leftRingProximal",
    "leftRingIntermediate",
    "leftRingDistal",
    "leftLittleProximal",
    "leftLittleIntermediate",
    "leftLittleDistal",
    "leftThumbMetacarpal",
    "leftThumbProximal",
    "leftThumbDistal",
    "rightShoulder",
    "rightUpperArm",
    "rightLowerArm",
    "rightHand",
    "rightIndexProximal",
    "rightIndexIntermediate",
    "rightIndexDistal",
    "rightMiddleProximal",
    "rightMiddleIntermediate",
    "rightMiddleDistal",
    "rightRingProximal",
    "rightRingIntermediate",
    "rightRingDistal",
    "rightLittleProximal",
    "rightLittleIntermediate",
    "rightLittleDistal",
    "rightThumbMetacarpal",
    "rightThumbProximal",
    "rightThumbDistal",
    "leftUpperLeg",
    "leftLowerLeg",
    "leftFoot",
    "leftToes",
    "rightUpperLeg",
    "rightLowerLeg",
    "rightFoot",
    "rightToes",
];

// Parent and rest offset (metres). The root's position comes from the row.
pub(crate) fn bone(i: usize) -> (usize, DVec3) {
    let v = DVec3::new;
    match i {
        1 => (0, v(0., 0.155, 0.008)),
        2 => (1, v(0., 0.130, 0.009)),
        3 => (2, v(0., 0.148, 0.)),
        4 => (3, v(0., 0.105, 0.)),
        5..=42 => {
            let (hand, s) = if i < 24 { (8, -1.) } else { (27, 1.) };
            match i + 3 - hand {
                0 => (2, v(s * 0.024, 0.115, 0.)),
                1 => (i - 1, v(s * 0.092, -0.029, 0.)),
                2 => (i - 1, v(s * 0.108, -0.207, 0.)),
                3 => (i - 1, v(s * 0.130, -0.155, 0.002)),
                16 => (hand, v(s * 0.002, -0.032, 0.030)),
                17 => (i - 1, v(s * 0.017, -0.026, 0.019)),
                18 => (i - 1, v(s * 0.012, -0.018, 0.011)),
                k => match (k - 4) % 3 {
                    0 => (
                        hand,
                        v(s * 0.044, -0.051, 0.029 - 0.017 * ((k - 4) / 3) as f64),
                    ),
                    1 => (i - 1, v(s * 0.025, -0.032, 0.002)),
                    _ => (i - 1, v(s * 0.015, -0.018, 0.002)),
                },
            }
        }
        43..=50 => {
            let s = if i < 47 { -1. } else { 1. };
            match (i - 43) % 4 {
                0 => (0, v(s * 0.078, 0., 0.010)),
                1 => (i - 1, v(s * 0.007, -0.415, 0.028)),
                2 => (i - 1, v(s * 0.005, -0.420, -0.038)),
                _ => (i - 1, v(s * 0.006, -0.050, 0.104)),
            }
        }
        _ => unreachable!("non-root joint required"),
    }
}

pub(crate) fn tip(i: usize) -> Option<DVec3> {
    match i {
        4 => Some(DVec3::Y * 0.14),
        46 | 50 => Some(DVec3::Z * 0.06),
        11 | 14 | 17 | 20 | 23 | 30 | 33 | 36 | 39 | 42 => Some(bone(i).1.normalize() * 0.017),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pose51 {
    pub root_pos: DVec3,
    pub rotations: [DQuat; JOINTS],
}

impl Default for Pose51 {
    fn default() -> Self {
        Self {
            root_pos: DVec3::Y * 0.91,
            rotations: [DQuat::IDENTITY; JOINTS],
        }
    }
}

/// Collapse the split chest into the exchange rig's single joint. This
/// preserves downstream orientations, with the bend pivot at the chest.
/// Digits start straight and inherit every gait, gesture and wrist edit.
impl From<&Pose> for Pose51 {
    fn from(body: &Pose) -> Self {
        let mut out = Self::default();
        out.set_body(body);
        out
    }
}

impl Pose51 {
    /// Update body motion from a gait, gesture or composed frame, retaining
    /// existing local finger articulation on both hands.
    pub fn set_body(&mut self, body: &Pose) {
        use JointId::*;
        const BODY: [JointId; 21] = [
            Hips,
            Spine,
            Chest,
            Neck,
            Head,
            LeftShoulder,
            LeftUpperArm,
            LeftLowerArm,
            LeftHand,
            RightShoulder,
            RightUpperArm,
            RightLowerArm,
            RightHand,
            LeftUpperLeg,
            LeftLowerLeg,
            LeftFoot,
            LeftToe,
            RightUpperLeg,
            RightLowerLeg,
            RightFoot,
            RightToe,
        ];
        self.root_pos = body.root_pos.as_dvec3();
        let channels = (0..9).chain(24..28).chain(43..51);
        for (i, joint) in channels.zip(BODY) {
            self.rotations[i] = body.rot(joint).as_dquat();
        }
        self.rotations[2] *= body.rot(UpperChest).as_dquat();
    }
}

pub(crate) fn unit(q: DQuat) -> Option<DQuat> {
    let components = q.to_array();
    let max_abs = components.map(f64::abs).into_iter().fold(0., f64::max);
    if !q.is_finite() || max_abs == 0. {
        return None;
    }
    // Scale before squaring. The reciprocal of a subnormal can overflow,
    // so divide each component directly.
    Some(DQuat::from_array(components.map(|v| v / max_abs)).normalize())
}

impl Pose51 {
    /// Decode root XYZ in metres followed by 51 local XYZW quaternions.
    /// Values are validated during FK, including when checking a whole clip.
    pub fn from_row(row: &[f64; ROW_LEN]) -> Self {
        Self {
            root_pos: DVec3::from_slice(row),
            rotations: std::array::from_fn(|i| DQuat::from_slice(&row[3 + 4 * i..])),
        }
    }

    /// Reject invalid roots and zero or non-finite rotations.
    pub fn forward_kinematics(&self) -> Option<World51> {
        self.forward_kinematics_with_detail(Detail::Full)
    }

    /// Forward kinematics with LOD [`Detail`] selection.
    ///
    /// - [`Detail::Full`]: validates and solves all 51 joints (identical to [`Self::forward_kinematics`]).
    /// - [`Detail::Body`]: validates and solves only the 21 [`BODY_PACKED_INDICES`] joints;
    ///   digit world rotations stay [`DQuat::IDENTITY`] and digit world positions copy their
    ///   parent palm (`world.positions[8]` / `world.positions[27]`).
    pub fn forward_kinematics_with_detail(&self, detail: Detail) -> Option<World51> {
        if !self.root_pos.is_finite() {
            return None;
        }
        let mut world = World51 {
            positions: [self.root_pos; JOINTS],
            rotations: [DQuat::IDENTITY; JOINTS],
        };
        // The public exchange rig derives offsets by differencing its
        // absolute neutral positions. Preserve that rounding for diagnostic ties.
        let mut neutral = [DVec3::Y * 0.91; JOINTS];
        world.rotations[0] = unit(self.rotations[0])?;
        match detail {
            Detail::Full => {
                for i in 1..JOINTS {
                    let (parent, offset) = bone(i);
                    neutral[i] = neutral[parent] + offset;
                    let offset = neutral[i] - neutral[parent];
                    let q = world.rotations[parent];
                    world.positions[i] = world.positions[parent] + q * offset;
                    world.rotations[i] = (q * unit(self.rotations[i])?).normalize();
                }
            }
            Detail::Body => {
                for &i in &BODY_PACKED_INDICES[1..] {
                    let (parent, offset) = bone(i);
                    neutral[i] = neutral[parent] + offset;
                    let offset = neutral[i] - neutral[parent];
                    let q = world.rotations[parent];
                    world.positions[i] = world.positions[parent] + q * offset;
                    world.rotations[i] = (q * unit(self.rotations[i])?).normalize();
                }
                let left_palm_pos = world.positions[8];
                world.positions[9..=23].fill(left_palm_pos);
                let right_palm_pos = world.positions[27];
                world.positions[28..=42].fill(right_palm_pos);
            }
        }
        Some(world)
    }
}

/// Validated world transforms. Use [`carry_digits`] for late wrist edits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct World51 {
    positions: [DVec3; JOINTS],
    rotations: [DQuat; JOINTS],
}

impl World51 {
    pub fn positions(&self) -> &[DVec3; JOINTS] {
        &self.positions
    }
    pub fn rotations(&self) -> &[DQuat; JOINTS] {
        &self.rotations
    }

    pub fn to_local(&self) -> Pose51 {
        self.to_local_with_detail(Detail::Full)
    }

    /// Converts world transforms back to local joint rotations with LOD [`Detail`] selection.
    ///
    /// Under [`Detail::Body`], localizes only the 21 [`BODY_PACKED_INDICES`] joints and
    /// sets all 30 digit slots (`9..=23`, `28..=42`) to [`DQuat::IDENTITY`].
    pub fn to_local_with_detail(&self, detail: Detail) -> Pose51 {
        match detail {
            Detail::Full => {
                let mut pose = Pose51 {
                    root_pos: self.positions[0],
                    rotations: self.rotations,
                };
                for i in 1..JOINTS {
                    pose.rotations[i] =
                        (self.rotations[bone(i).0].inverse() * self.rotations[i]).normalize();
                }
                pose
            }
            Detail::Body => {
                let mut pose = Pose51 {
                    root_pos: self.positions[0],
                    rotations: [DQuat::IDENTITY; JOINTS],
                };
                pose.rotations[0] = self.rotations[0];
                for &i in &BODY_PACKED_INDICES[1..] {
                    pose.rotations[i] =
                        (self.rotations[bone(i).0].inverse() * self.rotations[i]).normalize();
                }
                pose
            }
        }
    }
}

/// Applies a zero-allocation analytical hand grip curl to the 15 finger and thumb joints
/// of `side` (`grip_01` clamped to `[0.0, 1.0]`).
pub fn apply_analytical_grip(pose: &mut Pose51, side: Side, grip_01: f32) {
    let grip = if grip_01.is_finite() {
        f64::from(grip_01.clamp(0.0, 1.0))
    } else {
        0.0
    };
    let w = palm(side);
    let sign = f64::from(side.sign());
    if grip <= 0.0 {
        pose.rotations[w + 1..=w + 15].fill(DQuat::IDENTITY);
        return;
    }
    const FINGER_CURL_DEG: [f64; 3] = [34.0, 72.0, 40.0];
    for i in 0..4 {
        for (k, &deg) in FINGER_CURL_DEG.iter().enumerate() {
            let j = w + 1 + i * 3 + k;
            pose.rotations[j] =
                DQuat::from_rotation_z((-sign * deg * grip).to_radians()).normalize();
        }
    }
    const THUMB_OPPOSE_DEG: [f64; 3] = [20.0, 16.0, 12.0];
    for (k, &deg) in THUMB_OPPOSE_DEG.iter().enumerate() {
        let j = w + 13 + k;
        let pitch = if k == 0 {
            (10.0 * grip).to_radians()
        } else {
            0.0
        };
        let yaw = (-sign * deg * grip).to_radians();
        let roll = (-sign * 10.0 * grip).to_radians();
        pose.rotations[j] = DQuat::from_euler(EulerRot::YZX, yaw, roll, pitch).normalize();
    }
}

/// Set an absolute world-space palm rotation, carrying all fifteen links
/// around the wrist. Returns None without mutation for invalid input.
pub fn carry_digits(world: &mut World51, side: Side, new_palm: DQuat) -> Option<()> {
    let hand = palm(side);
    let new_palm = unit(new_palm)?;
    let change = (new_palm * world.rotations[hand].inverse()).normalize();
    let pivot = world.positions[hand];
    world.rotations[hand] = new_palm;
    for i in hand + 1..=hand + 15 {
        world.rotations[i] = (change * world.rotations[i]).normalize();
        world.positions[i] = pivot + change * (world.positions[i] - pivot);
    }
    Some(())
}
