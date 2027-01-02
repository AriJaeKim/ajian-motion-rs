//! VRM 1.0 humanoid pose retargeter for `ajian-motion` (Rust port of Ajian Motion's
//! MIT procedural humanoid motion engine).
//!
//! Maps procedural [`Pose`] frames from a canonical Ajian humanoid rig (defaulting to
//! [`crate::rig::RestRig::default`]'s A-pose rest skeleton) onto any target VRM 1.0
//! humanoid skeleton (T-pose, A-pose, normalized or unnormalized rest frames, with or
//! without optional finger bones):
//!
//! - Limb segments (`UpperArm`, `LowerArm`, `UpperLeg`, `LowerLeg`) use rest-pose
//!   delta alignment `D_src * aim_safe(u_target, u_source)` so arbitrary T-pose /
//!   A-pose arm and leg rest angles map cleanly to the source pose.
//! - Hands (`LeftHand`, `RightHand`) use 3D orthonormal palm basis mapping
//!   `D_src * palm_src * palm_tgt^T` (`D * palm^T`), capturing both wrist pitch/yaw
//!   and pronation/supination roll.
//! - Because VRM 1.0 marks all finger bones optional, when proximal finger rest
//!   positions are absent the target palm basis gracefully falls back to the
//!   forearm direction combined with the target hand's rest orientation.
//! - All vector alignments go through [`aim_safe`], which is guaranteed free of
//!   panics and `NaN`s even for antiparallel, zero, or non-finite vectors.

use glam::{Mat3, Quat, Vec3};
use serde::{Deserialize, Serialize};

use crate::held::{Held, KeyPacker, SteadyKey};
use crate::rig::{RestRig, align_vectors, safe_normalize_quat};
pub use crate::types::TOPOLOGICAL_ORDER;
use crate::types::{Detail, JointId, Pose};

/// Optional rest-pose world positions of the three palm-defining proximal finger
/// joints for one hand (all optional under VRM 1.0).
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct HandFingerPositions {
    /// Rest world position of `{left|right}IndexProximal`, if present.
    pub index_proximal: Option<Vec3>,
    /// Rest world position of `{left|right}MiddleProximal`, if present.
    pub middle_proximal: Option<Vec3>,
    /// Rest world position of `{left|right}LittleProximal`, if present.
    pub little_proximal: Option<Vec3>,
}

impl HandFingerPositions {
    /// Constructs a complete set of palm-defining proximal finger rest positions.
    #[inline]
    pub const fn new(index_proximal: Vec3, middle_proximal: Vec3, little_proximal: Vec3) -> Self {
        Self {
            index_proximal: Some(index_proximal),
            middle_proximal: Some(middle_proximal),
            little_proximal: Some(little_proximal),
        }
    }

    /// Returns `true` when all three palm-defining finger joints are populated.
    #[inline]
    pub const fn is_complete(&self) -> bool {
        self.index_proximal.is_some()
            && self.middle_proximal.is_some()
            && self.little_proximal.is_some()
    }
}

/// Target VRM 1.0 humanoid skeleton description in rest pose.
///
/// Coordinates use Ajian Motion's convention: metres, `+X` actor's right,
/// `+Y` up, `+Z` forward.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TargetRig {
    /// Rest-pose world positions of all 22 humanoid joints.
    pub rest_positions: [Vec3; JointId::COUNT],
    /// Rest-pose local bone rotations of all 22 humanoid joints.
    /// For VRM 1.0 normalized rigs these are all [`Quat::IDENTITY`].
    pub rest_rotations: [Quat; JointId::COUNT],
    /// Optional left-hand proximal finger rest positions (absent on finger-less VRM 1.0 rigs).
    pub left_fingers: HandFingerPositions,
    /// Optional right-hand proximal finger rest positions (absent on finger-less VRM 1.0 rigs).
    pub right_fingers: HandFingerPositions,
}

impl Default for TargetRig {
    fn default() -> Self {
        Self::canonical_t_pose()
    }
}

impl TargetRig {
    /// Constructs a VRM 1.0 normalized target rig (`rest_rotations = IDENTITY`,
    /// no finger bones) from rest-pose world joint positions.
    pub fn from_rest_positions(rest_positions: [Vec3; JointId::COUNT]) -> Self {
        Self {
            rest_positions,
            rest_rotations: [Quat::IDENTITY; JointId::COUNT],
            left_fingers: HandFingerPositions::default(),
            right_fingers: HandFingerPositions::default(),
        }
    }

    /// Constructs a VRM 1.0 normalized target rig from right-handed glTF / VRM 1.0 / Bevy
    /// rest-pose world joint positions (`+X` actor left, `+Y` up, `+Z` forward), reflecting
    /// `X -> -X` into Ajian's internal coordinate frame (`+X` actor right, `+Y` up, `+Z` forward).
    ///
    /// Note: chained [`Self::with_fingers`] and [`Self::with_rest_rotations`] expect values
    /// already in Ajian space (`+X` actor right, `+Y` up, `+Z` forward).
    pub fn from_right_handed_positions(rest_positions_rh: [Vec3; JointId::COUNT]) -> Self {
        let mut rest_positions = [Vec3::ZERO; JointId::COUNT];
        for (dst, &src) in rest_positions.iter_mut().zip(rest_positions_rh.iter()) {
            *dst = Vec3::new(-src.x, src.y, src.z);
        }
        Self::from_rest_positions(rest_positions)
    }

    /// Attaches optional left and right proximal finger rest positions.
    #[inline]
    pub fn with_fingers(
        mut self,
        left_fingers: HandFingerPositions,
        right_fingers: HandFingerPositions,
    ) -> Self {
        self.left_fingers = left_fingers;
        self.right_fingers = right_fingers;
        self
    }

    /// Sets custom rest-pose local bone rotations (for unnormalized glTF / VRM 0.x rigs).
    #[inline]
    pub fn with_rest_rotations(mut self, rest_rotations: [Quat; JointId::COUNT]) -> Self {
        self.rest_rotations = rest_rotations;
        self
    }

    /// Constructs a target rig matching an Ajian [`RestRig`] (A-pose) with matching
    /// aligned proximal finger rest positions.
    pub fn from_rest_rig(rig: &RestRig) -> Self {
        let rest_positions = rig.rest_positions();
        let (left_fingers, right_fingers) = canonical_rest_rig_fingers(&rest_positions);
        Self {
            rest_positions,
            rest_rotations: [Quat::IDENTITY; JointId::COUNT],
            left_fingers,
            right_fingers,
        }
    }

    /// Canonical Ajian / VRM 1.0 T-pose rig with complete finger rest positions.
    pub fn canonical_t_pose() -> Self {
        let rest_positions = canonical_t_pose_positions();
        let (left_fingers, right_fingers) = canonical_t_pose_fingers(&rest_positions);
        Self {
            rest_positions,
            rest_rotations: [Quat::IDENTITY; JointId::COUNT],
            left_fingers,
            right_fingers,
        }
    }

    /// Canonical VRM 1.0 A-pose rig with arms dropped downward from T-pose by
    /// `arm_drop_rad` (positive drops arms toward `-Y`) and optional finger bones.
    pub fn canonical_a_pose(arm_drop_rad: f32, with_fingers: bool) -> Self {
        let mut pos = canonical_t_pose_positions();

        let left_rot = Quat::from_rotation_z(arm_drop_rad);
        let right_rot = Quat::from_rotation_z(-arm_drop_rad);

        // Rotate left arm joints about LeftUpperArm.
        let l_pivot = pos[JointId::LeftUpperArm as usize];
        for j in [JointId::LeftLowerArm, JointId::LeftHand] {
            let idx = j as usize;
            pos[idx] = l_pivot + left_rot * (pos[idx] - l_pivot);
        }

        // Rotate right arm joints about RightUpperArm.
        let r_pivot = pos[JointId::RightUpperArm as usize];
        for j in [JointId::RightLowerArm, JointId::RightHand] {
            let idx = j as usize;
            pos[idx] = r_pivot + right_rot * (pos[idx] - r_pivot);
        }

        let (left_fingers, right_fingers) = if with_fingers {
            let (base_l, base_r) = canonical_t_pose_fingers(&canonical_t_pose_positions());
            let map_finger =
                |p: Option<Vec3>, pivot: Vec3, rot: Quat| p.map(|v| pivot + rot * (v - pivot));
            (
                HandFingerPositions {
                    index_proximal: map_finger(base_l.index_proximal, l_pivot, left_rot),
                    middle_proximal: map_finger(base_l.middle_proximal, l_pivot, left_rot),
                    little_proximal: map_finger(base_l.little_proximal, l_pivot, left_rot),
                },
                HandFingerPositions {
                    index_proximal: map_finger(base_r.index_proximal, r_pivot, right_rot),
                    middle_proximal: map_finger(base_r.middle_proximal, r_pivot, right_rot),
                    little_proximal: map_finger(base_r.little_proximal, r_pivot, right_rot),
                },
            )
        } else {
            (
                HandFingerPositions::default(),
                HandFingerPositions::default(),
            )
        };

        Self {
            rest_positions: pos,
            rest_rotations: [Quat::IDENTITY; JointId::COUNT],
            left_fingers,
            right_fingers,
        }
    }

    /// Computes accumulated rest-pose world bone rotations for all 22 joints.
    pub fn rest_world_rotations(&self) -> [Quat; JointId::COUNT] {
        let mut world = [Quat::IDENTITY; JointId::COUNT];
        for joint in TOPOLOGICAL_ORDER {
            let idx = joint as usize;
            let local = safe_normalize_quat(self.rest_rotations[idx]);
            world[idx] = match joint.parent() {
                Some(parent) => (world[parent as usize] * local).normalize(),
                None => local,
            };
        }
        world
    }
}

/// Configuration options for humanoid pose retargeting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RetargetOptions {
    /// Rest-pose world positions of the source rig (defaults to [`RestRig::default`] A-pose).
    pub source_rest_positions: [Vec3; JointId::COUNT],
    /// Source rig left-hand proximal finger rest positions.
    pub source_left_fingers: HandFingerPositions,
    /// Source rig right-hand proximal finger rest positions.
    pub source_right_fingers: HandFingerPositions,
    /// Scale and hip-pivot-compensate root translation by the leg-length ratio (default: `true`).
    pub scale_root_translation: bool,
    /// Align limb rest vectors (`UpperArm`, `LowerArm`, `UpperLeg`, `LowerLeg`) via
    /// rest-pose delta alignment for T-pose / A-pose compatibility (default: `true`).
    pub align_limb_rest_pose: bool,
    /// Align hands via rest-pose palm basis mapping `D * palm_src * palm_tgt^T` with
    /// automatic forearm + rest-hand fallback when finger bones are absent (default: `true`).
    pub align_hand_palm_basis: bool,
    /// Kinematic evaluation detail tier (default: [`Detail::Full`]).
    ///
    /// Under [`Detail::Body`], skips 3D finger-derived palm basis construction and carries
    /// wrist rotation directly from the forearm-aligned rest delta.
    #[serde(default)]
    pub detail: Detail,
}

impl Default for RetargetOptions {
    fn default() -> Self {
        let source_rest_positions = RestRig::default().rest_positions();
        let (source_left_fingers, source_right_fingers) =
            canonical_rest_rig_fingers(&source_rest_positions);
        Self {
            source_rest_positions,
            source_left_fingers,
            source_right_fingers,
            scale_root_translation: true,
            align_limb_rest_pose: true,
            align_hand_palm_basis: true,
            detail: Detail::Full,
        }
    }
}

impl RetargetOptions {
    /// Returns [`RetargetOptions`] configured for a canonical T-pose source rig
    /// (for callers retargeting from an external T-pose source rather than [`RestRig::default`]).
    pub fn t_pose_source() -> Self {
        let source_rest_positions = canonical_t_pose_positions();
        let (source_left_fingers, source_right_fingers) =
            canonical_t_pose_fingers(&source_rest_positions);
        Self {
            source_rest_positions,
            source_left_fingers,
            source_right_fingers,
            scale_root_translation: true,
            align_limb_rest_pose: true,
            align_hand_palm_basis: true,
            detail: Detail::Full,
        }
    }
}

/// Returns canonical Ajian T-pose rest-pose world positions (metres, `+X` right,
/// `+Y` up, `+Z` forward).
pub fn canonical_t_pose_positions() -> [Vec3; JointId::COUNT] {
    let mut p = [Vec3::ZERO; JointId::COUNT];
    p[JointId::Hips as usize] = Vec3::new(0.0, 0.91, 0.0);
    p[JointId::Spine as usize] = Vec3::new(0.0, 1.065, 0.008);
    p[JointId::Chest as usize] = Vec3::new(0.0, 1.195, 0.017);
    p[JointId::UpperChest as usize] = Vec3::new(0.0, 1.295, 0.017);
    p[JointId::Neck as usize] = Vec3::new(0.0, 1.383, 0.017);
    p[JointId::Head as usize] = Vec3::new(0.0, 1.488, 0.017);

    // Left arm along -X (actor's left).
    p[JointId::LeftShoulder as usize] = Vec3::new(-0.045, 1.335, 0.017);
    p[JointId::LeftUpperArm as usize] = Vec3::new(-0.155, 1.335, 0.017);
    p[JointId::LeftLowerArm as usize] = Vec3::new(-0.415, 1.335, 0.017);
    p[JointId::LeftHand as usize] = Vec3::new(-0.655, 1.335, 0.017);

    // Right arm along +X (actor's right).
    p[JointId::RightShoulder as usize] = Vec3::new(0.045, 1.335, 0.017);
    p[JointId::RightUpperArm as usize] = Vec3::new(0.155, 1.335, 0.017);
    p[JointId::RightLowerArm as usize] = Vec3::new(0.415, 1.335, 0.017);
    p[JointId::RightHand as usize] = Vec3::new(0.655, 1.335, 0.017);

    // Legs down -Y, feet/toes forward +Z.
    p[JointId::LeftUpperLeg as usize] = Vec3::new(-0.078, 0.91, 0.01);
    p[JointId::LeftLowerLeg as usize] = Vec3::new(-0.078, 0.495, 0.01);
    p[JointId::LeftFoot as usize] = Vec3::new(-0.078, 0.075, 0.01);
    p[JointId::LeftToe as usize] = Vec3::new(-0.078, 0.025, 0.13);

    p[JointId::RightUpperLeg as usize] = Vec3::new(0.078, 0.91, 0.01);
    p[JointId::RightLowerLeg as usize] = Vec3::new(0.078, 0.495, 0.01);
    p[JointId::RightFoot as usize] = Vec3::new(0.078, 0.075, 0.01);
    p[JointId::RightToe as usize] = Vec3::new(0.078, 0.025, 0.13);
    p
}

/// Returns canonical T-pose proximal finger rest positions for left and right hands.
pub fn canonical_t_pose_fingers(
    positions: &[Vec3; JointId::COUNT],
) -> (HandFingerPositions, HandFingerPositions) {
    let lh = positions[JointId::LeftHand as usize];
    let rh = positions[JointId::RightHand as usize];

    let left = HandFingerPositions::new(
        lh + Vec3::new(-0.075, 0.0, 0.025),
        lh + Vec3::new(-0.078, 0.0, 0.0),
        lh + Vec3::new(-0.075, 0.0, -0.025),
    );
    let right = HandFingerPositions::new(
        rh + Vec3::new(0.075, 0.0, 0.025),
        rh + Vec3::new(0.078, 0.0, 0.0),
        rh + Vec3::new(0.075, 0.0, -0.025),
    );
    (left, right)
}

/// Returns forearm-aligned proximal finger rest positions for an arbitrary rest pose
/// (such as [`RestRig::default`]'s A-pose), rotating the canonical T-pose hand offsets
/// onto each hand's actual rest forearm vector.
pub fn canonical_rest_rig_fingers(
    positions: &[Vec3; JointId::COUNT],
) -> (HandFingerPositions, HandFingerPositions) {
    let lh = positions[JointId::LeftHand as usize];
    let rh = positions[JointId::RightHand as usize];
    let l_forearm = lh - positions[JointId::LeftLowerArm as usize];
    let r_forearm = rh - positions[JointId::RightLowerArm as usize];

    let l_rot = aim_safe(Vec3::NEG_X, l_forearm);
    let r_rot = aim_safe(Vec3::X, r_forearm);

    let left = HandFingerPositions::new(
        lh + l_rot * Vec3::new(-0.075, 0.0, 0.025),
        lh + l_rot * Vec3::new(-0.078, 0.0, 0.0),
        lh + l_rot * Vec3::new(-0.075, 0.0, -0.025),
    );
    let right = HandFingerPositions::new(
        rh + r_rot * Vec3::new(0.075, 0.0, 0.025),
        rh + r_rot * Vec3::new(0.078, 0.0, 0.0),
        rh + r_rot * Vec3::new(0.075, 0.0, -0.025),
    );
    (left, right)
}

/// Computes the shortest-arc unit quaternion rotating direction `from` onto `to`,
/// safely handling antiparallel, parallel, zero-length, and non-finite vectors
/// without panicking or producing `NaN`.
///
/// Delegates to [`crate::rig::align_vectors`].
#[inline]
pub fn aim_safe(from: Vec3, to: Vec3) -> Quat {
    align_vectors(from, to)
}

/// Builds a right-handed orthonormal palm basis `Mat3 = [u, z × u, z]` where:
/// - column 0 (`u`): normalized distal direction (wrist -> middle finger or forearm),
/// - column 2 (`z`): normalized palm normal `unit(u × knuckle_hint)`,
/// - column 1 (`z × u`): orthonormal across-knuckles direction in the palm plane.
///
/// Never panics or produces `NaN`; falls back through orthogonal cardinal axes if
/// `knuckle_hint` is degenerate or collinear with `distal`.
pub fn palm_frame_safe(distal: Vec3, knuckle_hint: Vec3) -> Mat3 {
    if !distal.is_finite() || distal.length_squared() <= 1e-12 {
        return Mat3::IDENTITY;
    }
    let u = distal.normalize();

    let z = if knuckle_hint.is_finite() && u.cross(knuckle_hint).length_squared() > 1e-10 {
        u.cross(knuckle_hint).normalize()
    } else {
        let mut chosen = Vec3::Y;
        for candidate in [Vec3::Z, Vec3::Y, Vec3::X] {
            let c = u.cross(candidate);
            if c.length_squared() > 1e-10 {
                chosen = c.normalize();
                break;
            }
        }
        chosen
    };

    let y = z.cross(u).normalize();
    Mat3::from_cols(u, y, z)
}

/// Constructs a hand's rest-pose palm basis matrix, using optional VRM 1.0 finger
/// positions when present and gracefully falling back to the forearm direction +
/// rest hand pose when finger bones are absent.
pub fn resolve_palm_frame(
    lower_arm_pos: Vec3,
    hand_pos: Vec3,
    rest_hand_world_rot: Quat,
    fingers: &HandFingerPositions,
    default_side_sign: f32,
) -> Mat3 {
    let rest_hand_rot = safe_normalize_quat(rest_hand_world_rot);

    // Primary distal axis: wrist -> middleProximal if present, else forearm direction.
    let distal = fingers
        .middle_proximal
        .filter(|p| p.is_finite())
        .map(|mid| mid - hand_pos)
        .filter(|v| v.length_squared() > 1e-10)
        .unwrap_or_else(|| {
            let forearm = hand_pos - lower_arm_pos;
            if forearm.is_finite() && forearm.length_squared() > 1e-10 {
                forearm
            } else {
                rest_hand_rot * Vec3::new(default_side_sign, 0.0, 0.0)
            }
        });

    // Across-knuckles hint: indexProximal - littleProximal if both present, else rest hand +Z.
    let knuckle_hint = match (fingers.index_proximal, fingers.little_proximal) {
        (Some(idx), Some(lit)) if idx.is_finite() && lit.is_finite() => {
            let span = idx - lit;
            if span.length_squared() > 1e-10 && distal.cross(span).length_squared() > 1e-10 {
                span
            } else {
                rest_hand_rot * Vec3::Z
            }
        }
        _ => rest_hand_rot * Vec3::Z,
    };

    palm_frame_safe(distal, knuckle_hint)
}

/// Computes leg-length ratio `target_leg_len / source_leg_len` averaged across both legs.
fn leg_length_ratio(
    source_rest: &[Vec3; JointId::COUNT],
    target_rest: &[Vec3; JointId::COUNT],
) -> f32 {
    let leg_len = |pos: &[Vec3; JointId::COUNT], upper: JointId, lower: JointId, foot: JointId| {
        let a = (pos[lower as usize] - pos[upper as usize]).length();
        let b = (pos[foot as usize] - pos[lower as usize]).length();
        a + b
    };

    let mut sum = 0.0_f32;
    let mut count = 0u32;
    for (u, l, f) in [
        (
            JointId::LeftUpperLeg,
            JointId::LeftLowerLeg,
            JointId::LeftFoot,
        ),
        (
            JointId::RightUpperLeg,
            JointId::RightLowerLeg,
            JointId::RightFoot,
        ),
    ] {
        let s = leg_len(source_rest, u, l, f);
        let t = leg_len(target_rest, u, l, f);
        if s.is_finite() && t.is_finite() && s > 1e-5 && t > 1e-5 {
            sum += t / s;
            count += 1;
        }
    }

    if count > 0 {
        return sum / count as f32;
    }

    // Fallback to hips height ratio if leg offsets are degenerate.
    let s_hips = source_rest[JointId::Hips as usize].y;
    let t_hips = target_rest[JointId::Hips as usize].y;
    if s_hips.is_finite() && t_hips.is_finite() && s_hips.abs() > 1e-5 && t_hips.abs() > 1e-5 {
        (t_hips / s_hips).abs()
    } else {
        1.0
    }
}

const LIMB_SEGMENTS: [(JointId, JointId); 8] = [
    (JointId::LeftUpperArm, JointId::LeftLowerArm),
    (JointId::LeftLowerArm, JointId::LeftHand),
    (JointId::RightUpperArm, JointId::RightLowerArm),
    (JointId::RightLowerArm, JointId::RightHand),
    (JointId::LeftUpperLeg, JointId::LeftLowerLeg),
    (JointId::LeftLowerLeg, JointId::LeftFoot),
    (JointId::RightUpperLeg, JointId::RightLowerLeg),
    (JointId::RightLowerLeg, JointId::RightFoot),
];

/// Exact lossless stack key width in 32-bit words for [`retarget_pose_held`]:
/// 4 option words + 22 target positions (66) + 22 target rotations (88)
/// + 6 optional target finger positions (24) + 22 source positions (66)
/// + 6 optional source finger positions (24) = 272 words.
pub const RETARGET_KEY_WORDS: usize =
    4 + JointId::COUNT * 3 + JointId::COUNT * 4 + 6 * 4 + JointId::COUNT * 3 + 6 * 4;

/// Convenience alias for a lossless [`Held`] cell storing [`RetargetMemo`].
pub type RetargetHeld = Held<RetargetMemo, RETARGET_KEY_WORDS>;

/// Frame-invariant retargeting geometry cached in [`Held<RetargetMemo, RETARGET_KEY_WORDS>`]
/// across steady `(TargetRig, RetargetOptions)` windows.
#[derive(Debug, Clone, Copy)]
pub struct RetargetMemo {
    tgt_rest_world: [Quat; JointId::COUNT],
    align_limb_rest_pose: bool,
    limb_align: [Quat; 8],
    use_palm_basis: bool,
    carry_forearm_to_hand: bool,
    palm_src_x_tgt_t: [Mat3; 2],
    scale_root_translation: bool,
    leg_scale: f32,
    src_mid_offset: Vec3,
    tgt_mid_offset: Vec3,
    y_adjust: f32,
}

impl RetargetMemo {
    /// Precomputes all target- and option-dependent retargeting transforms without allocating.
    pub fn new(target: &TargetRig, options: &RetargetOptions) -> Self {
        let src_rest = &options.source_rest_positions;
        let tgt_rest = &target.rest_positions;
        let tgt_rest_world = target.rest_world_rotations();

        let mut limb_align = [Quat::IDENTITY; 8];
        if options.align_limb_rest_pose {
            for (slot, &(joint, child)) in limb_align.iter_mut().zip(LIMB_SEGMENTS.iter()) {
                let u_src = src_rest[child as usize] - src_rest[joint as usize];
                let u_tgt = tgt_rest[child as usize] - tgt_rest[joint as usize];
                *slot = aim_safe(u_tgt, u_src);
            }
        }

        let use_palm_basis = options.align_hand_palm_basis && options.detail.includes_digits();
        let carry_forearm_to_hand =
            options.align_limb_rest_pose && !options.detail.includes_digits();
        let mut palm_src_x_tgt_t = [Mat3::IDENTITY; 2];
        if use_palm_basis {
            let hand_specs = [
                (
                    JointId::LeftLowerArm,
                    JointId::LeftHand,
                    &options.source_left_fingers,
                    &target.left_fingers,
                    -1.0_f32,
                ),
                (
                    JointId::RightLowerArm,
                    JointId::RightHand,
                    &options.source_right_fingers,
                    &target.right_fingers,
                    1.0_f32,
                ),
            ];
            for (slot, (lower_arm, hand, src_fingers, tgt_fingers, side_sign)) in
                palm_src_x_tgt_t.iter_mut().zip(hand_specs)
            {
                let l_idx = lower_arm as usize;
                let h_idx = hand as usize;
                let palm_src = resolve_palm_frame(
                    src_rest[l_idx],
                    src_rest[h_idx],
                    Quat::IDENTITY,
                    src_fingers,
                    side_sign,
                );
                let palm_tgt = resolve_palm_frame(
                    tgt_rest[l_idx],
                    tgt_rest[h_idx],
                    tgt_rest_world[h_idx],
                    tgt_fingers,
                    side_sign,
                );
                *slot = palm_src * palm_tgt.transpose();
            }
        }

        let (leg_scale, src_mid_offset, tgt_mid_offset, y_adjust) =
            if options.scale_root_translation {
                let scale = leg_length_ratio(src_rest, tgt_rest);
                let src_mid = 0.5
                    * (src_rest[JointId::LeftUpperLeg as usize]
                        + src_rest[JointId::RightUpperLeg as usize])
                    - src_rest[JointId::Hips as usize];
                let tgt_mid = 0.5
                    * (tgt_rest[JointId::LeftUpperLeg as usize]
                        + tgt_rest[JointId::RightUpperLeg as usize])
                    - tgt_rest[JointId::Hips as usize];
                let raw_y_adjust = 0.5
                    * ((tgt_rest[JointId::LeftFoot as usize].y
                        - src_rest[JointId::LeftFoot as usize].y * scale)
                        + (tgt_rest[JointId::RightFoot as usize].y
                            - src_rest[JointId::RightFoot as usize].y * scale));
                let y_adj = if raw_y_adjust.is_finite() {
                    raw_y_adjust
                } else {
                    0.0
                };
                (scale, src_mid, tgt_mid, y_adj)
            } else {
                (1.0, Vec3::ZERO, Vec3::ZERO, 0.0)
            };

        Self {
            tgt_rest_world,
            align_limb_rest_pose: options.align_limb_rest_pose,
            limb_align,
            use_palm_basis,
            carry_forearm_to_hand,
            palm_src_x_tgt_t,
            scale_root_translation: options.scale_root_translation,
            leg_scale,
            src_mid_offset,
            tgt_mid_offset,
            y_adjust,
        }
    }
}

struct RetargetKey<'a> {
    target: &'a TargetRig,
    options: &'a RetargetOptions,
}

impl SteadyKey<RETARGET_KEY_WORDS> for RetargetKey<'_> {
    fn steady_key(&self) -> [u32; RETARGET_KEY_WORDS] {
        let mut p = KeyPacker::<RETARGET_KEY_WORDS>::new();
        p.push_bool(self.options.scale_root_translation)
            .push_bool(self.options.align_limb_rest_pose)
            .push_bool(self.options.align_hand_palm_basis)
            .push_u32(match self.options.detail {
                Detail::Full => 0,
                Detail::Body => 1,
            });
        for &pos in &self.target.rest_positions {
            p.push_vec3(pos);
        }
        for &rot in &self.target.rest_rotations {
            p.push_quat(rot);
        }
        for f in [&self.target.left_fingers, &self.target.right_fingers] {
            p.push_opt_vec3(f.index_proximal)
                .push_opt_vec3(f.middle_proximal)
                .push_opt_vec3(f.little_proximal);
        }
        for &pos in &self.options.source_rest_positions {
            p.push_vec3(pos);
        }
        for f in [
            &self.options.source_left_fingers,
            &self.options.source_right_fingers,
        ] {
            p.push_opt_vec3(f.index_proximal)
                .push_opt_vec3(f.middle_proximal)
                .push_opt_vec3(f.little_proximal);
        }
        debug_assert_eq!(p.len(), RETARGET_KEY_WORDS);
        p.finish()
    }
}

fn retarget_pose_from_memo(source: &Pose, memo: &RetargetMemo) -> Pose {
    // 1. Accumulate source world delta rotations `D_src[j]` in parent-before-child order.
    let mut d_src = [Quat::IDENTITY; JointId::COUNT];
    for joint in TOPOLOGICAL_ORDER {
        let idx = joint as usize;
        let local = safe_normalize_quat(source.rotations[idx]);
        d_src[idx] = match joint.parent() {
            Some(parent) => (d_src[parent as usize] * local).normalize(),
            None => local,
        };
    }

    // 2. Start target world deltas `D_tgt[j]` from source world deltas.
    let mut d_tgt = d_src;

    // 3. Apply rest-pose delta alignment to articulated limb segments:
    //    D_tgt[j] = D_src[j] * aim_safe(u_target, u_source)
    if memo.align_limb_rest_pose {
        for (&(joint, _), &align) in LIMB_SEGMENTS.iter().zip(memo.limb_align.iter()) {
            let j = joint as usize;
            d_tgt[j] = (d_src[j] * align).normalize();
        }
    }

    // 4. Apply 3D palm basis mapping under `Detail::Full`, or carry wrist rotation directly
    //    from the forearm-aligned rest delta under `Detail::Body`.
    if memo.use_palm_basis {
        for (hand, &palm_map) in [JointId::LeftHand, JointId::RightHand]
            .into_iter()
            .zip(memo.palm_src_x_tgt_t.iter())
        {
            let h_idx = hand as usize;
            let d_hand_mat = Mat3::from_quat(d_src[h_idx]) * palm_map;
            d_tgt[h_idx] = safe_normalize_quat(Quat::from_mat3(&d_hand_mat));
        }
    } else if memo.carry_forearm_to_hand {
        // Indices 1 and 3 in `LIMB_SEGMENTS` are LeftLowerArm->LeftHand and RightLowerArm->RightHand.
        let lh = JointId::LeftHand as usize;
        let rh = JointId::RightHand as usize;
        d_tgt[lh] = (d_src[lh] * memo.limb_align[1]).normalize();
        d_tgt[rh] = (d_src[rh] * memo.limb_align[3]).normalize();
    }

    // 5. Convert target world deltas `D_tgt[j]` into target local bone rotations:
    //    W_tgt[j] = D_tgt[j] * R_rest_world[j]
    //    L_tgt[j] = W_tgt[parent(j)]^-1 * W_tgt[j]
    let mut w_tgt = [Quat::IDENTITY; JointId::COUNT];
    let mut out_rotations = [Quat::IDENTITY; JointId::COUNT];

    for joint in TOPOLOGICAL_ORDER {
        let idx = joint as usize;
        w_tgt[idx] = (d_tgt[idx] * memo.tgt_rest_world[idx]).normalize();
        out_rotations[idx] = match joint.parent() {
            Some(parent) => (w_tgt[parent as usize].conjugate() * w_tgt[idx]).normalize(),
            None => w_tgt[idx],
        };
    }

    // 6. Retarget root (hips) world position with leg-length scaling and hip-socket compensation.
    let src_root = if source.root_pos.is_finite() {
        source.root_pos
    } else {
        Vec3::ZERO
    };
    let root_pos = if memo.scale_root_translation {
        let d_hips = d_src[JointId::Hips as usize];
        let src_hip_mid = src_root + d_hips * memo.src_mid_offset;
        let mut root = src_hip_mid * memo.leg_scale - d_hips * memo.tgt_mid_offset;
        root.y += memo.y_adjust;
        root
    } else {
        src_root
    };

    Pose {
        root_pos,
        rotations: out_rotations,
    }
}

/// Retargets a single [`Pose`] from the canonical Ajian source rig onto `target`
/// using [`RetargetOptions::default`].
pub fn retarget_pose(source: &Pose, target: &TargetRig) -> Pose {
    retarget_pose_with_options(source, target, &RetargetOptions::default())
}

/// Retargets a single [`Pose`] from a configurable source rig onto `target`.
pub fn retarget_pose_with_options(
    source: &Pose,
    target: &TargetRig,
    options: &RetargetOptions,
) -> Pose {
    let memo = RetargetMemo::new(target, options);
    retarget_pose_from_memo(source, &memo)
}

/// Retargets a single [`Pose`] onto `target` with zero-allocation lossless
/// [`Held<RetargetMemo, RETARGET_KEY_WORDS>`] memoization across steady
/// `(TargetRig, RetargetOptions)` windows.
///
/// Output is bit-for-bit identical to [`retarget_pose_with_options`].
pub fn retarget_pose_held(
    source: &Pose,
    target: &TargetRig,
    options: &RetargetOptions,
    held: &mut Held<RetargetMemo, RETARGET_KEY_WORDS>,
) -> Pose {
    let key = RetargetKey { target, options };
    let memo = held.get_or_compute(&key, |k| RetargetMemo::new(k.target, k.options));
    retarget_pose_from_memo(source, memo)
}

/// Retargets a clip of [`Pose`] frames onto `target` with temporal quaternion
/// hemisphere continuity (avoiding sign flips between adjacent frames).
pub fn retarget_clip(frames: &[Pose], target: &TargetRig, options: &RetargetOptions) -> Vec<Pose> {
    let mut out: Vec<Pose> = Vec::with_capacity(frames.len());
    for pose in frames {
        let mut retargeted = retarget_pose_with_options(pose, target, options);
        if let Some(prev) = out.last() {
            for joint in JointId::ALL {
                let idx = joint as usize;
                if retargeted.rotations[idx].dot(prev.rotations[idx]) < 0.0 {
                    retargeted.rotations[idx] = -retargeted.rotations[idx];
                }
            }
        }
        out.push(retargeted);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Computes posed world delta `D_posed[j] = W_posed[j] * R_rest_world[j]^-1`
    /// from an output `Pose` on `target`.
    fn posed_world_deltas(pose: &Pose, target: &TargetRig) -> [Quat; JointId::COUNT] {
        let rest_world = target.rest_world_rotations();
        let mut w_posed = [Quat::IDENTITY; JointId::COUNT];
        let mut d_posed = [Quat::IDENTITY; JointId::COUNT];
        for joint in TOPOLOGICAL_ORDER {
            let idx = joint as usize;
            w_posed[idx] = match joint.parent() {
                Some(p) => (w_posed[p as usize] * pose.rotations[idx]).normalize(),
                None => pose.rotations[idx].normalize(),
            };
            d_posed[idx] = (w_posed[idx] * rest_world[idx].conjugate()).normalize();
        }
        d_posed
    }

    #[test]
    fn topological_order_is_valid_parent_before_child() {
        let mut seen = [false; JointId::COUNT];
        for joint in TOPOLOGICAL_ORDER {
            if let Some(parent) = joint.parent() {
                assert!(
                    seen[parent as usize],
                    "parent {} must precede {}",
                    parent.name(),
                    joint.name()
                );
            }
            assert!(!seen[joint as usize]);
            seen[joint as usize] = true;
        }
        assert!(seen.iter().all(|&s| s));
    }

    #[test]
    fn aim_safe_handles_general_parallel_antiparallel_and_degenerate_vectors() {
        // General pairs
        let pairs = [
            (Vec3::X, Vec3::Y),
            (Vec3::X, Vec3::Z),
            (Vec3::new(1.0, -1.0, 0.25), Vec3::new(-0.3, 0.8, 0.5)),
            (Vec3::new(0.7, -0.7, 0.0), Vec3::X),
        ];
        for (from, to) in pairs {
            let q = aim_safe(from, to);
            assert!(q.is_finite() && (q.length() - 1.0).abs() < 1e-5);
            let rotated = q * from.normalize();
            assert!(
                (rotated - to.normalize()).length() < 1e-5,
                "aim_safe({from}, {to}) gave {rotated}, expected {}",
                to.normalize()
            );
        }

        // Parallel vectors -> identity
        let q_same = aim_safe(Vec3::new(2.0, -3.0, 1.0), Vec3::new(4.0, -6.0, 2.0));
        assert!(q_same.dot(Quat::IDENTITY).abs() > 1.0 - 1e-5);

        // Antiparallel vectors across all axes and diagonals -> exact 180 deg rotation, no NaN/panic
        let antiparallel_axes = [
            Vec3::X,
            Vec3::NEG_X,
            Vec3::Y,
            Vec3::NEG_Y,
            Vec3::Z,
            Vec3::NEG_Z,
            Vec3::new(1.0, 1.0, 1.0),
            Vec3::new(-0.3, 0.9, -0.2),
        ];
        for v in antiparallel_axes {
            let q = aim_safe(v, -v);
            assert!(q.is_finite(), "antiparallel aim_safe produced NaN for {v}");
            assert!(
                (q.length() - 1.0).abs() < 1e-5,
                "antiparallel aim_safe not unit for {v}: len={}",
                q.length()
            );
            let rotated = q * v.normalize();
            assert!(
                (rotated - (-v.normalize())).length() < 1e-5,
                "antiparallel aim_safe failed for {v}: got {rotated}"
            );
        }

        // Zero & non-finite vectors -> safe identity fallback
        for (a, b) in [
            (Vec3::ZERO, Vec3::X),
            (Vec3::X, Vec3::ZERO),
            (Vec3::ZERO, Vec3::ZERO),
            (Vec3::NAN, Vec3::Y),
            (Vec3::Y, Vec3::splat(f32::INFINITY)),
        ] {
            let q = aim_safe(a, b);
            assert!(q.is_finite());
            assert_eq!(q, Quat::IDENTITY);
        }
    }

    #[test]
    fn t_pose_to_t_pose_retarget_is_exact_identity() {
        let target = TargetRig::canonical_t_pose();
        let mut source = Pose {
            root_pos: Vec3::new(0.15, 0.91, 0.42),
            ..Pose::default()
        };
        source.set_rot(JointId::Hips, Quat::from_rotation_y(0.3));
        source.set_rot(JointId::Spine, Quat::from_rotation_x(0.12));
        source.set_rot(JointId::UpperChest, Quat::from_rotation_z(-0.08));
        source.set_rot(JointId::RightUpperArm, Quat::from_rotation_z(0.9));
        source.set_rot(JointId::RightLowerArm, Quat::from_rotation_y(-0.6));
        source.set_rot(JointId::RightHand, Quat::from_rotation_x(0.4));
        source.set_rot(JointId::LeftUpperLeg, Quat::from_rotation_x(-0.5));
        source.set_rot(JointId::LeftLowerLeg, Quat::from_rotation_x(0.8));

        let retargeted =
            retarget_pose_with_options(&source, &target, &RetargetOptions::t_pose_source());

        assert!(
            (retargeted.root_pos - source.root_pos).length() < 1e-5,
            "root_pos mismatch: {:?} vs {:?}",
            retargeted.root_pos,
            source.root_pos
        );
        for joint in JointId::ALL {
            let dot = retargeted.rot(joint).dot(source.rot(joint)).abs();
            assert!(
                dot > 1.0 - 1e-5,
                "joint {} mismatch: dot={dot}",
                joint.name()
            );
        }

        // Default RetargetOptions (RestRig A-pose) to RestRig A-pose must also be exact identity.
        let rest_target = TargetRig::from_rest_rig(&RestRig::default());
        let rest_retargeted = retarget_pose(&source, &rest_target);
        assert!((rest_retargeted.root_pos - source.root_pos).length() < 1e-5);
        for joint in JointId::ALL {
            let dot = rest_retargeted.rot(joint).dot(source.rot(joint)).abs();
            assert!(
                dot > 1.0 - 1e-5,
                "rest-rig identity mismatch at {}: dot={dot}",
                joint.name()
            );
        }
    }

    #[test]
    fn a_pose_retarget_aligns_arms_and_palms_with_and_without_finger_bones() {
        let drop_rad = 40.0_f32.to_radians();
        let a_with_fingers = TargetRig::canonical_a_pose(drop_rad, true);
        let a_without_fingers = TargetRig::canonical_a_pose(drop_rad, false);
        assert!(a_with_fingers.left_fingers.is_complete());
        assert!(a_with_fingers.right_fingers.is_complete());
        assert!(!a_without_fingers.left_fingers.is_complete());
        assert!(!a_without_fingers.right_fingers.is_complete());

        // Source pose: waving right hand, lowering left arm, pitching torso slightly.
        let mut source = Pose {
            root_pos: Vec3::new(0.0, 0.91, 0.0),
            ..Pose::default()
        };
        source.set_rot(JointId::Chest, Quat::from_rotation_y(0.15));
        source.set_rot(JointId::RightUpperArm, Quat::from_rotation_z(0.85));
        source.set_rot(JointId::RightLowerArm, Quat::from_rotation_z(0.55));
        source.set_rot(JointId::RightHand, Quat::from_rotation_x(0.35));
        source.set_rot(JointId::LeftUpperArm, Quat::from_rotation_z(0.75));
        source.set_rot(JointId::LeftLowerArm, Quat::from_rotation_y(0.25));
        source.set_rot(JointId::LeftHand, Quat::from_rotation_x(-0.2));

        // Compute source posed world directions on default RestRig (A-pose) AND T-pose source.
        let src_rig = TargetRig::canonical_t_pose();
        let t_opts = RetargetOptions::t_pose_source();
        let d_src = posed_world_deltas(&source, &src_rig);

        for (label, target) in [
            ("with_fingers", &a_with_fingers),
            ("without_fingers", &a_without_fingers),
        ] {
            let retargeted = retarget_pose_with_options(&source, target, &t_opts);
            let d_tgt = posed_world_deltas(&retargeted, target);

            // Check that every articulated arm bone points in the exact same world direction as source.
            for (joint, child) in [
                (JointId::LeftUpperArm, JointId::LeftLowerArm),
                (JointId::LeftLowerArm, JointId::LeftHand),
                (JointId::RightUpperArm, JointId::RightLowerArm),
                (JointId::RightLowerArm, JointId::RightHand),
            ] {
                let src_dir = (d_src[joint as usize]
                    * (src_rig.rest_positions[child as usize]
                        - src_rig.rest_positions[joint as usize]))
                    .normalize();
                let tgt_dir = (d_tgt[joint as usize]
                    * (target.rest_positions[child as usize]
                        - target.rest_positions[joint as usize]))
                    .normalize();
                assert!(
                    (src_dir - tgt_dir).length() < 1e-4,
                    "[{label}] limb {} direction mismatch: src={src_dir}, tgt={tgt_dir}",
                    joint.name()
                );
            }

            // Check that posed target palm frame matches posed source palm frame (both distal & palm normal).
            for (lower, hand, src_f, tgt_f, sign) in [
                (
                    JointId::LeftLowerArm,
                    JointId::LeftHand,
                    &src_rig.left_fingers,
                    &target.left_fingers,
                    -1.0,
                ),
                (
                    JointId::RightLowerArm,
                    JointId::RightHand,
                    &src_rig.right_fingers,
                    &target.right_fingers,
                    1.0,
                ),
            ] {
                let src_palm = resolve_palm_frame(
                    src_rig.rest_positions[lower as usize],
                    src_rig.rest_positions[hand as usize],
                    Quat::IDENTITY,
                    src_f,
                    sign,
                );
                let tgt_palm = resolve_palm_frame(
                    target.rest_positions[lower as usize],
                    target.rest_positions[hand as usize],
                    Quat::IDENTITY,
                    tgt_f,
                    sign,
                );

                let posed_src_palm = Mat3::from_quat(d_src[hand as usize]) * src_palm;
                let posed_tgt_palm = Mat3::from_quat(d_tgt[hand as usize]) * tgt_palm;
                for col in 0..3 {
                    let diff = (posed_src_palm.col(col) - posed_tgt_palm.col(col)).length();
                    assert!(
                        diff < 1e-3,
                        "[{label}] hand {} palm axis {col} mismatch: diff={diff}",
                        hand.name()
                    );
                }
            }
        }

        // Also confirm A-pose with fingers and A-pose without fingers agree to machine precision on every joint.
        let r_with = retarget_pose_with_options(&source, &a_with_fingers, &t_opts);
        let r_without = retarget_pose_with_options(&source, &a_without_fingers, &t_opts);
        for joint in JointId::ALL {
            let dot = r_with.rot(joint).dot(r_without.rot(joint)).abs();
            assert!(
                dot > 1.0 - 1e-5,
                "joint {} diverged between finger and finger-less fallback: dot={dot}",
                joint.name()
            );
        }

        // Also confirm default RetargetOptions (RestRig A-pose) maps cleanly onto canonical T-pose!
        let rest_src = TargetRig::from_rest_rig(&RestRig::default());
        let d_rest_src = posed_world_deltas(&source, &rest_src);
        let t_target = TargetRig::canonical_t_pose();
        let rest_to_t = retarget_pose(&source, &t_target);
        let d_t_tgt = posed_world_deltas(&rest_to_t, &t_target);
        for (joint, child) in [
            (JointId::LeftUpperArm, JointId::LeftLowerArm),
            (JointId::LeftLowerArm, JointId::LeftHand),
            (JointId::RightUpperArm, JointId::RightLowerArm),
            (JointId::RightLowerArm, JointId::RightHand),
        ] {
            let src_dir = (d_rest_src[joint as usize]
                * (rest_src.rest_positions[child as usize]
                    - rest_src.rest_positions[joint as usize]))
                .normalize();
            let tgt_dir = (d_t_tgt[joint as usize]
                * (t_target.rest_positions[child as usize]
                    - t_target.rest_positions[joint as usize]))
                .normalize();
            assert!(
                (src_dir - tgt_dir).length() < 1e-4,
                "[rest_to_t] limb {} direction mismatch: src={src_dir}, tgt={tgt_dir}",
                joint.name()
            );
        }
    }

    #[test]
    fn finger_bones_capture_pronated_palm_roll_and_rest_rot_fallback_recovers_it() {
        // Construct an A-pose rig where the right hand is ALSO pronated 90 deg around its distal axis
        // (so index-to-little points toward +Y instead of +Z).
        let drop_rad = 35.0_f32.to_radians();
        let mut rig_with_fingers = TargetRig::canonical_a_pose(drop_rad, true);
        let hand_pos = rig_with_fingers.rest_positions[JointId::RightHand as usize];
        let distal_axis = (hand_pos
            - rig_with_fingers.rest_positions[JointId::RightLowerArm as usize])
            .normalize();
        let roll_90 = Quat::from_axis_angle(distal_axis, std::f32::consts::FRAC_PI_2);

        // Rotate finger rest positions by 90 deg roll about the forearm/distal axis.
        let rot_pt = |p: Option<Vec3>| p.map(|v| hand_pos + roll_90 * (v - hand_pos));
        rig_with_fingers.right_fingers = HandFingerPositions {
            index_proximal: rot_pt(rig_with_fingers.right_fingers.index_proximal),
            middle_proximal: rot_pt(rig_with_fingers.right_fingers.middle_proximal),
            little_proximal: rot_pt(rig_with_fingers.right_fingers.little_proximal),
        };

        // Equivalent finger-less rig whose rest hand bone rotation carries the same 90 deg roll.
        let mut rest_rots = [Quat::IDENTITY; JointId::COUNT];
        rest_rots[JointId::RightHand as usize] = roll_90;
        let rig_fallback =
            TargetRig::canonical_a_pose(drop_rad, false).with_rest_rotations(rest_rots);

        let source = Pose::default(); // T-pose source: right palm normal points down (-Y).
        let t_opts = RetargetOptions::t_pose_source();
        let out_fingers = retarget_pose_with_options(&source, &rig_with_fingers, &t_opts);
        let out_fallback = retarget_pose_with_options(&source, &rig_fallback, &t_opts);

        let d_fingers = posed_world_deltas(&out_fingers, &rig_with_fingers);
        let d_fallback = posed_world_deltas(&out_fallback, &rig_fallback);

        // In rest pose, the pronated right hand's index-to-little vector was rotated by `roll_90`.
        // After retargeting to T-pose, applying the posed world delta must restore +Z (knuckle span)
        // and -Y (palm normal) on BOTH the finger-equipped and fallback rigs!
        let rest_knuckle_dir = (roll_90 * Vec3::Z).normalize();
        let posed_knuckle_fingers =
            (d_fingers[JointId::RightHand as usize] * rest_knuckle_dir).normalize();
        let posed_knuckle_fallback =
            (d_fallback[JointId::RightHand as usize] * rest_knuckle_dir).normalize();

        assert!(
            (posed_knuckle_fingers - Vec3::Z).length() < 1e-4,
            "finger palm basis did not unroll pronated hand: got {posed_knuckle_fingers}"
        );
        assert!(
            (posed_knuckle_fallback - Vec3::Z).length() < 1e-4,
            "fallback rest-hand palm basis did not unroll pronated hand: got {posed_knuckle_fallback}"
        );
    }

    #[test]
    fn root_pos_scales_proportionally_for_shorter_avatar() {
        let mut scaled_pos = RestRig::default().rest_positions();
        for v in &mut scaled_pos {
            *v *= 0.75;
        }
        let target = TargetRig::from_rest_positions(scaled_pos);
        let source = Pose {
            root_pos: Vec3::new(0.4, 0.91, 1.2),
            ..Pose::default()
        };

        let retargeted = retarget_pose(&source, &target);
        let expected = source.root_pos * 0.75;
        assert!(
            (retargeted.root_pos - expected).length() < 1e-5,
            "expected scaled root_pos {expected}, got {}",
            retargeted.root_pos
        );
    }

    #[test]
    fn retarget_clip_maintains_quaternion_hemisphere_continuity() {
        let target = TargetRig::canonical_a_pose(30.0_f32.to_radians(), false);
        let mut p0 = Pose::default();
        p0.set_rot(JointId::Hips, Quat::from_rotation_y(0.1));
        let mut p1 = Pose::default();
        // Force opposite hemisphere sign (-q represents the same rotation).
        p1.rotations[JointId::Hips as usize] = -Quat::from_rotation_y(0.15);

        let clip = retarget_clip(&[p0, p1], &target, &RetargetOptions::default());
        assert_eq!(clip.len(), 2);
        assert!(
            clip[0].rot(JointId::Hips).dot(clip[1].rot(JointId::Hips)) > 0.99,
            "expected continuous quaternion hemisphere across consecutive frames"
        );
    }
}
