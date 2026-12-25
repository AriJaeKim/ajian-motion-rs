//! Deterministic right-handed BVH exporter for `ajian-motion`.
//!
//! Ajian Motion's internal coordinate system is left-handed (`+X` actor's right,
//! `+Y` up, `+Z` forward, metres). Standard BVH viewers expect a right-handed
//! coordinate system (`+X` actor's left, `+Y` up, `+Z` forward, centimetres).
//!
//! Converting left-handed poses to right-handed BVH applies the X-axis reflection
//! `S = diag(-1, 1, 1)` to all offsets and root translations, and conjugates every
//! local rotation matrix `R' = S R S`, which for unit quaternions `(qx, qy, qz, qw)`
//! is exact component conjugation `(qx, -qy, -qz, qw)` prior to intrinsic `ZXY`
//! Euler decomposition.

use std::error::Error;
use std::fmt::{self, Write as _};

use glam::{EulerRot, Quat, Vec3};
use serde::{Deserialize, Serialize};

use crate::types::{JointId, Pose};

/// Target coordinate system handedness for BVH serialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum Handedness {
    /// Standard right-handed BVH space (`+X` actor's left, `+Y` up, `+Z` forward).
    ///
    /// Reflects X on bone offsets and root translations and conjugates local
    /// quaternions `(qx, -qy, -qz, qw)` before `ZXY` Euler decomposition so
    /// right-hand gestures remain on the actor's right side in BVH viewers.
    #[default]
    RightHanded,
    /// Raw Ajian left-handed space (`+X` actor's right, `+Y` up, `+Z` forward)
    /// without X-axis reflection.
    LeftHanded,
}

/// Configuration options for [`export_bvh`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BvhConfig {
    /// Output coordinate system handedness (default: [`Handedness::RightHanded`]).
    pub handedness: Handedness,
    /// Linear unit multiplier applied to offsets and root translations.
    /// Defaults to `100.0` (metres to centimetres, matching standard BVH files).
    pub unit_scale: f32,
    /// Temporally unwrap Euler channels across frames to prevent `±180°` jumps
    /// (default: `true`).
    pub unwrap_euler: bool,
}

impl Default for BvhConfig {
    fn default() -> Self {
        Self {
            handedness: Handedness::RightHanded,
            unit_scale: 100.0,
            unwrap_euler: true,
        }
    }
}

/// Errors returned by [`export_bvh`] on invalid input data.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BvhExportError {
    /// The input frame slice is empty.
    EmptyFrames,
    /// `fps` is non-finite or not strictly positive.
    InvalidFps(f32),
    /// `config.unit_scale` is non-finite or not strictly positive.
    InvalidScale(f32),
    /// A rest-pose bone offset contains `NaN` or `±inf`.
    NonFiniteOffset { joint: JointId },
    /// A frame's root translation contains `NaN` or `±inf`.
    NonFiniteRootPos { frame: usize },
    /// A frame's joint quaternion is non-finite or has near-zero norm.
    InvalidRotation { frame: usize, joint: JointId },
}

impl fmt::Display for BvhExportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::EmptyFrames => write!(f, "cannot export BVH with zero frames"),
            Self::InvalidFps(fps) => write!(f, "invalid BVH fps {fps}: must be finite and > 0"),
            Self::InvalidScale(scale) => {
                write!(f, "invalid BVH unit_scale {scale}: must be finite and > 0")
            }
            Self::NonFiniteOffset { joint } => {
                write!(f, "non-finite offset for joint {}", joint.name())
            }
            Self::NonFiniteRootPos { frame } => {
                write!(f, "non-finite root_pos at frame {frame}")
            }
            Self::InvalidRotation { frame, joint } => {
                write!(
                    f,
                    "invalid (non-finite or zero-length) rotation at frame {frame} for joint {}",
                    joint.name()
                )
            }
        }
    }
}

impl Error for BvhExportError {}

/// Canonical depth-first BVH hierarchy traversal order starting at [`JointId::Hips`].
pub const BVH_JOINT_ORDER: [JointId; JointId::COUNT] = [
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

/// Returns the deterministic depth-first joint order used in the BVH `HIERARCHY`
/// and `MOTION` columns.
#[inline]
pub const fn bvh_joint_order() -> [JointId; JointId::COUNT] {
    BVH_JOINT_ORDER
}

/// Converts a 3D position or offset vector from Ajian left-handed space into the
/// requested [`Handedness`].
#[inline]
pub fn convert_vec3(v: Vec3, handedness: Handedness) -> Vec3 {
    match handedness {
        Handedness::RightHanded => Vec3::new(-v.x, v.y, v.z),
        Handedness::LeftHanded => v,
    }
}

/// Converts a local joint rotation quaternion from Ajian left-handed space into
/// the requested [`Handedness`].
///
/// Under X-axis reflection `S = diag(-1, 1, 1)`, a rotation matrix transforms as
/// `R' = S R S`, which maps unit quaternion `(qx, qy, qz, qw)` to
/// `(qx, -qy, -qz, qw)`.
#[inline]
pub fn convert_quat(q: Quat, handedness: Handedness) -> Quat {
    let q = q.normalize();
    match handedness {
        Handedness::RightHanded => Quat::from_xyzw(q.x, -q.y, -q.z, q.w),
        Handedness::LeftHanded => q,
    }
}

/// Decomposes a unit quaternion into intrinsic `ZXY` Euler angles in degrees
/// `[z_deg, x_deg, y_deg]` matching BVH `Zrotation Xrotation Yrotation`.
#[inline]
pub fn quat_to_zxy_deg(q: Quat) -> [f32; 3] {
    let (z, x, y) = q.normalize().to_euler(EulerRot::ZXY);
    [z.to_degrees(), x.to_degrees(), y.to_degrees()]
}

/// Reconstructs a unit quaternion from intrinsic `ZXY` Euler angles in degrees
/// `(z_deg, x_deg, y_deg)` matching BVH `Zrotation Xrotation Yrotation`.
#[inline]
pub fn zxy_deg_to_quat(z_deg: f32, x_deg: f32, y_deg: f32) -> Quat {
    Quat::from_euler(
        EulerRot::ZXY,
        z_deg.to_radians(),
        x_deg.to_radians(),
        y_deg.to_radians(),
    )
    .normalize()
}

/// Normalizes tiny negative values to `+0.0` so deterministic formatting never
/// emits `-0.000000`.
#[inline]
fn clean_zero(v: f32) -> f32 {
    if v.abs() < 5e-7 { 0.0 } else { v }
}

/// Normalizes tiny negative `f64` values to `+0.0` for 6-decimal formatting.
#[inline]
fn clean_zero_f64(v: f64) -> f64 {
    if v.abs() < 5e-7 { 0.0 } else { v }
}

/// Temporally unwraps `current_deg` relative to `prev_deg` so consecutive frames
/// differ by at most `180°`.
#[inline]
fn unwrap_deg(prev_deg: f64, current_deg: f64) -> f64 {
    let mut delta = (current_deg - prev_deg) % 360.0;
    if delta > 180.0 {
        delta -= 360.0;
    } else if delta < -180.0 {
        delta += 360.0;
    }
    prev_deg + delta
}

/// Returns the direct children of `parent` in deterministic BVH order.
fn children_of(parent: JointId) -> &'static [JointId] {
    match parent {
        JointId::Hips => &[
            JointId::Spine,
            JointId::LeftUpperLeg,
            JointId::RightUpperLeg,
        ],
        JointId::Spine => &[JointId::Chest],
        JointId::Chest => &[JointId::UpperChest],
        JointId::UpperChest => &[JointId::Neck, JointId::LeftShoulder, JointId::RightShoulder],
        JointId::Neck => &[JointId::Head],
        JointId::Head => &[],
        JointId::LeftShoulder => &[JointId::LeftUpperArm],
        JointId::LeftUpperArm => &[JointId::LeftLowerArm],
        JointId::LeftLowerArm => &[JointId::LeftHand],
        JointId::LeftHand => &[],
        JointId::RightShoulder => &[JointId::RightUpperArm],
        JointId::RightUpperArm => &[JointId::RightLowerArm],
        JointId::RightLowerArm => &[JointId::RightHand],
        JointId::RightHand => &[],
        JointId::LeftUpperLeg => &[JointId::LeftLowerLeg],
        JointId::LeftLowerLeg => &[JointId::LeftFoot],
        JointId::LeftFoot => &[JointId::LeftToe],
        JointId::LeftToe => &[],
        JointId::RightUpperLeg => &[JointId::RightLowerLeg],
        JointId::RightLowerLeg => &[JointId::RightFoot],
        JointId::RightFoot => &[JointId::RightToe],
        JointId::RightToe => &[],
    }
}

/// Computes the canonical Ajian-space End Site tip offset (in metres) for a leaf joint.
fn end_site_offset_metres(joint: JointId, offsets: &[Vec3; JointId::COUNT]) -> Vec3 {
    match joint {
        JointId::Head => Vec3::new(0.0, 0.14, 0.0),
        JointId::LeftToe | JointId::RightToe => Vec3::new(0.0, 0.0, 0.06),
        JointId::LeftHand => {
            let v = offsets[joint as usize];
            if v.length_squared() > 1e-10 {
                v.normalize() * 0.08
            } else {
                Vec3::new(-0.08, 0.0, 0.0)
            }
        }
        JointId::RightHand => {
            let v = offsets[joint as usize];
            if v.length_squared() > 1e-10 {
                v.normalize() * 0.08
            } else {
                Vec3::new(0.08, 0.0, 0.0)
            }
        }
        _ => {
            let v = offsets[joint as usize];
            if v.length_squared() > 1e-10 {
                v.normalize() * 0.05
            } else {
                Vec3::new(0.0, 0.05, 0.0)
            }
        }
    }
}

fn write_hierarchy_joint(
    out: &mut String,
    joint: JointId,
    level: usize,
    offsets: &[Vec3; JointId::COUNT],
    config: BvhConfig,
) {
    let indent = "  ".repeat(level);
    let kind = if level == 0 { "ROOT" } else { "JOINT" };
    let _ = writeln!(out, "{indent}{kind} {}", joint.name());
    let _ = writeln!(out, "{indent}{{");

    // Root uses a zero OFFSET so Xposition/Yposition/Zposition channels are not double-counted.
    let offset = if level == 0 {
        Vec3::ZERO
    } else {
        convert_vec3(offsets[joint as usize], config.handedness) * config.unit_scale
    };
    let _ = writeln!(
        out,
        "{indent}  OFFSET {:.6} {:.6} {:.6}",
        clean_zero(offset.x),
        clean_zero(offset.y),
        clean_zero(offset.z),
    );

    if level == 0 {
        let _ = writeln!(
            out,
            "{indent}  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation"
        );
    } else {
        let _ = writeln!(out, "{indent}  CHANNELS 3 Zrotation Xrotation Yrotation");
    }

    let kids = children_of(joint);
    if kids.is_empty() {
        let tip = convert_vec3(end_site_offset_metres(joint, offsets), config.handedness)
            * config.unit_scale;
        let _ = writeln!(out, "{indent}  End Site");
        let _ = writeln!(out, "{indent}  {{");
        let _ = writeln!(
            out,
            "{indent}    OFFSET {:.6} {:.6} {:.6}",
            clean_zero(tip.x),
            clean_zero(tip.y),
            clean_zero(tip.z),
        );
        let _ = writeln!(out, "{indent}  }}");
    } else {
        for &child in kids {
            write_hierarchy_joint(out, child, level + 1, offsets, config);
        }
    }

    let _ = writeln!(out, "{indent}}}");
}

/// Exports a sequence of Ajian Motion [`Pose`] frames to a deterministic ASCII BVH string.
///
/// # Arguments
/// * `offsets` - Rest-pose parent-to-child bone offset vectors in Ajian coordinates (metres),
///   indexed by `JointId as usize`. The root (`Hips`) `OFFSET` in the BVH hierarchy is written
///   as `0 0 0` because world root translation is carried by the 6 root channels.
/// * `frames` - Non-empty sequence of [`Pose`] frames sampled at `fps`.
/// * `fps` - Positive finite sampling rate in frames per second.
/// * `config` - Handedness, unit scale, and Euler unwrapping configuration.
///
/// # Errors
/// Returns [`BvhExportError`] without panicking if `frames` is empty, `fps` or `unit_scale`
/// is non-finite or `<= 0`, or any offset, root translation, or joint rotation is non-finite
/// or zero-length.
pub fn export_bvh(
    offsets: &[Vec3; JointId::COUNT],
    frames: &[Pose],
    fps: f32,
    config: BvhConfig,
) -> Result<String, BvhExportError> {
    if frames.is_empty() {
        return Err(BvhExportError::EmptyFrames);
    }
    if !fps.is_finite() || fps <= 0.0 {
        return Err(BvhExportError::InvalidFps(fps));
    }
    if !config.unit_scale.is_finite() || config.unit_scale <= 0.0 {
        return Err(BvhExportError::InvalidScale(config.unit_scale));
    }

    for joint in JointId::ALL {
        if !offsets[joint as usize].is_finite() {
            return Err(BvhExportError::NonFiniteOffset { joint });
        }
    }

    for (frame_idx, pose) in frames.iter().enumerate() {
        if !pose.root_pos.is_finite() {
            return Err(BvhExportError::NonFiniteRootPos { frame: frame_idx });
        }
        for joint in BVH_JOINT_ORDER {
            let q = pose.rotations[joint as usize];
            if !q.is_finite() || q.length_squared() <= 1e-12 {
                return Err(BvhExportError::InvalidRotation {
                    frame: frame_idx,
                    joint,
                });
            }
        }
    }

    // Pre-size output buffer: ~2.5 KiB hierarchy + ~760 bytes per frame.
    let mut out = String::with_capacity(2560 + frames.len() * 768);
    out.push_str("HIERARCHY\n");
    write_hierarchy_joint(&mut out, JointId::Hips, 0, offsets, config);

    let frame_time = 1.0_f64 / f64::from(fps);
    let _ = writeln!(out, "MOTION");
    let _ = writeln!(out, "Frames: {}", frames.len());
    let _ = writeln!(out, "Frame Time: {frame_time:.10}");

    let mut prev_angles_deg: [[f64; 3]; JointId::COUNT] = [[0.0; 3]; JointId::COUNT];

    for (frame_idx, pose) in frames.iter().enumerate() {
        let root = convert_vec3(pose.root_pos, config.handedness) * config.unit_scale;
        let _ = write!(
            out,
            "{:.6} {:.6} {:.6}",
            clean_zero(root.x),
            clean_zero(root.y),
            clean_zero(root.z),
        );

        for (col_idx, &joint) in BVH_JOINT_ORDER.iter().enumerate() {
            let q = convert_quat(pose.rotations[joint as usize], config.handedness);
            let raw = quat_to_zxy_deg(q);
            let angles = if config.unwrap_euler && frame_idx > 0 {
                let prev = prev_angles_deg[col_idx];
                [
                    unwrap_deg(prev[0], f64::from(raw[0])),
                    unwrap_deg(prev[1], f64::from(raw[1])),
                    unwrap_deg(prev[2], f64::from(raw[2])),
                ]
            } else {
                [f64::from(raw[0]), f64::from(raw[1]), f64::from(raw[2])]
            };
            prev_angles_deg[col_idx] = angles;

            let _ = write!(
                out,
                " {:.6} {:.6} {:.6}",
                clean_zero_f64(angles[0]),
                clean_zero_f64(angles[1]),
                clean_zero_f64(angles[2]),
            );
        }
        out.push('\n');
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// Canonical Ajian left-handed T-pose bone offsets (`+X` right, `+Y` up, `+Z` forward).
    fn sample_t_pose_offsets() -> [Vec3; JointId::COUNT] {
        let mut o = [Vec3::ZERO; JointId::COUNT];
        o[JointId::Hips as usize] = Vec3::new(0.0, 0.95, 0.0);
        o[JointId::Spine as usize] = Vec3::new(0.0, 0.12, 0.0);
        o[JointId::Chest as usize] = Vec3::new(0.0, 0.13, 0.0);
        o[JointId::UpperChest as usize] = Vec3::new(0.0, 0.12, 0.0);
        o[JointId::Neck as usize] = Vec3::new(0.0, 0.10, 0.0);
        o[JointId::Head as usize] = Vec3::new(0.0, 0.11, 0.0);

        // Left arm extends along -X (actor's left in Ajian space).
        o[JointId::LeftShoulder as usize] = Vec3::new(-0.06, 0.06, 0.0);
        o[JointId::LeftUpperArm as usize] = Vec3::new(-0.11, 0.0, 0.0);
        o[JointId::LeftLowerArm as usize] = Vec3::new(-0.26, 0.0, 0.0);
        o[JointId::LeftHand as usize] = Vec3::new(-0.24, 0.0, 0.0);

        // Right arm extends along +X (actor's right in Ajian space).
        o[JointId::RightShoulder as usize] = Vec3::new(0.06, 0.06, 0.0);
        o[JointId::RightUpperArm as usize] = Vec3::new(0.11, 0.0, 0.0);
        o[JointId::RightLowerArm as usize] = Vec3::new(0.26, 0.0, 0.0);
        o[JointId::RightHand as usize] = Vec3::new(0.24, 0.0, 0.0);

        // Legs extend along -Y, toes along +Z.
        o[JointId::LeftUpperLeg as usize] = Vec3::new(-0.09, -0.04, 0.0);
        o[JointId::LeftLowerLeg as usize] = Vec3::new(0.0, -0.42, 0.0);
        o[JointId::LeftFoot as usize] = Vec3::new(0.0, -0.41, 0.0);
        o[JointId::LeftToe as usize] = Vec3::new(0.0, -0.06, 0.12);

        o[JointId::RightUpperLeg as usize] = Vec3::new(0.09, -0.04, 0.0);
        o[JointId::RightLowerLeg as usize] = Vec3::new(0.0, -0.42, 0.0);
        o[JointId::RightFoot as usize] = Vec3::new(0.0, -0.41, 0.0);
        o[JointId::RightToe as usize] = Vec3::new(0.0, -0.06, 0.12);
        o
    }

    /// Computes Ajian-space forward kinematics for all joints in a single Pose.
    fn fk_ajian(offsets: &[Vec3; JointId::COUNT], pose: &Pose) -> [Vec3; JointId::COUNT] {
        let mut world_pos = [Vec3::ZERO; JointId::COUNT];
        let mut world_rot = [Quat::IDENTITY; JointId::COUNT];
        for joint in BVH_JOINT_ORDER {
            let idx = joint as usize;
            let local_r = pose.rotations[idx].normalize();
            if let Some(parent) = joint.parent() {
                let p = parent as usize;
                world_pos[idx] = world_pos[p] + world_rot[p] * offsets[idx];
                world_rot[idx] = (world_rot[p] * local_r).normalize();
            } else {
                world_pos[idx] = pose.root_pos;
                world_rot[idx] = local_r;
            }
        }
        world_pos
    }

    /// Minimal strict BVH parser + standard right-handed FK evaluator for round-trip tests.
    struct ParsedBvh {
        joints: Vec<(String, Option<usize>, Vec3)>,
        frame_count: usize,
        frame_time: f64,
        frames: Vec<Vec<f32>>,
    }

    fn parse_bvh(text: &str) -> ParsedBvh {
        let mut joints: Vec<(String, Option<usize>, Vec3)> = Vec::new();
        let mut stack: Vec<Option<usize>> = Vec::new();
        let mut in_end_site = false;
        let mut in_motion = false;
        let mut frame_count = 0usize;
        let mut frame_time = 0.0f64;
        let mut frames = Vec::new();

        for raw_line in text.lines() {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            if !in_motion {
                if line == "MOTION" {
                    in_motion = true;
                    continue;
                }
                if let Some(name) = line.strip_prefix("ROOT ") {
                    let parent = stack.last().copied().flatten();
                    joints.push((name.to_string(), parent, Vec3::ZERO));
                    stack.push(Some(joints.len() - 1));
                } else if let Some(name) = line.strip_prefix("JOINT ") {
                    let parent = stack.last().copied().flatten();
                    joints.push((name.to_string(), parent, Vec3::ZERO));
                    stack.push(Some(joints.len() - 1));
                } else if line == "End Site" {
                    in_end_site = true;
                    stack.push(None);
                } else if let Some(rest) = line.strip_prefix("OFFSET ") {
                    if !in_end_site {
                        let vals: Vec<f32> = rest
                            .split_whitespace()
                            .map(|s| s.parse::<f32>().expect("float offset"))
                            .collect();
                        assert_eq!(vals.len(), 3);
                        let cur = stack.last().copied().flatten().expect("active joint");
                        joints[cur].2 = Vec3::new(vals[0], vals[1], vals[2]);
                    }
                } else if line == "}" {
                    let popped = stack.pop();
                    if popped == Some(None) {
                        in_end_site = false;
                    }
                }
            } else if let Some(rest) = line.strip_prefix("Frames:") {
                frame_count = rest.trim().parse().expect("frame count");
            } else if let Some(rest) = line.strip_prefix("Frame Time:") {
                frame_time = rest.trim().parse().expect("frame time");
            } else {
                let vals: Vec<f32> = line
                    .split_whitespace()
                    .map(|s| s.parse::<f32>().expect("motion float"))
                    .collect();
                frames.push(vals);
            }
        }

        ParsedBvh {
            joints,
            frame_count,
            frame_time,
            frames,
        }
    }

    fn fk_parsed_bvh(parsed: &ParsedBvh, frame_idx: usize) -> HashMap<String, Vec3> {
        let row = &parsed.frames[frame_idx];
        assert_eq!(row.len(), 3 + parsed.joints.len() * 3);
        let root_pos = Vec3::new(row[0], row[1], row[2]);

        let mut world_pos = vec![Vec3::ZERO; parsed.joints.len()];
        let mut world_rot = vec![Quat::IDENTITY; parsed.joints.len()];

        for (i, (_name, parent, offset)) in parsed.joints.iter().enumerate() {
            let base = 3 + i * 3;
            let rz = row[base].to_radians();
            let rx = row[base + 1].to_radians();
            let ry = row[base + 2].to_radians();
            // Standard BVH intrinsic Zrotation Xrotation Yrotation: R = Rz * Rx * Ry.
            let local_r =
                (Quat::from_rotation_z(rz) * Quat::from_rotation_x(rx) * Quat::from_rotation_y(ry))
                    .normalize();
            if let Some(p) = *parent {
                world_pos[i] = world_pos[p] + world_rot[p] * *offset;
                world_rot[i] = (world_rot[p] * local_r).normalize();
            } else {
                world_pos[i] = root_pos + *offset;
                world_rot[i] = local_r;
            }
        }

        parsed
            .joints
            .iter()
            .enumerate()
            .map(|(i, (name, _, _))| (name.clone(), world_pos[i]))
            .collect()
    }

    #[test]
    fn bvh_joint_order_covers_all_joints_parent_before_child() {
        let mut seen = [false; JointId::COUNT];
        for joint in BVH_JOINT_ORDER {
            if let Some(parent) = joint.parent() {
                assert!(
                    seen[parent as usize],
                    "parent {} must precede child {}",
                    parent.name(),
                    joint.name()
                );
            }
            assert!(!seen[joint as usize], "duplicate joint {}", joint.name());
            seen[joint as usize] = true;
        }
        assert!(seen.iter().all(|&s| s));
    }

    #[test]
    fn zxy_euler_round_trip_matches_intrinsic_rz_rx_ry() {
        let samples_deg: &[(f32, f32, f32)] = &[
            (0.0, 0.0, 0.0),
            (35.0, -22.5, 48.0),
            (-140.0, 65.0, -110.0),
            (179.0, -85.0, 170.0),
            (15.0, 89.9, -40.0),  // near +90 deg gimbal lock
            (-75.0, -89.9, 25.0), // near -90 deg gimbal lock
            (90.0, 90.0, 0.0),    // exact +90 deg gimbal lock
            (-90.0, -90.0, 45.0), // exact -90 deg gimbal lock
            (180.0, 0.0, 0.0),
            (0.0, 0.0, -180.0),
        ];

        for &(z_deg, x_deg, y_deg) in samples_deg {
            let expected = (Quat::from_rotation_z(z_deg.to_radians())
                * Quat::from_rotation_x(x_deg.to_radians())
                * Quat::from_rotation_y(y_deg.to_radians()))
            .normalize();
            let [ez, ex, ey] = quat_to_zxy_deg(expected);
            assert!(ez.is_finite() && ex.is_finite() && ey.is_finite());

            let reconstructed = zxy_deg_to_quat(ez, ex, ey);
            let dot = expected.dot(reconstructed).abs();
            assert!(
                dot > 1.0 - 1e-5,
                "ZXY round-trip failed for ({z_deg}, {x_deg}, {y_deg}): dot={dot}"
            );
        }
    }

    #[test]
    fn right_handed_bvh_preserves_right_hand_wave_chirality() {
        let offsets = sample_t_pose_offsets();

        // Build a 5-frame right-hand wave animation in Ajian left-handed space (+X right, +Y up, +Z forward).
        // Left arm relaxes downward at the actor's left (-X); right arm lifts up and forward (+X, +Y, +Z) and waves.
        let mut frames = Vec::new();
        for i in 0..5 {
            let wave_phase = (i as f32 - 2.0) * 5.0_f32.to_radians();
            let mut pose = Pose {
                root_pos: Vec3::new(0.05 * i as f32, 0.95, 0.10),
                ..Pose::default()
            };
            // Relax left arm downward: rotate -X vector toward -Y by +70 deg around Z.
            pose.set_rot(
                JointId::LeftUpperArm,
                Quat::from_rotation_z(70.0_f32.to_radians()),
            );
            // Lift right upper arm upward (+55 deg around Z) and forward (-30 deg around Y).
            pose.set_rot(
                JointId::RightUpperArm,
                Quat::from_rotation_y(-30.0_f32.to_radians())
                    * Quat::from_rotation_z(55.0_f32.to_radians()),
            );
            // Bend right forearm upward and oscillate side-to-side to wave while staying on actor's right.
            pose.set_rot(
                JointId::RightLowerArm,
                Quat::from_rotation_z(25.0_f32.to_radians() + wave_phase),
            );
            pose.set_rot(
                JointId::RightHand,
                Quat::from_rotation_x(10.0_f32.to_radians()),
            );
            frames.push(pose);
        }

        let bvh = export_bvh(&offsets, &frames, 30.0, BvhConfig::default())
            .expect("valid right-handed BVH export");
        let parsed = parse_bvh(&bvh);

        assert_eq!(parsed.joints.len(), JointId::COUNT);
        assert_eq!(parsed.frame_count, frames.len());
        assert!((parsed.frame_time - 1.0 / 30.0).abs() < 1e-9);
        assert_eq!(parsed.frames.len(), frames.len());

        for (frame_idx, pose) in frames.iter().enumerate() {
            let ajian_fk = fk_ajian(&offsets, pose);
            let bvh_fk = fk_parsed_bvh(&parsed, frame_idx);

            // Every joint's right-handed BVH world position must match exact X-reflection * 100 cm.
            for joint in BVH_JOINT_ORDER {
                let p_ajian = ajian_fk[joint as usize];
                let expected_bvh = Vec3::new(-p_ajian.x, p_ajian.y, p_ajian.z) * 100.0;
                let actual_bvh = bvh_fk[joint.name()];
                assert!(
                    (actual_bvh - expected_bvh).length() < 1e-2,
                    "frame {frame_idx} joint {} mismatch: got {actual_bvh}, expected {expected_bvh}",
                    joint.name()
                );
            }

            // Explicit chirality check in standard right-handed BVH space (+Y up, +Z forward => actor's right is -X):
            let rh_bvh = bvh_fk["right_hand"];
            let rs_bvh = bvh_fk["right_shoulder"];
            let lh_bvh = bvh_fk["left_hand"];
            let ls_bvh = bvh_fk["left_shoulder"];
            let hips_bvh = bvh_fk["hips"];

            // Right hand stays on actor's right (-X relative to hips), raised above shoulder (+Y), forward (+Z).
            assert!(
                rh_bvh.x < hips_bvh.x,
                "right hand must stay on actor's right (-X) in right-handed BVH: rh={rh_bvh}, hips={hips_bvh}"
            );
            assert!(
                rh_bvh.y > rs_bvh.y,
                "waving right hand must be above right shoulder: rh={rh_bvh}, rs={rs_bvh}"
            );
            assert!(
                rh_bvh.z > hips_bvh.z,
                "right hand waving forward must have +Z relative to hips: rh={rh_bvh}, hips={hips_bvh}"
            );

            // Left hand stays on actor's left (+X relative to hips) and lowered below shoulder.
            assert!(
                lh_bvh.x > hips_bvh.x,
                "left hand must stay on actor's left (+X) in right-handed BVH: lh={lh_bvh}, hips={hips_bvh}"
            );
            assert!(
                lh_bvh.y < ls_bvh.y,
                "relaxed left hand must stay below left shoulder: lh={lh_bvh}, ls={ls_bvh}"
            );
        }
    }

    #[test]
    fn left_handed_config_preserves_raw_ajian_coordinates() {
        let offsets = sample_t_pose_offsets();
        let mut pose = Pose {
            root_pos: Vec3::new(0.2, 0.95, -0.3),
            ..Pose::default()
        };
        pose.set_rot(
            JointId::RightUpperArm,
            Quat::from_rotation_z(45.0_f32.to_radians()),
        );

        let cfg = BvhConfig {
            handedness: Handedness::LeftHanded,
            unit_scale: 1.0,
            unwrap_euler: false,
        };
        let bvh = export_bvh(&offsets, &[pose], 60.0, cfg).expect("left-handed export");
        let parsed = parse_bvh(&bvh);
        let ajian_fk = fk_ajian(&offsets, &pose);
        let bvh_fk = fk_parsed_bvh(&parsed, 0);

        for joint in BVH_JOINT_ORDER {
            let expected = ajian_fk[joint as usize];
            let actual = bvh_fk[joint.name()];
            assert!(
                (actual - expected).length() < 1e-4,
                "left-handed mismatch at {}: got {actual}, expected {expected}",
                joint.name()
            );
        }
    }

    #[test]
    fn euler_unwrapping_removes_180_degree_wrap_discontinuities() {
        let offsets = sample_t_pose_offsets();
        // Continuous yaw rotation across the +-180 deg branch cut.
        let angles_deg = [160.0_f32, 175.0, -170.0, -155.0];
        let frames: Vec<Pose> = angles_deg
            .iter()
            .map(|&deg| {
                let mut p = Pose::default();
                p.set_rot(JointId::Hips, Quat::from_rotation_y(deg.to_radians()));
                p
            })
            .collect();

        let bvh = export_bvh(
            &offsets,
            &frames,
            30.0,
            BvhConfig {
                handedness: Handedness::LeftHanded,
                unit_scale: 100.0,
                unwrap_euler: true,
            },
        )
        .expect("unwrapped export");
        let parsed = parse_bvh(&bvh);

        // Hips Yrotation is channel index 5 (tx, ty, tz, rz, rx, ry).
        let y_series: Vec<f32> = parsed.frames.iter().map(|row| row[5]).collect();
        for pair in y_series.windows(2) {
            let step = (pair[1] - pair[0]).abs();
            assert!(
                step < 20.0,
                "expected smooth unwrapped step (~15 deg), got step={step} in {y_series:?}"
            );
        }
    }

    #[test]
    fn rejects_invalid_fps_empty_frames_and_non_finite_values_without_panic() {
        let offsets = sample_t_pose_offsets();
        let valid_frame = Pose::default();

        // Empty frames
        assert_eq!(
            export_bvh(&offsets, &[], 30.0, BvhConfig::default()),
            Err(BvhExportError::EmptyFrames)
        );

        // Invalid fps: zero, negative, NaN, infinity
        for bad_fps in [0.0, -30.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(
                matches!(
                    export_bvh(&offsets, &[valid_frame], bad_fps, BvhConfig::default()),
                    Err(BvhExportError::InvalidFps(_))
                ),
                "expected InvalidFps for {bad_fps}"
            );
        }

        // Invalid scale
        for bad_scale in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            let cfg = BvhConfig {
                unit_scale: bad_scale,
                ..BvhConfig::default()
            };
            assert!(matches!(
                export_bvh(&offsets, &[valid_frame], 30.0, cfg),
                Err(BvhExportError::InvalidScale(_))
            ));
        }

        // Non-finite offset
        let mut bad_offsets = offsets;
        bad_offsets[JointId::LeftHand as usize].y = f32::NAN;
        assert_eq!(
            export_bvh(&bad_offsets, &[valid_frame], 30.0, BvhConfig::default()),
            Err(BvhExportError::NonFiniteOffset {
                joint: JointId::LeftHand
            })
        );

        // Non-finite root_pos
        let bad_root_frame = Pose {
            root_pos: Vec3::new(0.0, f32::INFINITY, 0.0),
            ..Pose::default()
        };
        assert_eq!(
            export_bvh(
                &offsets,
                &[valid_frame, bad_root_frame],
                30.0,
                BvhConfig::default()
            ),
            Err(BvhExportError::NonFiniteRootPos { frame: 1 })
        );

        // NaN quaternion
        let mut bad_rot_frame = Pose::default();
        bad_rot_frame.rotations[JointId::Head as usize] = Quat::from_xyzw(f32::NAN, 0.0, 0.0, 1.0);
        assert_eq!(
            export_bvh(&offsets, &[bad_rot_frame], 30.0, BvhConfig::default()),
            Err(BvhExportError::InvalidRotation {
                frame: 0,
                joint: JointId::Head
            })
        );

        // Zero-length quaternion
        let mut zero_rot_frame = Pose::default();
        zero_rot_frame.rotations[JointId::Neck as usize] = Quat::from_xyzw(0.0, 0.0, 0.0, 0.0);
        assert_eq!(
            export_bvh(&offsets, &[zero_rot_frame], 30.0, BvhConfig::default()),
            Err(BvhExportError::InvalidRotation {
                frame: 0,
                joint: JointId::Neck
            })
        );
    }

    #[test]
    fn export_is_byte_deterministic_and_avoids_negative_zero() {
        let offsets = sample_t_pose_offsets();
        let pose = Pose {
            root_pos: Vec3::new(-0.0, 0.95, -0.0),
            ..Pose::default()
        };
        let a = export_bvh(&offsets, &[pose], 60.0, BvhConfig::default()).unwrap();
        let b = export_bvh(&offsets, &[pose], 60.0, BvhConfig::default()).unwrap();
        assert_eq!(a, b);
        assert!(
            !a.contains("-0.000000"),
            "BVH output must not contain -0.000000"
        );
    }
}
