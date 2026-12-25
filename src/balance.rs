//! Zero-allocation humanoid center-of-mass (CoM), bipedal support-polygon margin,
//! and pelvis grounding/balance offset helpers ported from Ajian Motion's MIT
//! `movement/support.py` and `movement/motor.py`.
//!
//! Coordinate frame: metres, `+Y` up, `+Z` forward, `+X` actor right.

use glam::{Vec2, Vec3};
use serde::{Deserialize, Serialize};

use crate::rig::RestRig;
use crate::types::JointId;

/// Default horizontal foot sole support radius (metres) around each ankle center
/// when constructing the 2D `XZ` bipedal support stadium.
pub const DEFAULT_FOOT_SUPPORT_RADIUS_M: f32 = 0.085;

/// Tuning parameters for [`pelvis_balance_offset_with_params`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BalanceParams {
    /// Horizontal support radius around each foot ankle center in metres (default: `0.085`).
    pub foot_support_radius_m: f32,
    /// Inner comfort margin inside the support polygon before horizontal recovery engages (default: `0.035`).
    pub safe_margin_m: f32,
    /// Horizontal recovery gain applied to CoM overhang beyond `safe_margin_m` (default: `0.85`).
    pub horizontal_gain: f32,
    /// Maximum horizontal pelvis shift magnitude in metres (default: `0.18`).
    pub max_horizontal_shift_m: f32,
    /// Slope uphill CoM counter-lean offset per unit horizontal ground normal component (default: `0.045`).
    pub slope_uphill_shift_m: f32,
    /// Safety margin subtracted from maximum straight-leg reach to prevent knee lock/pop (default: `0.0011`).
    pub leg_reach_margin_m: f32,
    /// Soft-minimum smoothing radius (metres) for pelvis height ceiling clamping (default: `0.0047`).
    pub height_softmin_radius_m: f32,
}

impl Default for BalanceParams {
    fn default() -> Self {
        Self {
            foot_support_radius_m: DEFAULT_FOOT_SUPPORT_RADIUS_M,
            safe_margin_m: 0.035,
            horizontal_gain: 0.85,
            max_horizontal_shift_m: 0.18,
            slope_uphill_shift_m: 0.045,
            leg_reach_margin_m: 0.0011,
            height_softmin_radius_m: 0.0047,
        }
    }
}

/// Computes the segment-weighted whole-body center of mass (CoM) in world space (metres).
///
/// Uses the exact segment mass fractions from Ajian Motion's MIT `movement/support.py::mass_estimate`:
/// - Trunk (55% pelvis, 45% mid-shoulder): `0.470`
/// - Head (crown-biased above head joint): `0.075`
/// - Each arm (`0.048` × 2 = `0.096`): upper arm `0.026`, forearm `0.016`, hand `0.006`
/// - Each leg (`0.1795` × 2 = `0.359`): thigh `66%`, shank `27%`, foot `7%`
///
/// Total mass weight sums to `1.000`.
pub fn compute_com(rig: &RestRig, world_pos: &[Vec3; JointId::COUNT]) -> Vec3 {
    let p = |j: JointId| world_pos[j as usize];

    let pelvis = p(JointId::Hips);
    let shoulder_mid = 0.5 * (p(JointId::LeftShoulder) + p(JointId::RightShoulder));

    // Scale head/hand proximal-to-CoM offsets proportionally with `rig`.
    let head_len = rig.bone_length(JointId::Head);
    let head_scale = if head_len > 1e-4 {
        head_len / 0.105
    } else {
        1.0
    };
    let head_up = (p(JointId::Head) - p(JointId::Neck)).normalize_or(Vec3::Y);
    let head_com = p(JointId::Head) + head_up * (0.055 * head_scale);

    let trunk_com = 0.55 * pelvis + 0.45 * shoulder_mid;
    let mut total = 0.470 * trunk_com + 0.075 * head_com;

    let arm_chains = [
        (
            JointId::LeftUpperArm,
            JointId::LeftLowerArm,
            JointId::LeftHand,
        ),
        (
            JointId::RightUpperArm,
            JointId::RightLowerArm,
            JointId::RightHand,
        ),
    ];
    for (upper, lower, hand) in arm_chains {
        let pu = p(upper);
        let pl = p(lower);
        let ph = p(hand);
        let forearm_len = rig.bone_length(hand);
        let hand_scale = if forearm_len > 1e-4 {
            forearm_len / 0.2023
        } else {
            1.0
        };
        let hand_dir = (ph - pl).normalize_or(Vec3::NEG_Y);
        let hand_com = ph + hand_dir * (0.042 * hand_scale);

        total +=
            0.026 * (0.57 * pu + 0.43 * pl) + 0.016 * (0.57 * pl + 0.43 * ph) + 0.006 * hand_com;
    }

    let leg_chains = [
        (
            JointId::LeftUpperLeg,
            JointId::LeftLowerLeg,
            JointId::LeftFoot,
            JointId::LeftToe,
        ),
        (
            JointId::RightUpperLeg,
            JointId::RightLowerLeg,
            JointId::RightFoot,
            JointId::RightToe,
        ),
    ];
    for (upper, lower, foot, toe) in leg_chains {
        let pu = p(upper);
        let pl = p(lower);
        let pf = p(foot);
        let pt = p(toe);

        let leg_com = 0.66 * (0.58 * pu + 0.42 * pl)
            + 0.27 * (0.57 * pl + 0.43 * pf)
            + 0.07 * (0.50 * (pf + pt));
        total += 0.1795 * leg_com;
    }

    if total.is_finite() { total } else { Vec3::ZERO }
}

/// Computes the signed horizontal (`XZ`) support-polygon margin in metres for `com`
/// relative to the bipedal support stadium spanning `left_foot` and `right_foot`.
///
/// - Positive (`> 0.0`): `com` projects strictly **inside** the support polygon (value equals
///   exact horizontal clearance to the nearest boundary in metres).
/// - Zero (`== 0.0`): `com` lies directly on the support boundary.
/// - Negative (`< 0.0`): `com` lies **outside** the support polygon (value equals negative
///   horizontal overhang distance in metres).
///
/// Rotation-invariant and degenerate-safe (handles coinciding feet or single-foot stance
/// without NaN).
#[inline]
pub fn support_polygon_margin(left_foot: Vec3, right_foot: Vec3, com: Vec3) -> f32 {
    support_polygon_margin_with_radius(left_foot, right_foot, com, DEFAULT_FOOT_SUPPORT_RADIUS_M)
}

/// Same as [`support_polygon_margin`] with an explicit foot sole radius in metres.
#[inline]
pub fn support_polygon_margin_with_radius(
    left_foot: Vec3,
    right_foot: Vec3,
    com: Vec3,
    foot_radius_m: f32,
) -> f32 {
    if !left_foot.is_finite() || !right_foot.is_finite() || !com.is_finite() {
        return 0.0;
    }
    let radius = if foot_radius_m.is_finite() && foot_radius_m > 0.0 {
        foot_radius_m
    } else {
        DEFAULT_FOOT_SUPPORT_RADIUS_M
    };
    let a = Vec2::new(left_foot.x, left_foot.z);
    let b = Vec2::new(right_foot.x, right_foot.z);
    let p = Vec2::new(com.x, com.z);
    let closest = closest_point_on_segment_2d(p, a, b);
    radius - (p - closest).length()
}

/// Computes a zero-allocation pelvis translation offset (`Vec3` delta in metres) that keeps
/// the character's CoM balanced over the support polygon and both legs within anatomical
/// reach on slopes, wide stances, and sudden stops.
///
/// # Coordinate Frame
/// `left_foot`, `right_foot`, and `com` must be supplied in **character-relative
/// coordinates** (metres, `+Y` up, `+Z` forward, `+X` actor right), centered horizontally
/// around the character's rest pelvis origin (`rig.offset(JointId::Hips)` in `XZ`) with
/// `Y` measured from the local ground plane.
///
/// Uses [`BalanceParams::default`]. See [`pelvis_balance_offset_with_params`] for custom tuning.
#[inline]
pub fn pelvis_balance_offset(
    rig: &RestRig,
    left_foot: Vec3,
    right_foot: Vec3,
    com: Vec3,
    ground_normal: Vec3,
) -> Vec3 {
    pelvis_balance_offset_with_params(
        rig,
        left_foot,
        right_foot,
        com,
        ground_normal,
        &BalanceParams::default(),
    )
}

/// Computes the pelvis balance and grounding offset using explicit [`BalanceParams`].
///
/// `left_foot`, `right_foot`, and `com` must be in **character-relative coordinates**
/// centered horizontally on `rig.offset(JointId::Hips)` in `XZ` (with `Y` above the local
/// ground plane). Returns a translation delta to add to the pelvis position.
pub fn pelvis_balance_offset_with_params(
    rig: &RestRig,
    left_foot: Vec3,
    right_foot: Vec3,
    com: Vec3,
    ground_normal: Vec3,
    params: &BalanceParams,
) -> Vec3 {
    if !left_foot.is_finite() || !right_foot.is_finite() || !com.is_finite() {
        return Vec3::ZERO;
    }

    // Sanitize ground normal (ensure upward-pointing unit vector).
    let mut normal = if ground_normal.is_finite() && ground_normal.length_squared() > 1e-8 {
        ground_normal.normalize()
    } else {
        Vec3::Y
    };
    if normal.y < 0.0 {
        normal = -normal;
    }

    let a = Vec2::new(left_foot.x, left_foot.z);
    let b = Vec2::new(right_foot.x, right_foot.z);
    let com_xz = Vec2::new(com.x, com.z);
    let closest_xz = closest_point_on_segment_2d(com_xz, a, b);
    let dist_xz = (com_xz - closest_xz).length();

    // 1. Horizontal CoM recovery when approaching or exceeding the support boundary.
    let margin = params.foot_support_radius_m - dist_xz;
    let mut shift_xz = Vec2::ZERO;
    if margin < params.safe_margin_m && dist_xz > 1e-6 {
        let deficit = params.safe_margin_m - margin;
        let dir_inward = (closest_xz - com_xz) / dist_xz;
        shift_xz += dir_inward * (deficit * params.horizontal_gain);
    }

    // 2. Slope uphill counter-shift: on a tilted surface, ground_normal's XZ points downhill,
    //    so shifting slightly opposite (-normal.xz) keeps CoM centered over the sloped support.
    let slope_xz = Vec2::new(normal.x, normal.z);
    if slope_xz.length_squared() > 1e-6 {
        shift_xz -= slope_xz * params.slope_uphill_shift_m;
    }

    // Clamp total horizontal shift smoothly.
    let max_h = params.max_horizontal_shift_m.max(0.0);
    let shift_len = shift_xz.length();
    if shift_len > max_h && shift_len > 1e-6 {
        shift_xz *= max_h / shift_len;
    }

    // 3. Vertical grounding cap: lower pelvis smoothly whenever either foot (e.g. downhill
    //    foot on a slope or wide stride) would exceed anatomical leg reach.
    let rest_hips = rig.offset(JointId::Hips);
    let l_max = (rig.leg_length() - params.leg_reach_margin_m.max(1e-4)).max(0.1);
    let soft_r = params.height_softmin_radius_m.max(1e-4);

    let mut target_hips_y = rest_hips.y;
    let left_hip_off = rig.offset(JointId::LeftUpperLeg);
    let right_hip_off = rig.offset(JointId::RightUpperLeg);

    for (foot, hip_off) in [(left_foot, left_hip_off), (right_foot, right_hip_off)] {
        let hip_xz = Vec2::new(
            rest_hips.x + shift_xz.x + hip_off.x,
            rest_hips.z + shift_xz.y + hip_off.z,
        );
        let foot_xz = Vec2::new(foot.x, foot.z);
        let horiz_sq = (hip_xz - foot_xz).length_squared();
        let max_vert = (l_max * l_max - horiz_sq).max(1e-4).sqrt();
        let ceil_y = foot.y - hip_off.y + max_vert;
        if ceil_y < target_hips_y {
            target_hips_y = softmin(target_hips_y, ceil_y, soft_r);
        }
    }

    // Also follow lowered average ground elevation smoothly on downhill steps/slopes.
    let rest_ankle_y = rest_hips.y
        + left_hip_off.y
        + rig.offset(JointId::LeftLowerLeg).y
        + rig.offset(JointId::LeftFoot).y;
    let min_foot_y = left_foot.y.min(right_foot.y);
    let max_foot_y = left_foot.y.max(right_foot.y);
    let height_diff = max_foot_y - min_foot_y;
    let slope_crouch = 0.20 * height_diff;
    let foot_ref_y = rest_hips.y + (min_foot_y - rest_ankle_y) + 0.35 * height_diff - slope_crouch;
    if foot_ref_y < target_hips_y {
        target_hips_y = softmin(target_hips_y, foot_ref_y, soft_r);
    }

    // Never allow pelvis drop to push below the higher foot's ankle plus minimal crouch clearance.
    let min_hips_y = max_foot_y + 0.25 * l_max;
    let final_hips_y = target_hips_y.max(min_hips_y).min(rest_hips.y);
    let dy = final_hips_y - rest_hips.y;

    Vec3::new(shift_xz.x, dy, shift_xz.y)
}

/// Closest point on 2D segment `[a, b]` to `p` (zero-alloc, degenerate-safe).
#[inline]
fn closest_point_on_segment_2d(p: Vec2, a: Vec2, b: Vec2) -> Vec2 {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq <= 1e-12 {
        return a;
    }
    let t = (p - a).dot(ab) / len_sq;
    a + ab * t.clamp(0.0, 1.0)
}

/// Smooth soft-minimum ported from Ajian `movement/motor.py::softmin`.
#[inline]
fn softmin(x: f32, y: f32, radius: f32) -> f32 {
    let d = x - y;
    let soften = 0.5 * (d + (d * d + radius * radius).sqrt());
    x - soften
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rig::forward_kinematics;
    use crate::types::Pose;

    #[test]
    fn rest_pose_com_is_symmetric_and_strictly_inside_support_polygon() {
        let rig = RestRig::default();
        let (world_pos, _) = forward_kinematics(&rig, &Pose::default());

        let com = compute_com(&rig, &world_pos);
        assert!(com.is_finite());
        // Exact bilateral symmetry at rest -> X == 0.
        assert!(com.x.abs() < 1e-5, "expected com.x == 0, got {}", com.x);
        // Realistic standing human CoM height (~0.85..1.05 m for 1.58 m rig).
        assert!(
            com.y > 0.80 && com.y < 1.05,
            "unexpected rest CoM height: {}",
            com.y
        );

        let left_foot = world_pos[JointId::LeftFoot as usize];
        let right_foot = world_pos[JointId::RightFoot as usize];
        let margin = support_polygon_margin(left_foot, right_foot, com);
        assert!(
            margin > 0.04,
            "rest pose CoM should be comfortably inside support polygon, margin = {}",
            margin
        );
    }

    #[test]
    fn support_polygon_margin_distinguishes_inside_boundary_outside_and_single_foot() {
        let lf = Vec3::new(-0.09, 0.075, 0.0);
        let rf = Vec3::new(0.09, 0.075, 0.0);

        // Center between feet: maximal positive margin == DEFAULT_FOOT_SUPPORT_RADIUS_M.
        let m_center = support_polygon_margin(lf, rf, Vec3::new(0.0, 0.9, 0.0));
        assert!((m_center - DEFAULT_FOOT_SUPPORT_RADIUS_M).abs() < 1e-6);

        // Directly on front boundary: margin == 0.
        let m_edge =
            support_polygon_margin(lf, rf, Vec3::new(0.0, 0.9, DEFAULT_FOOT_SUPPORT_RADIUS_M));
        assert!(m_edge.abs() < 1e-6);

        // Far outside front and lateral boundaries: strictly negative.
        let m_front = support_polygon_margin(lf, rf, Vec3::new(0.0, 0.9, 0.25));
        assert!(m_front < -0.15);

        let m_side = support_polygon_margin(lf, rf, Vec3::new(0.25, 0.9, 0.0));
        assert!(m_side < -0.05);

        // Degenerate coinciding feet (single-foot support): still finite and exact.
        let m_single = support_polygon_margin(lf, lf, Vec3::new(-0.09, 0.9, 0.0));
        assert!((m_single - DEFAULT_FOOT_SUPPORT_RADIUS_M).abs() < 1e-6);
    }

    #[test]
    fn pelvis_balance_offset_is_minimal_at_rest_and_recovers_overhang_on_stop() {
        let rig = RestRig::default();
        let (world_pos, _) = forward_kinematics(&rig, &Pose::default());
        let lf = world_pos[JointId::LeftFoot as usize];
        let rf = world_pos[JointId::RightFoot as usize];
        let com = compute_com(&rig, &world_pos);

        // Balanced flat rest stance needs essentially zero offset.
        let rest_off = pelvis_balance_offset(&rig, lf, rf, com, Vec3::Y);
        assert!(
            rest_off.length() < 0.005,
            "balanced rest pose should require minimal offset, got {:?}",
            rest_off
        );

        // Forward stop overhang: CoM pitches 0.18 m forward outside support polygon.
        let leaning_com = com + Vec3::new(0.0, 0.0, 0.18);
        assert!(support_polygon_margin(lf, rf, leaning_com) < 0.0);

        let recover = pelvis_balance_offset(&rig, lf, rf, leaning_com, Vec3::Y);
        assert!(
            recover.z < -0.05,
            "expected backward pelvis recovery on forward overhang, got {:?}",
            recover
        );

        // Applying the recovery moves the CoM back toward/inside the support polygon.
        let improved_margin = support_polygon_margin(lf, rf, leaning_com + recover);
        assert!(
            improved_margin > support_polygon_margin(lf, rf, leaning_com),
            "balance offset must strictly improve support margin"
        );
    }

    #[test]
    fn pelvis_balance_offset_grounds_pelvis_on_slope() {
        let rig = RestRig::default();
        let (world_pos, _) = forward_kinematics(&rig, &Pose::default());
        let com = compute_com(&rig, &world_pos);

        // 20-degree uphill slope along +Z: left foot downhill (-0.12 m), right foot uphill (+0.12 m).
        let lf = Vec3::new(-0.09, -0.05, -0.20);
        let rf = Vec3::new(0.09, 0.18, 0.20);
        let normal = Vec3::new(0.0, 0.94, -0.34).normalize();

        let offset = pelvis_balance_offset(&rig, lf, rf, com, normal);
        assert!(offset.is_finite());
        // Pelvis must drop vertically so the downhill foot remains reachable.
        assert!(
            offset.y < -0.05,
            "expected downward pelvis grounding on slope, got {:?}",
            offset
        );

        // Verify adjusted hips height keeps the downhill leg within anatomical reach.
        let new_hips = rig.offset(JointId::Hips) + offset;
        let left_hip = new_hips + rig.offset(JointId::LeftUpperLeg);
        let dist_to_downhill_foot = (left_hip - lf).length();
        assert!(
            dist_to_downhill_foot <= rig.leg_length() + 1e-3,
            "downhill leg overextended: {} > {}",
            dist_to_downhill_foot,
            rig.leg_length()
        );
    }

    #[test]
    fn non_finite_inputs_return_zero_safely() {
        let rig = RestRig::default();
        assert_eq!(
            support_polygon_margin(Vec3::NAN, Vec3::ZERO, Vec3::ZERO),
            0.0
        );
        assert_eq!(
            pelvis_balance_offset(&rig, Vec3::NAN, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO),
            Vec3::ZERO
        );
    }
}
