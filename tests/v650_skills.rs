use core::f32::consts::{PI, TAU};

use ajian_motion::rig::{DEFAULT_ANKLE_HEIGHT_M, RestRig, forward_kinematics};
use ajian_motion::skills::{
    jump::{
        GRAVITY_MPS2, JumpKind, JumpParams, ballistic_flight_s, flight_duration_s, flight_z,
        sample_jump, timebase_bounds_s, timebase_flight_s,
    },
    kin::{
        align_quat, ease, frame_from_z_hint, qtime_sign_continuity, sanitize_f32, sanitize_quat,
        sanitize_unit_vec3, smoother, wrap_pi,
    },
    recovery::{sample_crouch_move, sample_reversal},
    stairs::{StairParams, sample_stair_phase},
    vault::{VaultParams, VaultStyle, resolve_style, sample_vault},
};
use ajian_motion::{JointId, Pose};
use glam::{Quat, Vec3};

fn assert_pose_valid(pose: &Pose, label: &str) {
    assert!(
        pose.root_pos.is_finite(),
        "{label}: non-finite root_pos {:?}",
        pose.root_pos
    );
    for (idx, q) in pose.rotations.iter().enumerate() {
        assert!(q.is_finite(), "{label}: non-finite quat at joint {idx}");
        let norm_err = (q.length() - 1.0).abs();
        assert!(
            norm_err < 1e-5,
            "{label}: joint {idx} norm error {norm_err} >= 1e-5"
        );
    }
}

fn max_pose_delta(a: &Pose, b: &Pose) -> (f32, f32) {
    let pos_diff = (a.root_pos - b.root_pos).length();
    let mut max_ang = 0.0_f32;
    for (qa, qb) in a.rotations.iter().zip(b.rotations.iter()) {
        let d = (*qa - *qb).length().min((*qa + *qb).length());
        let ang = 2.0 * (0.5 * d).min(1.0).asin();
        max_ang = max_ang.max(ang);
    }
    (pos_diff, max_ang)
}

/// Verifies true C1 continuity by comparing left and right finite-difference derivatives
/// of `root_pos` and every joint quaternion angular velocity across `t0`.
fn assert_c1_continuous<F: Fn(f32) -> Pose>(
    sample: F,
    t0: f32,
    eps: f32,
    max_pos_slope_jump: f32,
    max_ang_vel_jump: f32,
    label: &str,
) {
    let p_l = sample(t0 - eps);
    let p_m = sample(t0);
    let p_r = sample(t0 + eps);
    assert_pose_valid(&p_l, label);
    assert_pose_valid(&p_m, label);
    assert_pose_valid(&p_r, label);

    let vel_l = (p_m.root_pos - p_l.root_pos) / eps;
    let vel_r = (p_r.root_pos - p_m.root_pos) / eps;
    let pos_slope_jump = (vel_r - vel_l).length();
    assert!(
        pos_slope_jump <= max_pos_slope_jump,
        "{label} at t={t0}: root_pos slope jump {pos_slope_jump:.4} > {max_pos_slope_jump:.4} (vel_l={vel_l:?}, vel_r={vel_r:?})"
    );

    for j in 0..JointId::COUNT {
        let ql = p_l.rotations[j];
        let qm = qtime_sign_continuity(ql, p_m.rotations[j]);
        let qr = qtime_sign_continuity(qm, p_r.rotations[j]);
        let dq_l = ql.conjugate() * qm;
        let dq_r = qm.conjugate() * qr;
        let omega_l = Vec3::new(dq_l.x, dq_l.y, dq_l.z) * (2.0 / eps);
        let omega_r = Vec3::new(dq_r.x, dq_r.y, dq_r.z) * (2.0 / eps);
        let ang_jump = (omega_r - omega_l).length();
        assert!(
            ang_jump <= max_ang_vel_jump,
            "{label} at t={t0} joint {j}: angular velocity jump {ang_jump:.4} > {max_ang_vel_jump:.4}"
        );
    }
}

#[test]
fn kin_smoother_and_ease_bounds_and_symmetry() {
    assert_eq!(smoother(-1.0, 0.0, 1.0), 0.0);
    assert_eq!(smoother(0.0, 0.0, 1.0), 0.0);
    assert!((smoother(0.5, 0.0, 1.0) - 0.5).abs() < 1e-6);
    assert_eq!(smoother(1.0, 0.0, 1.0), 1.0);
    assert_eq!(smoother(2.0, 0.0, 1.0), 1.0);

    assert_eq!(ease(0.0, 0.0, 1.0), 0.0);
    assert!((ease(0.5, 0.0, 1.0) - 0.5).abs() < 1e-6);
    assert_eq!(ease(1.0, 0.0, 1.0), 1.0);

    for i in 1..=20 {
        let t0 = (i - 1) as f32 / 20.0;
        let t1 = i as f32 / 20.0;
        assert!(smoother(t1, 0.0, 1.0) >= smoother(t0, 0.0, 1.0));
        assert!(ease(t1, 0.0, 1.0) >= ease(t0, 0.0, 1.0));
        assert!((smoother(t0, 0.0, 1.0) + smoother(1.0 - t0, 0.0, 1.0) - 1.0).abs() < 1e-5);
    }

    assert_eq!(smoother(f32::NAN, 0.0, 1.0), 0.0);
    assert_eq!(ease(f32::INFINITY, 0.0, 1.0), 0.0);
}

#[test]
fn kin_wrap_pi_and_sanitizers() {
    assert!((wrap_pi(0.0)).abs() < 1e-6);
    assert!((wrap_pi(TAU) - 0.0).abs() < 1e-5);
    assert!((wrap_pi(3.0 * PI) - (-PI)).abs() < 1e-5);
    assert!((wrap_pi(-3.0 * PI) - (-PI)).abs() < 1e-5);
    assert!((wrap_pi(1.25) - 1.25).abs() < 1e-6);
    assert_eq!(wrap_pi(f32::NAN), 0.0);
    assert_eq!(wrap_pi(f32::INFINITY), 0.0);

    assert_eq!(sanitize_f32(f32::NAN, 0.5, 0.0, 1.0), 0.5);
    assert_eq!(sanitize_f32(f32::INFINITY, 0.5, 0.0, 1.0), 0.5);
    assert_eq!(sanitize_f32(5.0, 0.5, 0.0, 1.0), 1.0);
    assert_eq!(sanitize_unit_vec3(Vec3::ZERO, Vec3::Y), Vec3::Y);
    assert_eq!(sanitize_quat(Quat::NAN), Quat::IDENTITY);
}

#[test]
fn kin_large_finite_inputs_do_not_overflow_normalization() {
    let huge_v = Vec3::new(3.0e30, 4.0e30, 0.0);
    let u = sanitize_unit_vec3(huge_v, Vec3::Z);
    assert!(u.is_finite());
    assert!((u.length() - 1.0).abs() < 1e-5);
    assert!((u - Vec3::new(0.6, 0.8, 0.0)).length() < 1e-5);

    let huge_q = Quat::from_xyzw(0.0, 3.0e30, 0.0, 4.0e30);
    let qn = sanitize_quat(huge_q);
    assert!(qn.is_finite());
    assert!((qn.length() - 1.0).abs() < 1e-5);
    assert!((qn.y - 0.6).abs() < 1e-5 && (qn.w - 0.8).abs() < 1e-5);

    let qa = align_quat(Vec3::new(1.0e30, 0.0, 0.0), Vec3::new(0.0, 2.0e30, 0.0));
    assert!(qa.is_finite() && (qa.length() - 1.0).abs() < 1e-5);
    assert!(((qa * Vec3::X) - Vec3::Y).length() < 1e-5);

    let frame = frame_from_z_hint(Vec3::new(0.0, 0.0, 1.0e30), Vec3::new(0.0, 1.0e30, 0.0));
    assert!(frame.is_finite());
    assert!((frame.determinant() - 1.0).abs() < 1e-4);
    assert!((frame.z_axis - Vec3::Z).length() < 1e-5);

    let qcont = qtime_sign_continuity(Quat::IDENTITY, Quat::from_xyzw(0.0, 0.0, 0.0, -1.0e30));
    assert!(qcont.is_finite() && (qcont.length() - 1.0).abs() < 1e-5);
    assert!(qcont.w > 0.999);
}

#[test]
fn kin_align_quat_parallel_orthogonal_antiparallel_and_degenerate() {
    let q_id = align_quat(Vec3::Z, Vec3::Z);
    assert!((q_id.length() - 1.0).abs() < 1e-5);
    assert!(((q_id * Vec3::Z) - Vec3::Z).length() < 1e-5);

    let q_90 = align_quat(Vec3::X, Vec3::Y);
    assert!((q_90.length() - 1.0).abs() < 1e-5);
    assert!(((q_90 * Vec3::X) - Vec3::Y).length() < 1e-5);

    let q_anti = align_quat(Vec3::Z, Vec3::NEG_Z);
    assert!((q_anti.length() - 1.0).abs() < 1e-5);
    assert!(((q_anti * Vec3::Z) - Vec3::NEG_Z).length() < 1e-5);

    assert_eq!(align_quat(Vec3::ZERO, Vec3::Y), Quat::IDENTITY);
    assert_eq!(align_quat(Vec3::NAN, Vec3::Y), Quat::IDENTITY);
}

#[test]
fn kin_frame_from_z_hint_is_right_handed_orthonormal() {
    for (z, hint) in [
        (Vec3::new(0.3, 0.2, 0.9), Vec3::Y),
        (Vec3::Y, Vec3::Y), // collinear fallback
        (Vec3::NEG_X, Vec3::Z),
        (Vec3::ZERO, Vec3::Y),
        (Vec3::NAN, Vec3::NAN),
    ] {
        let m = frame_from_z_hint(z, hint);
        assert!(m.is_finite());
        let det = m.determinant();
        assert!((det - 1.0).abs() < 1e-4, "expected det=+1, got {det}");
        let mtm = m.transpose() * m;
        for c in 0..3 {
            for r in 0..3 {
                let expected = if r == c { 1.0 } else { 0.0 };
                assert!(
                    (mtm.col(c)[r] - expected).abs() < 1e-4,
                    "non-orthonormal M^T M at ({r},{c})"
                );
            }
        }
    }
}

#[test]
fn kin_qtime_sign_continuity_keeps_same_hemisphere() {
    let prev = Quat::from_rotation_y(0.4);
    let flipped = -Quat::from_rotation_y(0.42);
    assert!(prev.dot(flipped) < 0.0);
    let fixed = qtime_sign_continuity(prev, flipped);
    assert!(prev.dot(fixed) > 0.99);
    assert!((fixed.length() - 1.0).abs() < 1e-5);

    let fallback = qtime_sign_continuity(prev, Quat::NAN);
    assert!((fallback - prev).length() < 1e-5);
}

#[test]
fn jump12_ballistic_duration_and_timebase_parity() {
    let spring = JumpParams::default();
    let expected_raw = 2.0 * (2.0 * 0.192_f32 / GRAVITY_MPS2).sqrt();
    assert!((ballistic_flight_s(&spring) - expected_raw).abs() < 1e-6);
    // Frame-quantized at 60 Hz: round(0.395694 * 60) / 60 = 24 / 60 = 0.4 s
    assert!((flight_duration_s(&spring) - 24.0 / 60.0).abs() < 1e-6);
    assert_eq!(flight_duration_s(&spring), timebase_flight_s(&spring));

    let (t_min, t_max) = timebase_bounds_s(&spring);
    assert!(t_min < -1.0 && t_max > 1.5);

    let stride = JumpParams {
        kind: JumpKind::Stride,
        height_m: 0.25,
        drop_m: 0.50,
        ..JumpParams::default()
    };
    let expected_stride =
        (2.0 * 0.25_f32 / GRAVITY_MPS2).sqrt() + (2.0 * 0.75_f32 / GRAVITY_MPS2).sqrt();
    assert!((ballistic_flight_s(&stride) - expected_stride).abs() < 1e-6);

    let drop = JumpParams {
        kind: JumpKind::Drop,
        drop_m: 0.80,
        ..JumpParams::default()
    };
    let expected_drop = (2.0 * 0.80_f32 / GRAVITY_MPS2).sqrt();
    assert!((ballistic_flight_s(&drop) - expected_drop).abs() < 1e-6);
}

#[test]
fn jump12_flight_z_exact_formula_parity() {
    let d = 0.42_f32;
    let dist = 1.65_f32;
    assert_eq!(flight_z(-0.2, d, dist), 0.0);
    assert_eq!(flight_z(0.0, d, dist), 0.0);
    assert!((flight_z(d, d, dist) - dist).abs() < 1e-6);
    assert!((flight_z(2.0 * d, d, dist) - dist).abs() < 1e-6);

    for i in 1..20 {
        let z = i as f32 / 20.0;
        let t = z * d;
        let expected = dist * (0.411 * smoother(z, 0.0, 1.0) + 0.589 * z);
        let got = flight_z(t, d, dist);
        assert!(
            (got - expected).abs() < 1e-6,
            "flight_z mismatch at z={z}: got {got}, expected {expected}"
        );
    }
}

#[test]
fn jump_real_c1_derivative_continuity_across_boundaries() {
    for kind in [JumpKind::Spring, JumpKind::Stride, JumpKind::Drop] {
        let params = JumpParams {
            kind,
            height_m: 0.24,
            drop_m: if kind == JumpKind::Spring { 0.0 } else { 0.40 },
            advance_m: 0.25,
            ..JumpParams::default()
        };
        let d = flight_duration_s(&params);
        let eps = 5.0e-4_f32;
        for boundary in [0.0, 0.5 * d, d] {
            assert_c1_continuous(
                |t| sample_jump(&params, t).pose,
                boundary,
                eps,
                0.25,
                0.60,
                "jump C1",
            );
        }
        let apex = sample_jump(&params, 0.5 * d);
        assert!(apex.airborne > 0.9);
        if kind == JumpKind::Spring {
            assert!(apex.hip_height_m > 1.10);
        } else {
            assert!(apex.hip_height_m > 0.91 - params.drop_m + 0.15);
        }
    }
}

#[test]
fn vault12_resolve_style_exact_upstream_thresholds() {
    let seat_p = VaultParams {
        height_m: 0.904,
        speed_mps: 3.17,
        depth_m: 0.15,
        style: VaultStyle::Auto,
        ..VaultParams::default()
    };
    assert_eq!(resolve_style(&seat_p), VaultStyle::Seat);

    let below_seat = VaultParams {
        height_m: 0.902,
        speed_mps: 3.17,
        depth_m: 0.15,
        style: VaultStyle::Auto,
        ..VaultParams::default()
    };
    assert_eq!(resolve_style(&below_seat), VaultStyle::Double);

    let single_p = VaultParams {
        height_m: 0.866,
        speed_mps: 3.68,
        depth_m: 0.269,
        style: VaultStyle::Auto,
        ..VaultParams::default()
    };
    assert_eq!(resolve_style(&single_p), VaultStyle::Single);

    let deep_double = VaultParams {
        height_m: 0.866,
        speed_mps: 4.10,
        depth_m: 0.271,
        style: VaultStyle::Auto,
        ..VaultParams::default()
    };
    assert_eq!(resolve_style(&deep_double), VaultStyle::Double);

    let exchange_p = VaultParams {
        style: VaultStyle::Single,
        exchange: true,
        depth_m: 0.30,
        ..VaultParams::default()
    };
    assert_eq!(resolve_style(&exchange_p), VaultStyle::Seat);

    let explicit_double = VaultParams {
        style: VaultStyle::Double,
        speed_mps: 4.5,
        depth_m: 0.15,
        ..VaultParams::default()
    };
    assert_eq!(resolve_style(&explicit_double), VaultStyle::Double);
}

#[test]
fn vault_all_styles_hand_contacts_exit_speed_and_left_mirror() {
    for style in [VaultStyle::Single, VaultStyle::Double, VaultStyle::Seat] {
        let p = VaultParams {
            style,
            ..VaultParams::default()
        };
        let mid = sample_vault(&p, 0.40);
        assert_eq!(mid.style, style);
        assert_pose_valid(&mid.pose, "vault mid");
        assert!(mid.apex_height_m > p.height_m);
        assert!(mid.right_hand_contact > 0.5);
        if style == VaultStyle::Single {
            assert_eq!(mid.left_hand_contact, 0.0);
        }
    }

    // Verify `exit_speed_mps` actively drives post-vault forward travel.
    let slow_exit = sample_vault(
        &VaultParams {
            exit_speed_mps: 2.1,
            ..VaultParams::default()
        },
        1.35,
    );
    let fast_exit = sample_vault(
        &VaultParams {
            exit_speed_mps: 5.0,
            ..VaultParams::default()
        },
        1.35,
    );
    assert!(fast_exit.pose.root_pos.z > slow_exit.pose.root_pos.z + 0.15);

    let right_v = sample_vault(&VaultParams::default(), 0.42);
    let left_v = sample_vault(
        &VaultParams {
            left: true,
            ..VaultParams::default()
        },
        0.42,
    );
    assert!((right_v.pose.root_pos.x + left_v.pose.root_pos.x).abs() < 1e-5);
    assert!((right_v.right_hand_contact - left_v.left_hand_contact).abs() < 1e-6);
    assert!((right_v.left_hand_contact - left_v.right_hand_contact).abs() < 1e-6);
}

#[test]
fn vault_real_c1_derivative_continuity_across_entry_and_exit() {
    for style in [VaultStyle::Single, VaultStyle::Double, VaultStyle::Seat] {
        let params = VaultParams {
            style,
            exit_speed_mps: 4.4,
            ..VaultParams::default()
        };
        let eps = 2.0e-3_f32;
        for u in [0.0, 0.25, 0.5, 0.75, 1.0] {
            assert_c1_continuous(
                |x| sample_vault(&params, x).pose,
                u,
                eps,
                0.25,
                1.0,
                "vault C1",
            );
        }
    }
}

#[test]
fn stairs_ascent_vs_descent_and_alternating_contacts() {
    let up = StairParams {
        rise_m: 0.18,
        ..StairParams::default()
    };
    let down = StairParams {
        rise_m: -0.18,
        ..StairParams::default()
    };
    let s_up = sample_stair_phase(&up, 0.25);
    let s_down = sample_stair_phase(&down, 0.25);
    assert_pose_valid(&s_up.pose, "stairs up");
    assert_pose_valid(&s_down.pose, "stairs down");
    assert!(
        s_up.trunk_pitch_rad > s_down.trunk_pitch_rad,
        "ascending should lean further forward than descending"
    );

    let mid_left = sample_stair_phase(&up, 0.50);
    let mid_right = sample_stair_phase(&up, 0.00);
    assert!(mid_left.left_foot_lift_m > 0.10);
    assert!(mid_left.right_contact > 0.9);
    assert!(mid_right.right_foot_lift_m > 0.10);
    assert!(mid_right.left_contact > 0.9);
}

#[test]
fn stairs_periodicity_and_real_c1_wrap_continuity() {
    let params = StairParams {
        run_blend: 0.4,
        ..StairParams::default()
    };
    let p0 = sample_stair_phase(&params, 0.0);
    let p1 = sample_stair_phase(&params, 1.0);
    let p_neg = sample_stair_phase(&params, -1.0);
    let (dp, da) = max_pose_delta(&p0.pose, &p1.pose);
    assert!(dp < 1e-5 && da < 1e-5);
    let (dp_n, da_n) = max_pose_delta(&p0.pose, &p_neg.pose);
    assert!(dp_n < 1e-5 && da_n < 1e-5);

    for boundary in [0.0, 0.25, 0.5, 0.75] {
        assert_c1_continuous(
            |ph| sample_stair_phase(&params, ph).pose,
            boundary,
            2.0e-3,
            0.25,
            1.0,
            "stairs C1",
        );
    }
}

#[test]
fn recovery_reversal_boundaries_c1_and_yaw_symmetry() {
    let start = sample_reversal(2.4, 1.2, 0.0);
    let mid_pos = sample_reversal(2.4, 1.2, 0.35);
    let mid_neg = sample_reversal(2.4, -1.2, 0.35);
    let end = sample_reversal(2.4, 1.2, 1.0);

    assert_eq!(start.support_weight, 0.0);
    assert_eq!(end.support_weight, 0.0);
    assert!(mid_pos.support_weight > 0.5);
    assert!(mid_pos.pelvis_offset.y < -0.02);
    assert!((mid_pos.trunk_roll_rad + mid_neg.trunk_roll_rad).abs() < 1e-5);
    assert!((mid_pos.trunk_yaw_rad + mid_neg.trunk_yaw_rad).abs() < 1e-5);
    assert_pose_valid(&mid_pos.pose, "reversal mid");

    for u in [0.0, 0.35, 0.62, 1.0] {
        assert_c1_continuous(
            |x| sample_reversal(2.4, 1.2, x).pose,
            u,
            2.0e-3,
            0.25,
            1.0,
            "reversal C1",
        );
    }
}

#[test]
fn recovery_crouch_move_depth_and_real_c1_wrap_continuity() {
    let standing = sample_crouch_move(0.0, 0.25);
    let crouched = sample_crouch_move(1.0, 0.25);
    assert!((standing.pose.root_pos.y - 0.910).abs() < 1e-5);
    assert!((crouched.pose.root_pos.y - 0.583).abs() < 0.02);
    assert!(crouched.trunk_pitch_rad > 0.4);

    for boundary in [0.0, 0.25, 0.5, 0.75] {
        assert_c1_continuous(
            |ph| sample_crouch_move(0.85, ph).pose,
            boundary,
            2.0e-3,
            0.25,
            1.0,
            "crouch C1",
        );
    }
}

#[test]
fn fk_ground_clearance_and_outward_knee_abduction_across_skills() {
    let rig = RestRig::default();

    // 1. Crouch move: full sweep across crouch depths & phases never penetrates floor,
    //    and knees splay outward away from the midline.
    for crouch in [0.0_f32, 0.5, 1.0] {
        for i in 0..20 {
            let ph = i as f32 / 20.0;
            let sample = sample_crouch_move(crouch, ph);
            let (wp, _) = forward_kinematics(&rig, &sample.pose);
            for j in [
                JointId::LeftFoot,
                JointId::RightFoot,
                JointId::LeftToe,
                JointId::RightToe,
            ] {
                assert!(
                    wp[j as usize].y >= -0.002,
                    "crouch({crouch}, {ph}) {j:?} penetrated floor: y={}",
                    wp[j as usize].y
                );
            }
            if crouch > 0.4 {
                assert!(
                    wp[JointId::RightLowerLeg as usize].x > wp[JointId::RightUpperLeg as usize].x,
                    "right knee should splay outward in crouch"
                );
                assert!(
                    wp[JointId::LeftLowerLeg as usize].x < wp[JointId::LeftUpperLeg as usize].x,
                    "left knee should splay outward in crouch"
                );
            }
        }
    }

    // 2. Spring jump: load, takeoff, flight, and landing stay strictly above floor.
    let jp = JumpParams::default();
    let d = flight_duration_s(&jp);
    for i in 0..=40 {
        let t = -0.60 + (i as f32 / 40.0) * (d + 1.20);
        let sample = sample_jump(&jp, t);
        let (wp, _) = forward_kinematics(&rig, &sample.pose);
        for j in [
            JointId::LeftFoot,
            JointId::RightFoot,
            JointId::LeftToe,
            JointId::RightToe,
        ] {
            assert!(
                wp[j as usize].y >= -0.002,
                "spring jump t={t:.3} {j:?} penetrated floor: y={}",
                wp[j as usize].y
            );
        }
    }

    // 3. Stairs: planted foot (`contact > 0.99`) stays grounded at ankle rest height,
    //    and neither foot/toe ever penetrates floor.
    let sp = StairParams::default();
    for i in 0..24 {
        let ph = i as f32 / 24.0;
        let sample = sample_stair_phase(&sp, ph);
        let (wp, _) = forward_kinematics(&rig, &sample.pose);
        for j in [
            JointId::LeftFoot,
            JointId::RightFoot,
            JointId::LeftToe,
            JointId::RightToe,
        ] {
            assert!(
                wp[j as usize].y >= -0.002,
                "stairs ph={ph:.3} {j:?} penetrated floor: y={}",
                wp[j as usize].y
            );
        }
        if sample.left_contact > 0.99 {
            let ay = wp[JointId::LeftFoot as usize].y;
            assert!(
                (ay - DEFAULT_ANKLE_HEIGHT_M).abs() < 0.012,
                "planted left ankle drifted on stairs: y={ay}"
            );
        }
        if sample.right_contact > 0.99 {
            let ay = wp[JointId::RightFoot as usize].y;
            assert!(
                (ay - DEFAULT_ANKLE_HEIGHT_M).abs() < 0.012,
                "planted right ankle drifted on stairs: y={ay}"
            );
        }
    }

    // 4. Vault Double mid-tuck: legs splay outward (right knee X > left knee X).
    let vp = VaultParams {
        style: VaultStyle::Double,
        ..VaultParams::default()
    };
    let (wp_v, _) = forward_kinematics(&rig, &sample_vault(&vp, 0.50).pose);
    assert!(
        wp_v[JointId::RightLowerLeg as usize].x > wp_v[JointId::RightUpperLeg as usize].x,
        "vault right knee should splay outward"
    );
    assert!(
        wp_v[JointId::LeftLowerLeg as usize].x < wp_v[JointId::LeftUpperLeg as usize].x,
        "vault left knee should splay outward"
    );
}

#[test]
fn all_four_skill_families_are_bit_for_bit_deterministic() {
    let sp = StairParams::default();
    assert_eq!(sample_stair_phase(&sp, 0.37), sample_stair_phase(&sp, 0.37));

    let jp = JumpParams {
        kind: JumpKind::Stride,
        height_m: 0.22,
        drop_m: 0.35,
        ..JumpParams::default()
    };
    assert_eq!(sample_jump(&jp, 0.19), sample_jump(&jp, 0.19));

    let vp = VaultParams {
        style: VaultStyle::Auto,
        ..VaultParams::default()
    };
    assert_eq!(sample_vault(&vp, 0.44), sample_vault(&vp, 0.44));

    assert_eq!(
        sample_reversal(2.9, -1.7, 0.41),
        sample_reversal(2.9, -1.7, 0.41)
    );
    assert_eq!(
        sample_crouch_move(0.73, 0.61),
        sample_crouch_move(0.73, 0.61)
    );
}

#[test]
fn nan_inf_and_extreme_inputs_produce_finite_unit_poses() {
    let bad_stairs = StairParams {
        tread_m: f32::NAN,
        rise_m: f32::INFINITY,
        speed_mps: f32::NEG_INFINITY,
        run_blend: 999.0,
        skip: 255,
        left_lead: false,
        assertive: -1e9,
        emphasis: f32::NAN,
    };
    for phase in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1e6, 1e6] {
        let s = sample_stair_phase(&bad_stairs, phase);
        assert_pose_valid(&s.pose, "bad stairs");
        assert!(s.left_foot_lift_m.is_finite() && s.right_foot_lift_m.is_finite());
    }

    let bad_jump = JumpParams {
        kind: JumpKind::Drop,
        height_m: f32::NAN,
        drop_m: f32::INFINITY,
        speed_mps: f32::NEG_INFINITY,
        advance_m: 1e9,
        before_s: f32::NAN,
        after_s: f32::INFINITY,
        arm: -50.0,
        energy: f32::NAN,
        hz: 0,
    };
    assert!(flight_duration_s(&bad_jump).is_finite() && flight_duration_s(&bad_jump) > 0.0);
    for t in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1e5, 1e5] {
        let s = sample_jump(&bad_jump, t);
        assert_pose_valid(&s.pose, "bad jump");
        assert!(s.flight_z_m.is_finite() && s.hip_height_m.is_finite());
    }

    let bad_vault = VaultParams {
        height_m: f32::NAN,
        depth_m: f32::NEG_INFINITY,
        style: VaultStyle::Auto,
        speed_mps: f32::INFINITY,
        exit_speed_mps: f32::NAN,
        left: true,
        exchange: false,
        arm: f32::NAN,
        energy: -999.0,
    };
    for u in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1e5, 1e5] {
        let s = sample_vault(&bad_vault, u);
        assert_pose_valid(&s.pose, "bad vault");
        assert!(s.duration_s.is_finite() && s.travel_m.is_finite());
    }

    for &(a, b, c) in &[
        (f32::NAN, f32::NAN, f32::NAN),
        (f32::INFINITY, f32::NEG_INFINITY, 1e9),
        (-1e9, 1e9, -1e9),
    ] {
        let r = sample_reversal(a, b, c);
        assert_pose_valid(&r.pose, "bad reversal");
        let cm = sample_crouch_move(a, b);
        assert_pose_valid(&cm.pose, "bad crouch");
    }
}

#[test]
fn dense_sweep_unit_quaternion_norms_across_all_skills() {
    let sp = StairParams::default();
    let jp = JumpParams::default();
    let vp = VaultParams::default();
    let d = flight_duration_s(&jp);

    for i in 0..=40 {
        let u = i as f32 / 40.0;
        assert_pose_valid(&sample_stair_phase(&sp, u).pose, "sweep stairs");
        assert_pose_valid(&sample_jump(&jp, (u - 0.25) * 2.0 * d).pose, "sweep jump");
        assert_pose_valid(&sample_vault(&vp, u * 1.4 - 0.2).pose, "sweep vault");
        assert_pose_valid(&sample_reversal(3.2, 2.1, u).pose, "sweep reversal");
        assert_pose_valid(&sample_crouch_move(0.9, u).pose, "sweep crouch");
    }
}

#[test]
fn vault_exact_entry_and_exit_velocities_and_full_range_fk_grounding() {
    let rig = RestRig::default();
    let eps = 1.0e-3_f32;

    for style in [VaultStyle::Single, VaultStyle::Double, VaultStyle::Seat] {
        for height_m in [0.657_f32, 0.866, 1.078] {
            for &(speed_mps, exit_speed_mps) in &[(2.15_f32, 2.40_f32), (3.85, 4.65), (5.20, 4.10)]
            {
                let params = VaultParams {
                    style,
                    height_m,
                    speed_mps,
                    exit_speed_mps,
                    ..VaultParams::default()
                };
                let sample0 = sample_vault(&params, 0.0);
                let d = sample0.duration_s;
                let obs_z = sample0.obstacle_z_m;
                let half_depth = 0.5 * params.depth_m;

                // Exact entry velocity d(root_z)/dt == speed_mps at u = 0.
                let z_pre = sample_vault(&params, -eps).pose.root_pos.z;
                let z_post = sample_vault(&params, eps).pose.root_pos.z;
                let v_entry = (z_post - z_pre) / (2.0 * eps * d);
                assert!(
                    (v_entry - params.speed_mps).abs() < 1e-2,
                    "vault {style:?} h={height_m} v={speed_mps} entry vel {v_entry:.4} != {}",
                    params.speed_mps
                );

                // Exact exit velocity d(root_z)/dt == exit_speed_mps at u = 1.
                let z_e_pre = sample_vault(&params, 1.0 - eps).pose.root_pos.z;
                let z_e_post = sample_vault(&params, 1.0 + eps).pose.root_pos.z;
                let v_exit = (z_e_post - z_e_pre) / (2.0 * eps * d);
                assert!(
                    (v_exit - params.exit_speed_mps).abs() < 1e-2,
                    "vault {style:?} h={height_m} v={speed_mps} exit vel {v_exit:.4} != {}",
                    params.exit_speed_mps
                );

                // Full u in [-0.5, 1.5] FK floor clearance, ankle+toe obstacle-top clearance,
                // endpoint grounding (`|ankle_y - 0.075| <= 0.003 m`), and peak leg angular
                // velocity (`<= 25 rad/s`, no knee whip).
                let steps = 80usize;
                let du = 2.0 / steps as f32;
                let dt = du * d;
                let mut prev_pose: Option<Pose> = None;
                let leg_joints = [
                    JointId::LeftUpperLeg,
                    JointId::LeftLowerLeg,
                    JointId::RightUpperLeg,
                    JointId::RightLowerLeg,
                ];
                for i in 0..=steps {
                    let u = -0.5 + du * i as f32;
                    let sample = sample_vault(&params, u);
                    let (wp, _) = forward_kinematics(&rig, &sample.pose);
                    for j in [
                        JointId::LeftFoot,
                        JointId::RightFoot,
                        JointId::LeftToe,
                        JointId::RightToe,
                    ] {
                        let p = wp[j as usize];
                        assert!(
                            p.y >= -0.002,
                            "vault {style:?} h={height_m} v={speed_mps} u={u:.3} {j:?} penetrated floor: y={}",
                            p.y
                        );
                        if (p.z - obs_z).abs() <= half_depth {
                            assert!(
                                p.y >= height_m,
                                "vault {style:?} h={height_m} v={speed_mps} u={u:.3} {j:?} clipped obstacle top: y={:.4} < {height_m:.4} at z={:.4} (obs_z={obs_z:.4})",
                                p.y,
                                p.z
                            );
                        }
                    }
                    if i == 0 || i == steps {
                        for ankle in [JointId::LeftFoot, JointId::RightFoot] {
                            let err = (wp[ankle as usize].y - DEFAULT_ANKLE_HEIGHT_M).abs();
                            assert!(
                                err <= 0.003,
                                "vault {style:?} h={height_m} v={speed_mps} endpoint u={u:.1} {ankle:?} floated: y={:.5} (err={err:.5})",
                                wp[ankle as usize].y
                            );
                        }
                    }
                    if let Some(prev) = prev_pose {
                        for lj in leg_joints {
                            let qa = prev.rotations[lj as usize];
                            let qb = qtime_sign_continuity(qa, sample.pose.rotations[lj as usize]);
                            let dq = qa.conjugate() * qb;
                            let omega = 2.0 * Vec3::new(dq.x, dq.y, dq.z).length() / dt;
                            assert!(
                                omega <= 25.0,
                                "vault {style:?} h={height_m} v={speed_mps} u={u:.3} {lj:?} angular vel {omega:.2} rad/s > 25 rad/s"
                            );
                        }
                    }
                    prev_pose = Some(sample.pose);
                }
            }
        }
    }

    // Deep obstacles (`depth_m in {0.068, 0.162, 0.394}`), `exchange: true`, and exit-faster
    // pairs `(2.5, 4.0)` and `(2.0, 5.337)` at max height `h = 1.078`.
    let leg_joints = [
        JointId::LeftUpperLeg,
        JointId::LeftLowerLeg,
        JointId::RightUpperLeg,
        JointId::RightLowerLeg,
    ];
    let mut edge_cases = Vec::new();
    for depth_m in [0.068_f32, 0.162, 0.394] {
        for &(speed_mps, exit_speed_mps) in &[(2.5_f32, 4.0_f32), (2.0, 5.337)] {
            for style in [VaultStyle::Single, VaultStyle::Double, VaultStyle::Seat] {
                edge_cases.push(VaultParams {
                    style,
                    height_m: 1.078,
                    depth_m,
                    speed_mps,
                    exit_speed_mps,
                    exchange: false,
                    ..VaultParams::default()
                });
            }
        }
    }
    for &(speed_mps, exit_speed_mps) in &[(2.5_f32, 4.0_f32), (2.0, 5.337), (3.725, 3.725)] {
        edge_cases.push(VaultParams {
            style: VaultStyle::Seat,
            height_m: 1.078,
            depth_m: 0.394,
            speed_mps,
            exit_speed_mps,
            exchange: true,
            ..VaultParams::default()
        });
    }
    for params in edge_cases {
        let s0 = sample_vault(&params, 0.0);
        let d = s0.duration_s;
        let obs_z = s0.obstacle_z_m;
        let half_depth = 0.5 * params.depth_m;
        let steps = 80usize;
        let du = 2.0 / steps as f32;
        let dt = du * d;
        let mut prev_pose: Option<Pose> = None;
        for i in 0..=steps {
            let u = -0.5 + du * i as f32;
            let sample = sample_vault(&params, u);
            let (wp, _) = forward_kinematics(&rig, &sample.pose);
            for j in [
                JointId::LeftFoot,
                JointId::RightFoot,
                JointId::LeftToe,
                JointId::RightToe,
            ] {
                let p = wp[j as usize];
                assert!(
                    p.y >= -0.002,
                    "vault edge {params:?} u={u:.3} {j:?} floor penetration: y={}",
                    p.y
                );
                if (p.z - obs_z).abs() <= half_depth {
                    assert!(
                        p.y >= params.height_m,
                        "vault edge {params:?} u={u:.3} {j:?} clipped obstacle top: y={:.4} < {:.4} at z={:.4} (obs_z={obs_z:.4})",
                        p.y,
                        params.height_m,
                        p.z
                    );
                }
            }
            if let Some(prev) = prev_pose {
                for lj in leg_joints {
                    let qa = prev.rotations[lj as usize];
                    let qb = qtime_sign_continuity(qa, sample.pose.rotations[lj as usize]);
                    let dq = qa.conjugate() * qb;
                    let omega = 2.0 * Vec3::new(dq.x, dq.y, dq.z).length() / dt;
                    assert!(
                        omega <= 25.0,
                        "vault edge {params:?} u={u:.3} {lj:?} angular vel {omega:.2} rad/s > 25 rad/s"
                    );
                }
            }
            prev_pose = Some(sample.pose);
        }
    }
}

#[test]
fn two_sided_planted_ankle_height_and_support_weight_c1() {
    let rig = RestRig::default();

    // Neutral reversal (u = 0), neutral crouch (crouch_01 = 0), jump at rest (t = -1.0),
    // and vault approach/landing endpoints (u = -0.5, 1.5) must keep both ankles within
    // 3 mm of DEFAULT_ANKLE_HEIGHT_M (0.075 m) without floating.
    for (label, pose) in [
        ("neutral reversal", sample_reversal(2.5, 1.0, 0.0).pose),
        ("neutral crouch", sample_crouch_move(0.0, 0.25).pose),
        (
            "jump at rest",
            sample_jump(&JumpParams::default(), -1.0).pose,
        ),
        (
            "vault approach u=-0.5",
            sample_vault(&VaultParams::default(), -0.5).pose,
        ),
        (
            "vault landing u=1.5",
            sample_vault(&VaultParams::default(), 1.5).pose,
        ),
    ] {
        let (wp, _) = forward_kinematics(&rig, &pose);
        for ankle in [JointId::LeftFoot, JointId::RightFoot] {
            let err = (wp[ankle as usize].y - DEFAULT_ANKLE_HEIGHT_M).abs();
            assert!(
                err <= 0.003,
                "{label} {ankle:?} drifted from 0.075 m: y={:.5} (err={err:.5})",
                wp[ankle as usize].y
            );
        }
    }

    // Stairs full-contact planted foot stays within 3 mm of DEFAULT_ANKLE_HEIGHT_M.
    let sp = StairParams::default();
    for i in 0..24 {
        let ph = i as f32 / 24.0;
        let s = sample_stair_phase(&sp, ph);
        let (wp, _) = forward_kinematics(&rig, &s.pose);
        if s.left_contact >= 0.999 {
            let err = (wp[JointId::LeftFoot as usize].y - DEFAULT_ANKLE_HEIGHT_M).abs();
            assert!(
                err <= 0.003,
                "stairs ph={ph:.3} planted LeftFoot err={err:.5}"
            );
        }
        if s.right_contact >= 0.999 {
            let err = (wp[JointId::RightFoot as usize].y - DEFAULT_ANKLE_HEIGHT_M).abs();
            assert!(
                err <= 0.003,
                "stairs ph={ph:.3} planted RightFoot err={err:.5}"
            );
        }
    }

    // Recovery support_weight must remain C1-smooth even at max speed (5.5) and near-PI yaw (3.1).
    let eps = 5.0e-4_f32;
    for i in 1..40 {
        let u = i as f32 / 40.0;
        let wl = sample_reversal(5.5, 3.1, u - eps).support_weight;
        let wm = sample_reversal(5.5, 3.1, u).support_weight;
        let wr = sample_reversal(5.5, 3.1, u + eps).support_weight;
        let dl = (wm - wl) / eps;
        let dr = (wr - wm) / eps;
        assert!(
            (dr - dl).abs() < 0.25,
            "support_weight C1 jump at u={u:.3}: dl={dl:.4}, dr={dr:.4}"
        );
    }
}

#[test]
fn dense_interior_c1_sweeps_and_reversal_zero_yaw_continuity() {
    let eps = 5.0e-4_f32;

    // 1. Default Spring, Stride, and max-arm/energy Jump across dense interior sweep.
    for params in [
        JumpParams::default(),
        JumpParams {
            kind: JumpKind::Stride,
            height_m: 0.30,
            drop_m: 0.45,
            speed_mps: 4.5,
            ..JumpParams::default()
        },
        JumpParams {
            kind: JumpKind::Spring,
            height_m: 0.349,
            arm: 1.26,
            energy: 1.32,
            ..JumpParams::default()
        },
    ] {
        let d = flight_duration_s(&params);
        for i in 0..=24 {
            let t = -0.50 + (i as f32 / 24.0) * (d + 1.0);
            assert_c1_continuous(
                |x| sample_jump(&params, x).pose,
                t,
                eps,
                0.25,
                0.65,
                "dense jump C1",
            );
        }
    }

    // 2. Reversal with extreme yaw_delta = 3.1 across dense interior u sweep,
    //    plus zero-pop continuity across yaw_delta == 0.
    for i in 1..24 {
        let u = i as f32 / 24.0;
        assert_c1_continuous(
            |x| sample_reversal(4.2, 3.1, x).pose,
            u,
            eps,
            0.25,
            0.65,
            "dense reversal yaw=3.1 C1",
        );
    }
    let rev_pos = sample_reversal(3.0, 1e-4, 0.35);
    let rev_neg = sample_reversal(3.0, -1e-4, 0.35);
    let (dp_zero, da_zero) = max_pose_delta(&rev_pos.pose, &rev_neg.pose);
    assert!(
        dp_zero < 1e-3 && da_zero < 1e-2,
        "reversal yaw==0 pop detected: dp={dp_zero}, da={da_zero}"
    );

    // 3. Stairs at extreme skip=2, rise=±0.232 across dense phase sweep.
    for rise_m in [0.232_f32, -0.232_f32] {
        let sp = StairParams {
            skip: 2,
            rise_m,
            run_blend: 0.6,
            emphasis: 1.3,
            ..StairParams::default()
        };
        for i in 0..24 {
            let ph = i as f32 / 24.0;
            assert_c1_continuous(
                |x| sample_stair_phase(&sp, x).pose,
                ph,
                eps,
                0.25,
                0.65,
                "dense stairs skip=2 C1",
            );
        }
    }

    // 4. Vault dense interior C1 sweep across u in [-0.45, 1.45].
    let vp = VaultParams {
        style: VaultStyle::Double,
        speed_mps: 3.9,
        exit_speed_mps: 4.7,
        ..VaultParams::default()
    };
    for i in 0..=24 {
        let u = -0.45 + 1.9 * (i as f32 / 24.0);
        assert_c1_continuous(
            |x| sample_vault(&vp, x).pose,
            u,
            eps,
            0.25,
            0.65,
            "dense vault C1",
        );
    }
}
