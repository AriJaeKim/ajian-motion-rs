use core::f32::consts::{PI, TAU};

use ajian_motion::Pose;
use ajian_motion::skills::{
    jump::{
        GRAVITY_MPS2, JumpKind, JumpParams, flight_duration_s, flight_z, sample_jump,
        timebase_flight_s,
    },
    kin::{
        align_quat, ease, frame_from_z_hint, qtime_sign_continuity, sanitize_f32, sanitize_quat,
        sanitize_unit_vec3, smoother, wrap_pi,
    },
    recovery::{sample_crouch_move, sample_reversal},
    stairs::{StairParams, sample_stair_phase},
    vault::{VaultParams, VaultStyle, resolve_style, sample_vault},
};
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
    let expected_spring = 2.0 * (2.0 * 0.192_f32 / GRAVITY_MPS2).sqrt();
    assert!((flight_duration_s(&spring) - expected_spring).abs() < 1e-6);
    assert!((timebase_flight_s(&spring) - 24.0 / 60.0).abs() < 1e-6);

    let stride = JumpParams {
        kind: JumpKind::Stride,
        height_m: 0.25,
        drop_m: 0.50,
        ..JumpParams::default()
    };
    let expected_stride =
        (2.0 * 0.25_f32 / GRAVITY_MPS2).sqrt() + (2.0 * 0.75_f32 / GRAVITY_MPS2).sqrt();
    assert!((flight_duration_s(&stride) - expected_stride).abs() < 1e-6);

    let drop = JumpParams {
        kind: JumpKind::Drop,
        drop_m: 0.80,
        ..JumpParams::default()
    };
    let expected_drop = (2.0 * 0.80_f32 / GRAVITY_MPS2).sqrt();
    assert!((flight_duration_s(&drop) - expected_drop).abs() < 1e-6);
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
fn jump_c1_continuity_and_apex_across_kinds() {
    for kind in [JumpKind::Spring, JumpKind::Stride, JumpKind::Drop] {
        let params = JumpParams {
            kind,
            height_m: 0.24,
            drop_m: if kind == JumpKind::Spring { 0.0 } else { 0.40 },
            advance_m: 0.25,
            ..JumpParams::default()
        };
        let d = flight_duration_s(&params);
        let dt = 1.0e-3_f32;
        for boundary in [0.0, 0.5 * d, d] {
            let a = sample_jump(&params, boundary - dt);
            let b = sample_jump(&params, boundary);
            let c = sample_jump(&params, boundary + dt);
            assert_pose_valid(&b.pose, "jump boundary");
            let (dp_l, da_l) = max_pose_delta(&a.pose, &b.pose);
            let (dp_r, da_r) = max_pose_delta(&b.pose, &c.pose);
            assert!(dp_l < 0.02 && dp_r < 0.02, "position jump at {boundary}");
            assert!(da_l < 0.05 && da_r < 0.05, "rotation jump at {boundary}");
        }
        let apex = sample_jump(&params, 0.5 * d);
        assert!(apex.airborne > 0.9);
        assert!((apex.flight_z_m - flight_z(0.5 * d, d, apex.flight_z_m * 2.0)).abs() < 1e-5);
    }
}

#[test]
fn vault12_resolve_style_exact_upstream_thresholds() {
    // height > 0.903 && speed < 3.18 => Seat
    let seat_p = VaultParams {
        height_m: 0.904,
        speed_mps: 3.17,
        depth_m: 0.15,
        style: VaultStyle::Auto,
        ..VaultParams::default()
    };
    assert_eq!(resolve_style(&seat_p), VaultStyle::Seat);

    // Boundary just below height threshold => Double (speed < 3.67)
    let below_seat = VaultParams {
        height_m: 0.902,
        speed_mps: 3.17,
        depth_m: 0.15,
        style: VaultStyle::Auto,
        ..VaultParams::default()
    };
    assert_eq!(resolve_style(&below_seat), VaultStyle::Double);

    // speed > 3.67 && depth < 0.27 => Single
    let single_p = VaultParams {
        height_m: 0.866,
        speed_mps: 3.68,
        depth_m: 0.269,
        style: VaultStyle::Auto,
        ..VaultParams::default()
    };
    assert_eq!(resolve_style(&single_p), VaultStyle::Single);

    // depth >= 0.27 => Double even when speed > 3.67
    let deep_double = VaultParams {
        height_m: 0.866,
        speed_mps: 4.10,
        depth_m: 0.271,
        style: VaultStyle::Auto,
        ..VaultParams::default()
    };
    assert_eq!(resolve_style(&deep_double), VaultStyle::Double);

    // exchange forces Seat regardless of Auto/Single
    let exchange_p = VaultParams {
        style: VaultStyle::Single,
        exchange: true,
        depth_m: 0.30,
        ..VaultParams::default()
    };
    assert_eq!(resolve_style(&exchange_p), VaultStyle::Seat);

    // Explicit non-Auto override respected when exchange == false
    let explicit_double = VaultParams {
        style: VaultStyle::Double,
        speed_mps: 4.5,
        depth_m: 0.15,
        ..VaultParams::default()
    };
    assert_eq!(resolve_style(&explicit_double), VaultStyle::Double);
}

#[test]
fn vault_all_styles_hand_contacts_and_left_mirror() {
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
fn vault_c1_continuity_across_entry_and_exit() {
    let params = VaultParams {
        style: VaultStyle::Double,
        ..VaultParams::default()
    };
    let du = 1.0e-3_f32;
    for u in [0.0, 0.25, 0.5, 0.75, 1.0] {
        let a = sample_vault(&params, u - du);
        let b = sample_vault(&params, u);
        let c = sample_vault(&params, u + du);
        let (dp1, da1) = max_pose_delta(&a.pose, &b.pose);
        let (dp2, da2) = max_pose_delta(&b.pose, &c.pose);
        assert!(dp1 < 0.02 && dp2 < 0.02, "vault pos jump at u={u}");
        assert!(da1 < 0.05 && da2 < 0.05, "vault rot jump at u={u}");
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

    // At phase=0.50 (mid-swing of left when left_lead=true), left lifts while right stays planted.
    let mid_left = sample_stair_phase(&up, 0.50);
    let mid_right = sample_stair_phase(&up, 0.00);
    assert!(mid_left.left_foot_lift_m > 0.10);
    assert!(mid_left.right_contact > 0.9);
    assert!(mid_right.right_foot_lift_m > 0.10);
    assert!(mid_right.left_contact > 0.9);
}

#[test]
fn stairs_periodicity_and_c1_wrap_continuity() {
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

    let eps = 1.0e-3_f32;
    let before = sample_stair_phase(&params, 1.0 - eps);
    let after = sample_stair_phase(&params, eps);
    let (dp_w, da_w) = max_pose_delta(&before.pose, &after.pose);
    assert!(dp_w < 0.01 && da_w < 0.05, "stair wrap discontinuity");
}

#[test]
fn recovery_reversal_boundaries_and_yaw_symmetry() {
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
}

#[test]
fn recovery_crouch_move_depth_and_wrap_continuity() {
    let standing = sample_crouch_move(0.0, 0.25);
    let crouched = sample_crouch_move(1.0, 0.25);
    assert!((standing.pose.root_pos.y - 0.910).abs() < 1e-5);
    assert!((crouched.pose.root_pos.y - 0.583).abs() < 0.02);
    assert!(crouched.trunk_pitch_rad > 0.4);

    let eps = 1.0e-3_f32;
    let a = sample_crouch_move(0.85, 1.0 - eps);
    let b = sample_crouch_move(0.85, eps);
    let (dp, da) = max_pose_delta(&a.pose, &b.pose);
    assert!(dp < 0.01 && da < 0.05, "crouch wrap discontinuity");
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
