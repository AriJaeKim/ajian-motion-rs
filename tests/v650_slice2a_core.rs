use core::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};
use std::panic::{AssertUnwindSafe, catch_unwind};

use ajian_motion::compose::Side;
use ajian_motion::conversational_hands::Cue;
use ajian_motion::digits::{BODY_PACKED_INDICES, JOINTS, Pose51, apply_analytical_grip, palm};
use ajian_motion::gait::{GaitMemo, GaitParams, evaluate_gait, evaluate_gait_held};
use ajian_motion::gesture_pose::{apply, apply_with_detail, overlay_with_detail, plan_scene};
use ajian_motion::held::{
    DEFAULT_KEY_WORDS, Held, KeyPacker, SteadyKey, canon_f32_bits, quantize_f32_bits,
};
use ajian_motion::retarget::{
    RETARGET_KEY_WORDS, RetargetMemo, RetargetOptions, TargetRig, retarget_pose,
    retarget_pose_held, retarget_pose_with_options,
};
use ajian_motion::rig::{RestRig, forward_kinematics, orient_yzx};
use ajian_motion::skills::{
    jump::{JumpKind, JumpMemo, JumpParams, sample_jump, sample_jump_held},
    kin::{
        ArmIkTarget, PALM_GRIP_OFFSET_M, palm_grip_offset_local, qtime_sign_continuity,
        solve_arm_ik, upper_chest_world_frame,
    },
    recovery::{
        CrouchMoveMemo, ReversalMemo, sample_crouch_move, sample_crouch_move_held, sample_reversal,
        sample_reversal_held,
    },
    stairs::{StairMemo, StairParams, sample_stair_phase, sample_stair_phase_held},
    vault::{VaultMemo, VaultParams, VaultStyle, sample_vault, sample_vault_held},
};
use ajian_motion::{DEFAULT_HIPS_Y_M, Detail, JointId, Pose};
use glam::{DQuat, Quat, Vec3};

fn assert_pose_unit_finite(pose: &Pose, label: &str) {
    assert!(
        pose.root_pos.is_finite(),
        "{label}: non-finite root_pos {:?}",
        pose.root_pos
    );
    for (idx, q) in pose.rotations.iter().enumerate() {
        assert!(q.is_finite(), "{label}: non-finite quat at joint {idx}");
        let err = (q.length() - 1.0).abs();
        assert!(err < 1e-5, "{label}: joint {idx} norm err {err} >= 1e-5");
    }
}

fn is_digit_index(i: usize) -> bool {
    (9..=23).contains(&i) || (28..=42).contains(&i)
}

#[test]
fn detail_enum_defaults_and_serde() {
    assert_eq!(Detail::default(), Detail::Full);
    assert!(Detail::Full.includes_digits());
    assert!(!Detail::Body.includes_digits());

    assert_eq!(serde_json::to_string(&Detail::Full).unwrap(), "\"full\"");
    assert_eq!(serde_json::to_string(&Detail::Body).unwrap(), "\"body\"");
    assert_eq!(
        serde_json::from_str::<Detail>("\"body\"").unwrap(),
        Detail::Body
    );

    // RetargetOptions without explicit `detail` deserializes to Detail::Full.
    let opts = RetargetOptions::default();
    assert_eq!(opts.detail, Detail::Full);
    let mut val = serde_json::to_value(&opts).unwrap();
    val.as_object_mut().unwrap().remove("detail");
    let roundtrip: RetargetOptions = serde_json::from_value(val).unwrap();
    assert_eq!(roundtrip.detail, Detail::Full);
}

#[test]
fn detail_body_fk_and_to_local_match_core_21_joints_and_skip_30_digits() {
    let gait = evaluate_gait(&GaitParams::default(), 1.23, 2.6, 0.2);
    let mut p51 = Pose51::from(&gait);
    apply_analytical_grip(&mut p51, Side::Left, 0.75);
    apply_analytical_grip(&mut p51, Side::Right, 0.40);

    // Confirm digits actually moved from identity.
    assert!((p51.rotations[9].dot(DQuat::IDENTITY).abs() - 1.0).abs() > 1e-3);
    assert!((p51.rotations[28].dot(DQuat::IDENTITY).abs() - 1.0).abs() > 1e-3);

    let full_w = p51.forward_kinematics().expect("full FK");
    let full_w_explicit = p51
        .forward_kinematics_with_detail(Detail::Full)
        .expect("explicit full FK");
    assert_eq!(full_w, full_w_explicit);

    let body_w = p51
        .forward_kinematics_with_detail(Detail::Body)
        .expect("body FK");

    // All 21 core body joints match Detail::Full bit-for-bit.
    for &idx in &BODY_PACKED_INDICES {
        assert_eq!(
            body_w.positions()[idx],
            full_w.positions()[idx],
            "body FK pos mismatch at joint {idx}"
        );
        assert_eq!(
            body_w.rotations()[idx],
            full_w.rotations()[idx],
            "body FK rot mismatch at joint {idx}"
        );
    }

    // All 30 digit joints stay DQuat::IDENTITY and copy their parent palm world position.
    for i in 9..=23 {
        assert_eq!(body_w.rotations()[i], DQuat::IDENTITY);
        assert_eq!(body_w.positions()[i], body_w.positions()[8]);
    }
    for i in 28..=42 {
        assert_eq!(body_w.rotations()[i], DQuat::IDENTITY);
        assert_eq!(body_w.positions()[i], body_w.positions()[27]);
    }

    // Body FK skips validating skipped digit quaternions (proving the 30-joint loop is skipped).
    let mut poisoned_digits = p51;
    poisoned_digits.rotations[12] = DQuat::NAN;
    poisoned_digits.rotations[35] = DQuat::from_xyzw(0.0, 0.0, 0.0, 0.0);
    assert!(poisoned_digits.forward_kinematics().is_none());
    assert!(
        poisoned_digits
            .forward_kinematics_with_detail(Detail::Body)
            .is_some()
    );

    // World51::to_local_with_detail(Detail::Body) matches core 21 joints and zeros 30 digits.
    let local_full = full_w.to_local();
    assert_eq!(local_full, full_w.to_local_with_detail(Detail::Full));
    let local_body = full_w.to_local_with_detail(Detail::Body);
    assert_eq!(local_body.root_pos, local_full.root_pos);
    for &idx in &BODY_PACKED_INDICES {
        assert_eq!(
            local_body.rotations[idx], local_full.rotations[idx],
            "to_local body mismatch at joint {idx}"
        );
    }
    for (i, &rot) in local_body.rotations.iter().enumerate() {
        if is_digit_index(i) {
            assert_eq!(rot, DQuat::IDENTITY);
        }
    }
}

#[test]
fn gesture_pose_detail_body_matches_arms_and_skips_digits() {
    let cues: Vec<Cue> =
        serde_json::from_str(r#"[{"at":0.0,"duration":1.2,"form":"beat","side":"right"}]"#)
            .unwrap();
    let plan = plan_scene(&cues, &[]).unwrap();

    let base = Pose51::from(&evaluate_gait(&GaitParams::default(), 0.7, 1.3, 0.0));
    let mut full_pose = base;
    let mut body_pose = base;

    let full_mask = apply(&mut full_pose, 0.5, &plan).unwrap();
    let mut full_explicit = base;
    let full_explicit_mask =
        apply_with_detail(&mut full_explicit, 0.5, &plan, Detail::Full).unwrap();
    assert_eq!(full_mask, full_explicit_mask);
    assert_eq!(full_pose, full_explicit);

    let body_mask = apply_with_detail(&mut body_pose, 0.5, &plan, Detail::Body).unwrap();
    let right_w = palm(Side::Right);
    assert_eq!(full_mask, ((1u64 << 18) - 1) << (right_w - 2));
    assert_eq!(body_mask, 0b111u64 << (right_w - 2));

    // All 21 body joints match bit-for-bit between Full and Body.
    for &idx in &BODY_PACKED_INDICES {
        assert_eq!(
            body_pose.rotations[idx], full_pose.rotations[idx],
            "gesture_pose body joint {idx} mismatch"
        );
    }
    // All 30 digit joints remain untouched (DQuat::IDENTITY) under Detail::Body,
    // while Full actually curled right-hand digits.
    let mut full_digits_changed = false;
    for i in 0..JOINTS {
        if is_digit_index(i) {
            assert_eq!(body_pose.rotations[i], DQuat::IDENTITY);
            if (full_pose.rotations[i].dot(DQuat::IDENTITY).abs() - 1.0).abs() > 1e-4 {
                full_digits_changed = true;
            }
        }
    }
    assert!(
        full_digits_changed,
        "expected Detail::Full to curl right digits"
    );

    // overlay_with_detail(Detail::Body) succeeds and leaves digits untouched across clip.
    let mut clip = vec![base; 30];
    overlay_with_detail(&mut clip, 1.2, &plan, Detail::Body).unwrap();
    for frame in &clip {
        for (i, &rot) in frame.rotations.iter().enumerate() {
            if is_digit_index(i) {
                assert_eq!(rot, DQuat::IDENTITY);
            }
        }
    }
}

#[test]
fn retarget_detail_body_matches_non_hand_joints_and_preserves_rest_wrist() {
    let target = TargetRig::canonical_t_pose();
    let opts_full = RetargetOptions::default();
    let opts_body = RetargetOptions {
        detail: Detail::Body,
        ..RetargetOptions::default()
    };

    // On a posed frame, all non-hand joints match Detail::Full bit-for-bit.
    let src = evaluate_gait(&GaitParams::default(), 1.1, 2.2, 0.15);
    let out_full = retarget_pose_with_options(&src, &target, &opts_full);
    let out_body = retarget_pose_with_options(&src, &target, &opts_body);
    assert_pose_unit_finite(&out_body, "retarget body");
    assert_eq!(out_body.root_pos, out_full.root_pos);
    for joint in JointId::ALL {
        if !matches!(joint, JointId::LeftHand | JointId::RightHand) {
            assert_eq!(
                out_body.rot(joint),
                out_full.rot(joint),
                "retarget non-hand joint {:?} diverged between Full and Body",
                joint
            );
        }
    }

    // On the rest pose, carrying the forearm rest delta yields neutral wrist rotation (no kink).
    let rest_body = retarget_pose_with_options(&Pose::default(), &target, &opts_body);
    assert!(
        rest_body.rot(JointId::LeftHand).dot(Quat::IDENTITY).abs() > 1.0 - 1e-5,
        "left hand should stay aligned with forearm at rest, got {:?}",
        rest_body.rot(JointId::LeftHand)
    );
    assert!(
        rest_body.rot(JointId::RightHand).dot(Quat::IDENTITY).abs() > 1.0 - 1e-5,
        "right hand should stay aligned with forearm at rest, got {:?}",
        rest_body.rot(JointId::RightHand)
    );

    // TargetRig::from_right_handed_positions reflects X -> -X cleanly.
    let lh_pos = RestRig::default().rest_positions();
    let mut rh_pos = lh_pos;
    for p in &mut rh_pos {
        p.x = -p.x;
    }
    let from_rh = TargetRig::from_right_handed_positions(rh_pos);
    for j in JointId::ALL {
        assert!((from_rh.rest_positions[j as usize] - lh_pos[j as usize]).length() < 1e-6);
    }
}

#[test]
fn pose_to_right_handed_involution_and_handedness_invariants() {
    let mut p = evaluate_gait(&GaitParams::default(), 0.95, 2.4, 0.35);
    p.root_pos = Vec3::new(0.42, 0.88, -1.15);

    let rh = p.to_right_handed();
    assert_pose_unit_finite(&rh, "to_right_handed");

    // Root X negated, Y/Z preserved.
    assert_eq!(rh.root_pos, Vec3::new(-0.42, 0.88, -1.15));

    // Exact involution: reflecting twice recovers original pose.
    let rt = rh.to_right_handed();
    assert_pose_unit_finite(&rt, "round_trip");
    assert!((rt.root_pos - p.root_pos).length() < 1e-6);
    for j in JointId::ALL {
        let dot = rt.rot(j).dot(p.rot(j)).abs();
        assert!(dot > 1.0 - 1e-6, "involution failed at {:?}: dot={dot}", j);
    }

    // Verify S = diag(-1, 1, 1) similarity transform R' = S R S on every joint.
    let test_v = Vec3::new(0.3, -0.7, 0.65);
    let s_vec = |v: Vec3| Vec3::new(-v.x, v.y, v.z);
    for j in JointId::ALL {
        let lhs = rh.rot(j) * s_vec(test_v);
        let rhs = s_vec(p.rot(j) * test_v);
        assert!(
            (lhs - rhs).length() < 1e-5,
            "S R S conjugation failed at {:?}: lhs={lhs:?}, rhs={rhs:?}",
            j
        );
    }

    // Fuzz NaN, Inf, zero, subnormal, and huge finite inputs -> always finite & unit.
    let mut dirty = Pose {
        root_pos: Vec3::new(f32::NAN, f32::INFINITY, -f32::INFINITY),
        ..Pose::default()
    };
    dirty.rotations[0] = Quat::NAN;
    dirty.rotations[1] = Quat::from_xyzw(0.0, 0.0, 0.0, 0.0);
    dirty.rotations[2] = Quat::from_xyzw(3.0e30, -4.0e30, 0.0, 0.0);
    dirty.rotations[3] = Quat::from_xyzw(0.0, 0.0, 1.0e-40, 1.0e-40);
    dirty.rotations[4] = Quat::from_xyzw(f32::INFINITY, 1.0, 0.0, 1.0);
    let clean = dirty.to_right_handed();
    assert_pose_unit_finite(&clean, "dirty to_right_handed");
    assert_eq!(clean.root_pos, Vec3::new(0.0, DEFAULT_HIPS_Y_M, 0.0));
}

#[derive(Clone, Copy)]
struct PairKey(f32, f32);

impl SteadyKey for PairKey {
    fn steady_key(&self) -> [u32; DEFAULT_KEY_WORDS] {
        let mut p = KeyPacker::new();
        p.push_f32(self.0).push_f32(self.1);
        p.finish()
    }
}

#[test]
fn held_canonical_zero_nan_invalidation_and_quantization() {
    // -0.0 and +0.0 canonicalize identically.
    assert_eq!(canon_f32_bits(0.0), 0);
    assert_eq!(canon_f32_bits(-0.0), 0);
    assert_eq!(canon_f32_bits(0.0), canon_f32_bits(-0.0));

    // Different NaN bit payloads all canonicalize to 0x7fc0_0000.
    let nan_a = f32::from_bits(0x7fc0_0001);
    let nan_b = f32::from_bits(0x7fff_1234);
    let nan_neg = f32::from_bits(0xffc0_abcd);
    assert_eq!(canon_f32_bits(f32::NAN), 0x7fc0_0000);
    assert_eq!(canon_f32_bits(nan_a), 0x7fc0_0000);
    assert_eq!(canon_f32_bits(nan_b), 0x7fc0_0000);
    assert_eq!(canon_f32_bits(nan_neg), 0x7fc0_0000);

    // Quantization groups nearby jitter and falls back cleanly on non-finite / non-positive steps.
    assert_eq!(
        quantize_f32_bits(1.001, 0.01),
        quantize_f32_bits(0.999, 0.01)
    );
    assert_eq!(quantize_f32_bits(-0.001, 0.01), 0);
    assert_eq!(quantize_f32_bits(f32::NAN, 0.01), 0x7fc0_0000);
    assert_eq!(quantize_f32_bits(1.25, 0.0), canon_f32_bits(1.25));

    // SteadyKey hit/miss, -0.0 == +0.0, NaN stability, and invalidate().
    let mut cell: Held<u32> = Held::new();
    assert!(!cell.is_populated());
    assert_eq!(*cell.get_or_compute(&PairKey(0.0, 1.0), |_| 10), 10);
    assert!(cell.is_populated());
    assert_eq!((cell.hits(), cell.misses()), (0, 1));

    // -0.0 hits +0.0 entry.
    assert_eq!(*cell.get_or_compute(&PairKey(-0.0, 1.0), |_| 99), 10);
    assert_eq!((cell.hits(), cell.misses()), (1, 1));

    // Different NaN payloads hit the same cached entry without thrashing.
    assert_eq!(*cell.get_or_compute(&PairKey(nan_a, 2.0), |_| 20), 20);
    assert_eq!((cell.hits(), cell.misses()), (1, 2));
    assert_eq!(*cell.get_or_compute(&PairKey(nan_b, 2.0), |_| 88), 20);
    assert_eq!(*cell.get_or_compute(&PairKey(nan_neg, 2.0), |_| 77), 20);
    assert_eq!((cell.hits(), cell.misses()), (3, 2));

    // Invalidation forces recompute on identical key.
    cell.invalidate();
    assert!(!cell.is_populated());
    assert_eq!(*cell.get_or_compute(&PairKey(nan_a, 2.0), |_| 30), 30);
    assert_eq!((cell.hits(), cell.misses()), (3, 3));
}

#[test]
fn held_evaluators_hit_steady_windows_invalidate_on_mutation_and_match_stateless_bit_for_bit() {
    // 1. Gait
    let mut gait_held: Held<GaitMemo> = Held::new();
    let gait_params = GaitParams::default();
    for i in 0..64 {
        let phase = (i as f32) * (TAU / 64.0);
        let a = evaluate_gait(&gait_params, phase, 2.35, 0.12);
        let b = evaluate_gait_held(&gait_params, phase, 2.35, 0.12, &mut gait_held);
        assert_eq!(a, b);
    }
    assert_eq!((gait_held.misses(), gait_held.hits()), (1, 63));
    let _ = evaluate_gait_held(&gait_params, 0.5, 2.36, 0.12, &mut gait_held);
    assert_eq!(gait_held.misses(), 2);

    // 2. Retarget (Full and Body)
    let mut retarget_held: Held<RetargetMemo, RETARGET_KEY_WORDS> = Held::new();
    let target = TargetRig::canonical_t_pose();
    let mut opts = RetargetOptions::default();
    for i in 0..64 {
        let src = evaluate_gait(&gait_params, (i as f32) * 0.1, 1.5, 0.0);
        let a = retarget_pose_with_options(&src, &target, &opts);
        let b = retarget_pose_held(&src, &target, &opts, &mut retarget_held);
        assert_eq!(a, b);
    }
    assert_eq!((retarget_held.misses(), retarget_held.hits()), (1, 63));
    opts.detail = Detail::Body;
    let src = evaluate_gait(&gait_params, 0.4, 1.5, 0.0);
    assert_eq!(
        retarget_pose_with_options(&src, &target, &opts),
        retarget_pose_held(&src, &target, &opts, &mut retarget_held)
    );
    assert_eq!(retarget_held.misses(), 2);

    // 3. Stairs
    let mut stair_held: Held<StairMemo> = Held::new();
    let mut stair_params = StairParams::default();
    for i in 0..64 {
        let phase = (i as f32) / 64.0;
        assert_eq!(
            sample_stair_phase(&stair_params, phase),
            sample_stair_phase_held(&stair_params, phase, &mut stair_held)
        );
    }
    assert_eq!((stair_held.misses(), stair_held.hits()), (1, 63));
    stair_params.rise_m = -0.176;
    let _ = sample_stair_phase_held(&stair_params, 0.25, &mut stair_held);
    assert_eq!(stair_held.misses(), 2);

    // 4. Jump
    let mut jump_held: Held<JumpMemo> = Held::new();
    let mut jump_params = JumpParams::default();
    for i in 0..64 {
        let t = -0.4 + (i as f32) * 0.02;
        assert_eq!(
            sample_jump(&jump_params, t),
            sample_jump_held(&jump_params, t, &mut jump_held)
        );
    }
    assert_eq!((jump_held.misses(), jump_held.hits()), (1, 63));
    jump_params.kind = JumpKind::Stride;
    let _ = sample_jump_held(&jump_params, 0.1, &mut jump_held);
    assert_eq!(jump_held.misses(), 2);

    // 5. Vault
    let mut vault_held: Held<VaultMemo> = Held::new();
    let mut vault_params = VaultParams::default();
    for i in 0..64 {
        let u = -0.2 + (i as f32) * 0.02;
        assert_eq!(
            sample_vault(&vault_params, u),
            sample_vault_held(&vault_params, u, &mut vault_held)
        );
    }
    assert_eq!((vault_held.misses(), vault_held.hits()), (1, 63));
    vault_params.style = VaultStyle::Seat;
    let _ = sample_vault_held(&vault_params, 0.5, &mut vault_held);
    assert_eq!(vault_held.misses(), 2);

    // 6. Recovery: Reversal & CrouchMove
    let mut rev_held: Held<ReversalMemo> = Held::new();
    for i in 0..64 {
        let u = (i as f32) / 63.0;
        assert_eq!(
            sample_reversal(2.4, 1.1, u),
            sample_reversal_held(2.4, 1.1, u, &mut rev_held)
        );
    }
    assert_eq!((rev_held.misses(), rev_held.hits()), (1, 63));
    let _ = sample_reversal_held(2.4, -1.1, 0.5, &mut rev_held);
    assert_eq!(rev_held.misses(), 2);

    let mut crouch_held: Held<CrouchMoveMemo> = Held::new();
    for i in 0..64 {
        let phase = (i as f32) / 64.0;
        assert_eq!(
            sample_crouch_move(0.75, phase),
            sample_crouch_move_held(0.75, phase, &mut crouch_held)
        );
    }
    assert_eq!((crouch_held.misses(), crouch_held.hits()), (1, 63));
    let _ = sample_crouch_move_held(0.5, 0.25, &mut crouch_held);
    assert_eq!(crouch_held.misses(), 2);
}

#[test]
fn solve_arm_ik_reach_accuracy_clavicle_bounds_and_c1_reach_sphere() {
    let rig = RestRig::default();
    assert!((PALM_GRIP_OFFSET_M - 0.072).abs() < 1e-6);
    assert!(palm_grip_offset_local(-1.0).x < 0.0);
    assert!(palm_grip_offset_local(1.0).x > 0.0);

    for side in [-1.0_f32, 1.0_f32] {
        let hand_joint = if side < 0.0 {
            JointId::LeftHand
        } else {
            JointId::RightHand
        };
        let shoulder_joint = if side < 0.0 {
            JointId::LeftShoulder
        } else {
            JointId::RightShoulder
        };

        // Reachable targets in front, overhead, and low waist.
        let targets = [
            Vec3::new(side * 0.16, 1.12, 0.34),
            Vec3::new(side * 0.14, 1.48, 0.24),
            Vec3::new(side * 0.22, 0.94, 0.22),
        ];

        for target_pos in targets {
            let mut pose = Pose::default();
            let (uc_pos, uc_rot) = upper_chest_world_frame(&pose);
            let solved = solve_arm_ik(
                &mut pose,
                uc_rot,
                uc_pos,
                ArmIkTarget {
                    side,
                    wrist_world: target_pos,
                    hand_world_rot: orient_yzx(-0.1, 0.0, side * 0.2),
                    elbow_pole_local: Vec3::new(side * 0.65, -0.55, -0.52),
                    weight: 1.0,
                },
            );
            assert_pose_unit_finite(&pose, "solve_arm_ik reachable");

            let (fk_pos, fk_rot) = forward_kinematics(&rig, &pose);
            // Returned solved position matches full FK exactly.
            assert!(
                (fk_pos[hand_joint as usize] - solved).length() < 1e-5,
                "solved wrist {solved:?} != FK {:?}",
                fk_pos[hand_joint as usize]
            );
            // Reaches interior target within 1 cm.
            let err = (fk_pos[hand_joint as usize] - target_pos).length();
            assert!(
                err < 0.01,
                "side={side} target={target_pos:?} wrist error={err:.5}"
            );
            // Hand orientation tracks requested world orientation.
            let target_hand_q = orient_yzx(-0.1, 0.0, side * 0.2);
            assert!(fk_rot[hand_joint as usize].dot(target_hand_q).abs() > 1.0 - 1e-4);

            // Clavicle rotation stays within documented scapulohumeral envelope.
            let clav_ang = pose.rot(shoulder_joint).angle_between(Quat::IDENTITY);
            assert!(clav_ang <= 0.36, "clavicle angle too large: {clav_ang}");
        }

        // Verify C1 smooth reach-sphere crossing (from interior 0.25m to over-extended 0.85m).
        let sample_at = |r: f32| -> Pose {
            let mut pose = Pose::default();
            let (uc_pos, uc_rot) = upper_chest_world_frame(&pose);
            let _ = solve_arm_ik(
                &mut pose,
                uc_rot,
                uc_pos,
                ArmIkTarget {
                    side,
                    wrist_world: Vec3::new(side * 0.14, 1.25, r),
                    hand_world_rot: Quat::IDENTITY,
                    elbow_pole_local: Vec3::new(side * 0.65, -0.55, -0.52),
                    weight: 1.0,
                },
            );
            pose
        };
        let eps = 1e-3_f32;
        for r0 in [0.30_f32, 0.40, 0.435, 0.46, 0.55, 0.70] {
            let pl = sample_at(r0 - eps);
            let pm = sample_at(r0);
            let pr = sample_at(r0 + eps);
            for j in 0..JointId::COUNT {
                let ql = pl.rotations[j];
                let qm = qtime_sign_continuity(ql, pm.rotations[j]);
                let qr = qtime_sign_continuity(qm, pr.rotations[j]);
                let dql = ql.conjugate() * qm;
                let dqr = qm.conjugate() * qr;
                let wl = Vec3::new(dql.x, dql.y, dql.z) * (2.0 / eps);
                let wr = Vec3::new(dqr.x, dqr.y, dqr.z) * (2.0 / eps);
                let jump = (wr - wl).length();
                assert!(
                    jump < 4.0,
                    "arm IK reach-sphere slope jump {jump:.3} at r={r0} joint {j}"
                );
            }
        }
    }

    // Weight = 0.0 leaves pose unchanged; weight = 0.5 interpolates smoothly.
    let mut base = evaluate_gait(&GaitParams::default(), 0.8, 1.4, 0.0);
    let orig = base;
    let (uc_pos, uc_rot) = upper_chest_world_frame(&base);
    let target_cfg = ArmIkTarget {
        side: 1.0,
        wrist_world: Vec3::new(0.20, 1.35, 0.35),
        hand_world_rot: Quat::from_rotation_x(FRAC_PI_4),
        elbow_pole_local: Vec3::new(0.6, -0.5, -0.5),
        weight: 0.0,
    };
    let _ = solve_arm_ik(&mut base, uc_rot, uc_pos, target_cfg);
    assert_eq!(base, orig);

    let mut half = orig;
    let _ = solve_arm_ik(
        &mut half,
        uc_rot,
        uc_pos,
        ArmIkTarget {
            weight: 0.5,
            ..target_cfg
        },
    );
    assert_pose_unit_finite(&half, "solve_arm_ik half weight");
}

#[test]
fn solve_arm_ik_fuzz_nan_inf_extreme_and_degenerate_inputs() {
    let extreme_targets = [
        Vec3::NAN,
        Vec3::splat(f32::INFINITY),
        Vec3::splat(f32::NEG_INFINITY),
        Vec3::splat(f32::MAX),
        Vec3::splat(-f32::MAX),
        Vec3::new(1e30, -1e30, 1e30),
        Vec3::new(1e-40, -1e-40, 0.0),
        Vec3::ZERO,
        Vec3::new(0.116, 1.281, 0.017), // right on top of shoulder socket
    ];
    let extreme_poles = [
        Vec3::ZERO,
        Vec3::NAN,
        Vec3::splat(f32::INFINITY),
        Vec3::splat(1e30),
        Vec3::Z,
    ];
    let extreme_quats = [
        Quat::NAN,
        Quat::from_xyzw(0.0, 0.0, 0.0, 0.0),
        Quat::from_xyzw(1e30, -1e30, 0.0, 1e30),
        Quat::from_rotation_y(PI),
    ];

    for (i, &w_pos) in extreme_targets.iter().enumerate() {
        let mut pose = Pose::default();
        let solved = solve_arm_ik(
            &mut pose,
            extreme_quats[i % extreme_quats.len()],
            if i == 0 {
                Vec3::NAN
            } else if i == 1 {
                Vec3::splat(1e30)
            } else {
                Vec3::new(0.0, 1.28, 0.017)
            },
            ArmIkTarget {
                side: if i % 2 == 0 { -1.0 } else { f32::NAN },
                wrist_world: w_pos,
                hand_world_rot: extreme_quats[(i + 1) % extreme_quats.len()],
                elbow_pole_local: extreme_poles[i % extreme_poles.len()],
                weight: if i == 2 { f32::NAN } else { 1.0 },
            },
        );
        assert!(
            solved.is_finite(),
            "case {i}: non-finite solved wrist {solved:?}"
        );
        assert_pose_unit_finite(&pose, "solve_arm_ik fuzz");
    }
}

#[test]
fn retarget_held_lossless_key_never_collides_on_x_mirror_or_opposite_rotations() {
    let src = evaluate_gait(&GaitParams::default(), 0.85, 2.1, 0.2);
    let opts = RetargetOptions::default();
    let mut held: Held<RetargetMemo, RETARGET_KEY_WORDS> = Held::new();

    // (a) X-mirrored asymmetric rig: from_rest_positions(p) vs from_right_handed_positions(p).
    // Asymmetric rest pose ensures the two rigs produce genuinely distinct retargeted poses.
    let mut asym_pos = TargetRig::canonical_a_pose(0.45, false).rest_positions;
    asym_pos[JointId::LeftLowerArm as usize] += Vec3::new(-0.04, 0.06, 0.05);
    asym_pos[JointId::LeftHand as usize] += Vec3::new(-0.08, 0.11, 0.09);
    asym_pos[JointId::RightLowerArm as usize] += Vec3::new(0.02, -0.05, -0.03);
    asym_pos[JointId::RightHand as usize] += Vec3::new(0.05, -0.09, -0.04);

    let rig_lh = TargetRig::from_rest_positions(asym_pos);
    let rig_rh = TargetRig::from_right_handed_positions(asym_pos);
    let expected_lh = retarget_pose(&src, &rig_lh);
    let expected_rh = retarget_pose(&src, &rig_rh);
    assert_ne!(
        expected_lh, expected_rh,
        "asymmetric rig and X-mirror should retarget differently"
    );

    assert_eq!(
        retarget_pose_held(&src, &rig_lh, &opts, &mut held),
        expected_lh
    );
    assert_eq!((held.misses(), held.hits()), (1, 0));
    assert_eq!(
        retarget_pose_held(&src, &rig_rh, &opts, &mut held),
        expected_rh
    );
    assert_eq!((held.misses(), held.hits()), (2, 0));
    assert_eq!(
        retarget_pose_held(&src, &rig_rh, &opts, &mut held),
        expected_rh
    );
    assert_eq!((held.misses(), held.hits()), (2, 1));
    assert_eq!(
        retarget_pose_held(&src, &rig_lh, &opts, &mut held),
        expected_lh
    );
    assert_eq!((held.misses(), held.hits()), (3, 1));

    // (b) Paired +/-90 deg forearm rest rotations (previously collided under odd FNV-1a folding).
    let mut rots_a = [Quat::IDENTITY; JointId::COUNT];
    rots_a[JointId::LeftLowerArm as usize] = Quat::from_rotation_x(FRAC_PI_2);
    rots_a[JointId::RightLowerArm as usize] = Quat::from_rotation_x(-FRAC_PI_2);

    let mut rots_b = [Quat::IDENTITY; JointId::COUNT];
    rots_b[JointId::LeftLowerArm as usize] = Quat::from_rotation_x(-FRAC_PI_2);
    rots_b[JointId::RightLowerArm as usize] = Quat::from_rotation_x(FRAC_PI_2);

    let rig_rot_a = TargetRig::canonical_t_pose().with_rest_rotations(rots_a);
    let rig_rot_b = TargetRig::canonical_t_pose().with_rest_rotations(rots_b);
    let expected_a = retarget_pose(&src, &rig_rot_a);
    let expected_b = retarget_pose(&src, &rig_rot_b);
    assert_ne!(
        expected_a, expected_b,
        "paired +/-90 deg forearm rest rotations should retarget differently"
    );

    assert_eq!(
        retarget_pose_held(&src, &rig_rot_a, &opts, &mut held),
        expected_a
    );
    assert_eq!((held.misses(), held.hits()), (4, 1));
    assert_eq!(
        retarget_pose_held(&src, &rig_rot_b, &opts, &mut held),
        expected_b
    );
    assert_eq!((held.misses(), held.hits()), (5, 1));
    assert_eq!(
        retarget_pose_held(&src, &rig_rot_a, &opts, &mut held),
        expected_a
    );
    assert_eq!((held.misses(), held.hits()), (6, 1));

    // (c) KeyPacker disallows silent lossy overflow by panicking past WORDS.
    let overflow = catch_unwind(|| {
        let mut p = KeyPacker::<2>::new();
        p.push_u32(1).push_u32(2).push_u32(3);
    });
    assert!(
        overflow.is_err(),
        "KeyPacker must panic on overflow instead of silently folding"
    );
}

#[test]
fn held_get_or_compute_is_panic_safe() {
    let mut cell: Held<u32> = Held::new();
    assert_eq!(*cell.get_or_compute(&PairKey(1.0, 2.0), |_| 10), 10);
    assert_eq!((cell.misses(), cell.hits()), (1, 0));

    let panicked = catch_unwind(AssertUnwindSafe(|| {
        let _ = cell.get_or_compute(&PairKey(3.0, 4.0), |_| panic!("intentional compute panic"));
    }));
    assert!(panicked.is_err());

    // Previous valid key/value must remain intact and NOT be rebound to the panicked key.
    assert_eq!(*cell.get_or_compute(&PairKey(1.0, 2.0), |_| 999), 10);
    assert_eq!((cell.misses(), cell.hits()), (1, 1));

    // Querying the key that panicked must miss and compute its own value instead of returning 10.
    assert_eq!(*cell.get_or_compute(&PairKey(3.0, 4.0), |_| 20), 20);
    assert_eq!((cell.misses(), cell.hits()), (2, 1));
}

#[test]
fn solve_arm_ik_coincident_and_near_socket_targets_enforce_min_reach() {
    let rig = RestRig::default();

    for side in [-1.0_f32, 1.0_f32] {
        let (upper, lower, hand) = if side < 0.0 {
            (
                JointId::LeftUpperArm,
                JointId::LeftLowerArm,
                JointId::LeftHand,
            )
        } else {
            (
                JointId::RightUpperArm,
                JointId::RightLowerArm,
                JointId::RightHand,
            )
        };
        let upper_len = rig.offset(lower).length();
        let lower_len = rig.offset(hand).length();
        let min_reach = (upper_len - lower_len).abs() + 0.035;

        // First find the exact clavicle-coupled shoulder socket position for a target near the socket.
        let probe_pose = Pose::default();
        let (uc_pos, uc_rot) = upper_chest_world_frame(&probe_pose);
        let (rest_fk, _) = forward_kinematics(&rig, &probe_pose);
        let mut socket_pos = rest_fk[upper as usize];
        for _ in 0..4 {
            let mut tmp = Pose::default();
            let _ = solve_arm_ik(
                &mut tmp,
                uc_rot,
                uc_pos,
                ArmIkTarget {
                    side,
                    wrist_world: socket_pos,
                    hand_world_rot: Quat::IDENTITY,
                    elbow_pole_local: Vec3::new(side * 0.65, -0.55, -0.52),
                    weight: 1.0,
                },
            );
            let (fk_pos, _) = forward_kinematics(&rig, &tmp);
            socket_pos = fk_pos[upper as usize];
        }

        // Exact coincident target (0 m) and sub-1e-4 m offsets must all enforce min_reach cleanly
        // along the deterministic unit fallback without popping.
        let mut prev_solved: Option<Vec3> = None;
        for offset in [
            Vec3::ZERO,
            Vec3::new(side * 1e-6, 0.0, 0.0),
            Vec3::new(side * 5e-5, 2e-5, -1e-5),
            Vec3::new(0.0, -8e-5, 0.0),
        ] {
            let mut pose = Pose::default();
            let solved = solve_arm_ik(
                &mut pose,
                uc_rot,
                uc_pos,
                ArmIkTarget {
                    side,
                    wrist_world: socket_pos + offset,
                    hand_world_rot: Quat::IDENTITY,
                    elbow_pole_local: Vec3::new(side * 0.65, -0.55, -0.52),
                    weight: 1.0,
                },
            );
            assert_pose_unit_finite(&pose, "solve_arm_ik coincident");

            let (fk_pos, _) = forward_kinematics(&rig, &pose);
            let actual_socket = fk_pos[upper as usize];
            let actual_hand = fk_pos[hand as usize];
            assert!(
                (actual_hand - solved).length() < 1e-5,
                "solved wrist {solved:?} != FK {actual_hand:?}"
            );

            let span = (actual_hand - actual_socket).length();
            assert!(
                span >= min_reach - 1e-4,
                "side={side} offset={offset:?}: wrist-to-socket span {span:.5} < min_reach {min_reach:.5}"
            );

            if let Some(prev) = prev_solved {
                assert!(
                    (solved - prev).length() < 1e-3,
                    "side={side} offset={offset:?}: coincident fallback popped by {:.5} m",
                    (solved - prev).length()
                );
            }
            prev_solved = Some(solved);
        }
    }
}
