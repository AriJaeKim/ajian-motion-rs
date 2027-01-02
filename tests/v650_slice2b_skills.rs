//! Integration & property verification matrix for v6.5.0 Slice 2B analytical skills:
//! `seating`, `interact`, `ladder`, and `terrain`.

use ajian_motion::compose::Side;
use ajian_motion::gait::{GaitParams, evaluate_gait};
use ajian_motion::rig::{DEFAULT_ANKLE_HEIGHT_M, RestRig, forward_kinematics};
use ajian_motion::skills::kin::{palm_grip_offset_local, qtime_sign_continuity};
use ajian_motion::{
    DEFAULT_HIPS_Y_M, DoorAction, DoorMemo, DoorOpenParams, Held, JointId, LadderCoordination,
    LadderMemo, LadderParams, PickupMemo, PickupParams, Pose, ReachOffset, SeatedArmPose,
    SeatingMemo, SeatingParams, SeatingPhase, SeatingState, SlopeAdaptParams, SlopeMemo,
    adapt_pose_to_terrain, adapt_pose_to_terrain_held, blend_seating_with_gait, sample_door_open,
    sample_door_open_held, sample_ladder_climb, sample_ladder_climb_held, sample_pickup_reach,
    sample_pickup_reach_held, sample_seated_idle, sample_seated_idle_held, sample_seating_held,
    sample_sit_down, sample_sit_down_held, sample_slope_gait, sample_stand_up,
    sample_stand_up_held,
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

fn fk_palm_world(pose: &Pose, side: Side) -> Vec3 {
    let rig = RestRig::default();
    let (wp, wr) = forward_kinematics(&rig, pose);
    let hand = match side {
        Side::Left => JointId::LeftHand,
        Side::Right => JointId::RightHand,
    };
    wp[hand as usize] + wr[hand as usize] * palm_grip_offset_local(side.sign())
}

// ---------------------------------------------------------------------------
// T01-T03: Seating
// ---------------------------------------------------------------------------

#[test]
fn seating_sit_idle_stand_exact_join_and_c1_continuity() {
    let p = SeatingParams::default();
    let sit_end = sample_sit_down(&p, 1.0);
    let idle_start = sample_seated_idle(&p, 0.0);
    let stand_start = sample_stand_up(&p, 0.0);

    assert_pose_valid(&sit_end.pose, "sit_end");
    assert_pose_valid(&idle_start.pose, "idle_start");
    assert_pose_valid(&stand_start.pose, "stand_start");

    assert_eq!(max_pose_delta(&sit_end.pose, &idle_start.pose), (0.0, 0.0));
    assert_eq!(
        max_pose_delta(&idle_start.pose, &stand_start.pose),
        (0.0, 0.0)
    );
    assert_eq!(sit_end.pose, idle_start.pose);
    assert_eq!(idle_start.pose, stand_start.pose);

    let eps = 1e-3;
    for &u in &[0.0, 0.25, 0.5, 0.75, 1.0] {
        assert_c1_continuous(
            |x| sample_sit_down(&p, x).pose,
            u,
            eps,
            0.20,
            0.75,
            "sit_down",
        );
        assert_c1_continuous(
            |x| sample_stand_up(&p, x).pose,
            u,
            eps,
            0.20,
            0.75,
            "stand_up",
        );
    }

    // Handoff 1: sit_down(1 - eps) -> seated_idle(0) -> seated_idle(eps)
    assert_c1_continuous(
        |x| {
            if x <= 0.0 {
                sample_sit_down(&p, 1.0 + x).pose
            } else {
                sample_seated_idle(&p, x).pose
            }
        },
        0.0,
        eps,
        0.20,
        0.75,
        "sit_down->seated_idle handoff",
    );

    // Handoff 2: seated_idle(T_idle - eps) -> seated_idle(T_idle) -> stand_up(eps)
    let t_idle = 2.0 / p.breath_rate_hz;
    assert_c1_continuous(
        |x| {
            if x <= 0.0 {
                sample_seated_idle(&p, t_idle + x).pose
            } else {
                sample_stand_up(&p, x).pose
            }
        },
        0.0,
        eps,
        0.20,
        0.75,
        "seated_idle->stand_up handoff",
    );
}

#[test]
fn seating_heights_arm_poses_and_fk_floor_grounding() {
    let rig = RestRig::default();
    let heights = [0.24_f32, 0.36, 0.46, 0.62, 0.78];
    let leans = [-0.35_f32, 0.0, 0.50];
    let arm_poses = [
        SeatedArmPose::Lap,
        SeatedArmPose::Armrest {
            height_above_seat_m: 0.22,
            half_span_m: 0.26,
        },
        SeatedArmPose::Knees,
    ];

    for &arm_pose in &arm_poses {
        for &lean in &leans {
            let mut prev_hip_y = f32::NEG_INFINITY;
            for &seat_h in &heights {
                let p = SeatingParams {
                    seat_height_m: seat_h,
                    torso_lean_rad: lean,
                    arm_pose,
                    ..SeatingParams::default()
                };

                let settled = sample_sit_down(&p, 1.0);
                assert_pose_valid(&settled.pose, "seated_sweep");
                assert!(
                    settled.hip_height_m > prev_hip_y,
                    "hip_height_m not monotonic at seat_h={seat_h}: {} <= {prev_hip_y}",
                    settled.hip_height_m
                );
                prev_hip_y = settled.hip_height_m;

                // Verify floor grounding across sit_down, idle, and stand_up, plus zero
                // horizontal foot slide during u in [0.40, 1.0].
                let (wp_ref, _) = forward_kinematics(&rig, &sample_sit_down(&p, 0.40).pose);
                let ref_lf_xz = (
                    wp_ref[JointId::LeftFoot as usize].x,
                    wp_ref[JointId::LeftFoot as usize].z,
                );
                let ref_rf_xz = (
                    wp_ref[JointId::RightFoot as usize].x,
                    wp_ref[JointId::RightFoot as usize].z,
                );

                for step in 0..=10 {
                    let u = step as f32 * 0.1;
                    for sample in [sample_sit_down(&p, u), sample_stand_up(&p, u)] {
                        assert_pose_valid(&sample.pose, "seating_fk");
                        let (wp, _) = forward_kinematics(&rig, &sample.pose);
                        for j in [
                            JointId::LeftFoot,
                            JointId::RightFoot,
                            JointId::LeftToe,
                            JointId::RightToe,
                        ] {
                            assert!(
                                wp[j as usize].y >= p.floor_y_m - 0.002,
                                "floor penetration at {:?}: y={} < {}",
                                j,
                                wp[j as usize].y,
                                p.floor_y_m - 0.002
                            );
                        }
                    }

                    if u >= 0.40 {
                        let (wp, _) = forward_kinematics(&rig, &sample_sit_down(&p, u).pose);
                        let lf_drift = ((wp[JointId::LeftFoot as usize].x - ref_lf_xz.0).powi(2)
                            + (wp[JointId::LeftFoot as usize].z - ref_lf_xz.1).powi(2))
                        .sqrt();
                        let rf_drift = ((wp[JointId::RightFoot as usize].x - ref_rf_xz.0).powi(2)
                            + (wp[JointId::RightFoot as usize].z - ref_rf_xz.1).powi(2))
                        .sqrt();
                        assert!(
                            lf_drift <= 2e-3 && rf_drift <= 2e-3,
                            "seated foot slide at seat_h={seat_h} u={u}: L={lf_drift} R={rf_drift}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn seating_gait_blend_in_and_out_zero_pop() {
    let p = SeatingParams::default();
    let gait_pose = evaluate_gait(&GaitParams::default(), 1.1, 1.4, 0.15);

    let sit_start = sample_sit_down(&p, 0.0);
    assert_eq!(sit_start.gait_blend_weight, 0.0);
    let blended_start = blend_seating_with_gait(&gait_pose, &sit_start);
    let (dp, da) = max_pose_delta(&blended_start, &gait_pose);
    assert!(dp < 1e-6 && da < 1e-6, "start blend mismatch: {dp}, {da}");

    let sit_end = sample_sit_down(&p, 1.0);
    assert_eq!(sit_end.gait_blend_weight, 1.0);
    let blended_end = blend_seating_with_gait(&gait_pose, &sit_end);
    let (dp_e, da_e) = max_pose_delta(&blended_end, &sit_end.pose);
    assert!(
        dp_e < 1e-6 && da_e < 1e-6,
        "end blend mismatch: {dp_e}, {da_e}"
    );

    let stand_end = sample_stand_up(&p, 1.0);
    assert_eq!(stand_end.gait_blend_weight, 0.0);
    let blended_stand = blend_seating_with_gait(&gait_pose, &stand_end);
    let (dp_s, da_s) = max_pose_delta(&blended_stand, &gait_pose);
    assert!(
        dp_s < 1e-6 && da_s < 1e-6,
        "stand end blend mismatch: {dp_s}, {da_s}"
    );
}

#[test]
fn seating_state_machine_full_cycle_and_interrupt() {
    let p = SeatingParams::default();
    let mut held: Held<SeatingMemo> = Held::new();
    let mut state = SeatingState::new(1.0, 0.8);

    // Step through full sit_down -> seated_idle.
    for _ in 0..75 {
        let sample = state.step(&p, 0.02, &mut held);
        assert_pose_valid(&sample.pose, "seating_state_sit");
    }
    assert!(matches!(state.phase, SeatingPhase::SeatedIdle { .. }));
    assert!(!state.is_standing_complete());

    // Begin stand_up and run to completion.
    state.begin_stand();
    assert!(matches!(state.phase, SeatingPhase::StandUp { .. }));
    for _ in 0..50 {
        let sample = state.step(&p, 0.02, &mut held);
        assert_pose_valid(&sample.pose, "seating_state_stand");
    }
    assert!(state.is_standing_complete());

    // Restart sit_down cleanly and verify steady memoization (only 1 miss across entire run).
    state.begin_sit();
    assert!(matches!(state.phase, SeatingPhase::SitDown { u } if u <= 1e-5));
    assert_eq!(held.misses(), 1);
}

// ---------------------------------------------------------------------------
// T04-T05: Interact (Door Open & Pickup Reach)
// ---------------------------------------------------------------------------

#[test]
fn door_open_pull_push_left_right_ik_accuracy_and_c1() {
    let rig = RestRig::default();

    for side in [Side::Left, Side::Right] {
        for action in [DoorAction::Pull, DoorAction::Push] {
            let p = DoorOpenParams {
                hand: side,
                handle_offset_m: ReachOffset::from_ground(side.sign() * 0.18, 1.00, 0.52),
                action,
                swing_arc_m: 0.22,
                latch_twist_rad: 0.48,
            };

            let (wp0, _) = forward_kinematics(&rig, &sample_door_open(&p, 0.0).pose);
            let ref_lf = (
                wp0[JointId::LeftFoot as usize].x,
                wp0[JointId::LeftFoot as usize].z,
            );
            let ref_rf = (
                wp0[JointId::RightFoot as usize].x,
                wp0[JointId::RightFoot as usize].z,
            );

            for step in 0..=20 {
                let u = step as f32 * 0.05;
                let s = sample_door_open(&p, u);
                assert_pose_valid(&s.pose, "door_open");

                let (wp, _) = forward_kinematics(&rig, &s.pose);
                let lf_drift = ((wp[JointId::LeftFoot as usize].x - ref_lf.0).powi(2)
                    + (wp[JointId::LeftFoot as usize].z - ref_lf.1).powi(2))
                .sqrt();
                let rf_drift = ((wp[JointId::RightFoot as usize].x - ref_rf.0).powi(2)
                    + (wp[JointId::RightFoot as usize].z - ref_rf.1).powi(2))
                .sqrt();
                assert!(
                    lf_drift <= 1e-4 && rf_drift <= 1e-4,
                    "door_open ankle drift ({side:?}, {action:?}, u={u}): L={lf_drift} R={rf_drift}"
                );

                if (0.38..=0.68).contains(&u) {
                    assert!(s.hand_contact > 0.9, "expected hand_contact > 0.9 at u={u}");
                    let fk_palm = fk_palm_world(&s.pose, side);
                    let err_fk = (fk_palm - s.handle_target_pos).length();
                    let err_reported = (s.hand_world_pos - s.handle_target_pos).length();
                    assert!(
                        err_fk <= 0.025 && err_reported <= 0.025,
                        "door_open reach err ({side:?}, {action:?}, u={u}): fk={err_fk:.4} rep={err_reported:.4}"
                    );
                }
            }

            // Pull shifts pelvis -Z during swing; Push shifts pelvis +Z.
            let mid_swing = sample_door_open(&p, 0.65);
            match action {
                DoorAction::Pull => assert!(
                    mid_swing.pose.root_pos.z < -0.01,
                    "Pull should shift pelvis -Z, got {}",
                    mid_swing.pose.root_pos.z
                ),
                DoorAction::Push => assert!(
                    mid_swing.pose.root_pos.z > 0.03,
                    "Push should shift pelvis +Z, got {}",
                    mid_swing.pose.root_pos.z
                ),
            }

            for &u in &[0.0, 0.30, 0.50, 0.75, 1.0] {
                assert_c1_continuous(
                    |x| sample_door_open(&p, x).pose,
                    u,
                    1e-3,
                    0.25,
                    0.90,
                    "door_open_c1",
                );
            }
        }
    }
}

#[test]
fn pickup_reach_floor_squat_table_stoop_and_shelf_continuum() {
    let rig = RestRig::default();

    // 1. Low floor object: deep squat, outward knee splay, accurate palm reach.
    let low_p = PickupParams {
        hand: Side::Right,
        object_offset_m: ReachOffset::from_ground(0.12, 0.06, 0.38),
        two_handed: false,
        carry_at_end: false,
    };
    let low_s = sample_pickup_reach(&low_p, 0.5);
    assert_pose_valid(&low_s.pose, "pickup_low");
    assert!(
        low_s.squat_depth_m > 0.24,
        "expected deep squat > 0.24, got {}",
        low_s.squat_depth_m
    );
    let (wp_low, _) = forward_kinematics(&rig, &low_s.pose);
    assert!(
        wp_low[JointId::LeftLowerLeg as usize].x.abs()
            > wp_low[JointId::LeftUpperLeg as usize].x.abs()
            && wp_low[JointId::RightLowerLeg as usize].x.abs()
                > wp_low[JointId::RightUpperLeg as usize].x.abs(),
        "expected outward knee splay during floor squat"
    );
    let low_palm_err = (fk_palm_world(&low_s.pose, Side::Right) - low_s.object_target_pos).length();
    assert!(
        low_palm_err <= 0.03,
        "floor pickup palm error {low_palm_err:.4} > 0.03"
    );

    // 2. Table height object: shallow squat, positive trunk pitch, accurate reach.
    let table_p = PickupParams {
        hand: Side::Right,
        object_offset_m: ReachOffset::from_ground(0.15, 0.85, 0.46),
        two_handed: false,
        carry_at_end: false,
    };
    let table_s = sample_pickup_reach(&table_p, 0.5);
    assert_pose_valid(&table_s.pose, "pickup_table");
    assert!(
        table_s.squat_depth_m < 0.08,
        "table squat_depth_m {} >= 0.08",
        table_s.squat_depth_m
    );
    assert!(
        table_s.trunk_pitch_rad > 0.0,
        "expected positive trunk pitch on table stoop, got {}",
        table_s.trunk_pitch_rad
    );
    let table_err =
        (fk_palm_world(&table_s.pose, Side::Right) - table_s.object_target_pos).length();
    assert!(
        table_err <= 0.03,
        "table pickup palm error {table_err:.4} > 0.03"
    );

    // 3. High shelf: heel rise without floor penetration.
    let shelf_p = PickupParams {
        hand: Side::Right,
        object_offset_m: ReachOffset::from_ground(0.10, 1.68, 0.42),
        two_handed: false,
        carry_at_end: false,
    };
    let shelf_s = sample_pickup_reach(&shelf_p, 0.5);
    assert_pose_valid(&shelf_s.pose, "pickup_shelf");
    let (wp_shelf, _) = forward_kinematics(&rig, &shelf_s.pose);
    assert!(
        wp_shelf[JointId::LeftFoot as usize].y > DEFAULT_ANKLE_HEIGHT_M + 0.015
            && wp_shelf[JointId::RightFoot as usize].y > DEFAULT_ANKLE_HEIGHT_M + 0.015,
        "expected heel rise > {} on high shelf, got L={} R={}",
        DEFAULT_ANKLE_HEIGHT_M + 0.015,
        wp_shelf[JointId::LeftFoot as usize].y,
        wp_shelf[JointId::RightFoot as usize].y
    );
    assert!(
        wp_shelf[JointId::LeftToe as usize].y >= -0.002
            && wp_shelf[JointId::RightToe as usize].y >= -0.002,
        "toe penetrated floor during shelf heel rise"
    );
    let shelf_err =
        (fk_palm_world(&shelf_s.pose, Side::Right) - shelf_s.object_target_pos).length();
    assert!(
        shelf_err <= 0.03,
        "shelf pickup palm error {shelf_err:.4} > 0.03"
    );

    // 4. Two-handed bilateral pickup places both palms symmetrically within <= 0.03 m.
    let two_p = PickupParams {
        hand: Side::Right,
        object_offset_m: ReachOffset::from_ground(0.0, 0.10, 0.38),
        two_handed: true,
        carry_at_end: false,
    };
    let two_s = sample_pickup_reach(&two_p, 0.5);
    assert_pose_valid(&two_s.pose, "pickup_two_handed");
    let l_target = two_s.object_target_pos - Vec3::X * 0.105;
    let r_target = two_s.object_target_pos + Vec3::X * 0.105;
    let l_err = (fk_palm_world(&two_s.pose, Side::Left) - l_target).length();
    let r_err = (fk_palm_world(&two_s.pose, Side::Right) - r_target).length();
    assert!(
        l_err <= 0.03 && r_err <= 0.03,
        "two-handed palm err: L={l_err:.4}, R={r_err:.4}"
    );
}

#[test]
fn pickup_reach_carry_at_end_and_reach_offset_helpers() {
    let from_hips = ReachOffset::from_hips_delta(Vec3::new(0.1, -0.06, 0.42));
    assert!((from_hips.y - (DEFAULT_HIPS_Y_M - 0.06)).abs() < 1e-6);

    let p = PickupParams {
        hand: Side::Left,
        object_offset_m: ReachOffset::from_ground(-0.12, 0.78, 0.44),
        two_handed: false,
        carry_at_end: true,
    };
    let end = sample_pickup_reach(&p, 1.0);
    assert_pose_valid(&end.pose, "pickup_carry_end");
    assert_eq!(end.grasp_weight, 1.0);
    let carry_target = Vec3::new(-0.10, 0.96, 0.24);
    assert!(
        (end.hand_world_pos - carry_target).length() <= 0.03,
        "carry end palm pos {:?} too far from {carry_target:?}",
        end.hand_world_pos
    );

    for &u in &[0.0, 0.25, 0.5, 0.75, 1.0] {
        assert_c1_continuous(
            |x| sample_pickup_reach(&p, x).pose,
            u,
            1e-3,
            0.35,
            1.10,
            "pickup_carry_c1",
        );
    }
}

// ---------------------------------------------------------------------------
// T06: Ladder Climb
// ---------------------------------------------------------------------------

#[test]
fn ladder_climb_four_limb_periodicity_c1_and_zero_world_rung_slip() {
    let rig = RestRig::default();

    for &rung_spacing in &[0.22_f32, 0.30, 0.40] {
        for &speed in &[-0.8_f32, 0.0, 0.8] {
            let p = LadderParams {
                rung_spacing_m: rung_spacing,
                climb_speed_mps: speed,
                ..LadderParams::default()
            };

            let s0 = sample_ladder_climb(&p, 0.0);
            let s1 = sample_ladder_climb(&p, 1.0);
            let (dp, da) = max_pose_delta(&s0.pose, &s1.pose);
            assert!(
                dp < 1e-5 && da < 1e-5,
                "ladder wrap discontinuity (S={rung_spacing}, v={speed}): dp={dp}, da={da}"
            );

            assert_c1_continuous(
                |x| sample_ladder_climb(&p, x).pose,
                0.0,
                1e-3,
                0.25,
                0.90,
                "ladder_wrap_c1",
            );

            // Track world-space stance positions (FK_pos + cycle_displacement_m) across a
            // contiguous stance interval for LeftFoot and RightHand to verify <= 0.002 m slip.
            let mut lf_anchor: Option<Vec3> = None;
            let mut rh_anchor: Option<Vec3> = None;

            for i in 0..100 {
                let phase = i as f32 / 100.0;
                let sample = sample_ladder_climb(&p, phase);
                assert_pose_valid(&sample.pose, "ladder_sweep");

                let support_count = [
                    sample.left_foot_contact,
                    sample.right_foot_contact,
                    sample.left_hand_contact,
                    sample.right_hand_contact,
                ]
                .iter()
                .filter(|&&c| c >= 0.5)
                .count();
                assert!(
                    support_count >= 2,
                    "fewer than 2 limbs in support ({support_count}) at phase={phase}"
                );

                let (wp, _) = forward_kinematics(&rig, &sample.pose);

                // LeftFoot stance contiguous span is phase in [0.0, 0.55].
                if phase <= 0.54 && sample.left_foot_contact > 0.99 {
                    let world_lf = wp[JointId::LeftFoot as usize] + sample.cycle_displacement_m;
                    if let Some(a) = lf_anchor {
                        let slip = (world_lf - a).length();
                        assert!(
                            slip <= 0.002,
                            "LeftFoot rung slip {slip:.5} m > 0.002 (S={rung_spacing}, v={speed}, phase={phase})"
                        );
                    } else {
                        lf_anchor = Some(world_lf);
                    }
                }

                // RightHand (offset 0.04) stance contiguous span is phase in [0.0, 0.50].
                if phase <= 0.50 && sample.right_hand_contact > 0.99 {
                    let world_rh =
                        fk_palm_world(&sample.pose, Side::Right) + sample.cycle_displacement_m;
                    if let Some(a) = rh_anchor {
                        let slip = (world_rh - a).length();
                        assert!(
                            slip <= 0.002,
                            "RightHand rung slip {slip:.5} m > 0.002 (S={rung_spacing}, v={speed}, phase={phase})"
                        );
                    } else {
                        rh_anchor = Some(world_rh);
                    }
                }
            }
        }
    }
}

#[test]
fn ladder_climb_lateral_and_tilted_ladders() {
    let p = LadderParams {
        coordination: LadderCoordination::Lateral,
        pitch_rad: 0.35,
        left_lead: false,
        ..LadderParams::default()
    };
    for i in 0..40 {
        let phase = i as f32 / 40.0;
        let s = sample_ladder_climb(&p, phase);
        assert_pose_valid(&s.pose, "ladder_lateral_tilted");
        let support = [
            s.left_foot_contact,
            s.right_foot_contact,
            s.left_hand_contact,
            s.right_hand_contact,
        ]
        .iter()
        .filter(|&&c| c >= 0.5)
        .count();
        assert!(support >= 2);
    }
}

// ---------------------------------------------------------------------------
// T07: Terrain / Slope Adaptation
// ---------------------------------------------------------------------------

#[test]
fn slope_adapt_flat_identity_uphill_lean_and_step_grounding() {
    let rig = RestRig::default();
    let gait_pose = evaluate_gait(&GaitParams::default(), 0.4, 1.35, 0.0);

    // 1. Flat ground exact bit-for-bit identity.
    let flat = SlopeAdaptParams::default();
    let flat_out = adapt_pose_to_terrain(&gait_pose, &flat);
    assert_eq!(flat_out.pose, gait_pose);
    assert_eq!(flat_out.pelvis_delta_m, Vec3::ZERO);

    // 2. +20 deg uphill slope: normal tilts toward -Z; trunk leans uphill and feet pitch
    //    parallel to ground_normal.
    let slope_rad = 20.0_f32.to_radians();
    let n_uphill = Vec3::new(0.0, slope_rad.cos(), -slope_rad.sin());
    let uphill_p = SlopeAdaptParams {
        ground_normal: n_uphill,
        left_normal: n_uphill,
        right_normal: n_uphill,
        ..SlopeAdaptParams::default()
    };
    let rest = Pose::default();
    let up_out = adapt_pose_to_terrain(&rest, &uphill_p);
    assert_pose_valid(&up_out.pose, "slope_uphill");
    assert!(up_out.longitudinal_slope_rad > 0.25);

    let (wp_rest, wr_rest) = forward_kinematics(&rig, &rest);
    let (wp_up, wr_up) = forward_kinematics(&rig, &up_out.pose);
    // Trunk leans uphill (+Z relative to hips).
    let rest_chest_dz = wp_rest[JointId::UpperChest as usize].z - wp_rest[JointId::Hips as usize].z;
    let up_chest_dz = wp_up[JointId::UpperChest as usize].z - wp_up[JointId::Hips as usize].z;
    assert!(
        up_chest_dz > rest_chest_dz + 0.03,
        "expected uphill trunk lean (+Z): rest={rest_chest_dz:.4}, up={up_chest_dz:.4}"
    );
    // Both feet pitch parallel to ground_normal (rotated +Y aligns closely with n_uphill).
    for foot in [JointId::LeftFoot, JointId::RightFoot] {
        let foot_up = wr_up[foot as usize] * Vec3::Y;
        let rest_up = wr_rest[foot as usize] * Vec3::Y;
        assert!(
            foot_up.dot(n_uphill) > 0.99 && foot_up.dot(n_uphill) > rest_up.dot(n_uphill),
            "foot {:?} did not align with uphill normal: dot={}",
            foot,
            foot_up.dot(n_uphill)
        );
    }

    // 3. Bilateral step: left = +0.22 m, right = -0.14 m.
    let step_p = SlopeAdaptParams {
        left_ground_y_m: 0.22,
        right_ground_y_m: -0.14,
        ..SlopeAdaptParams::default()
    };
    let step_out = adapt_pose_to_terrain(&rest, &step_p);
    assert_pose_valid(&step_out.pose, "slope_step");
    let (wp_step, _) = forward_kinematics(&rig, &step_out.pose);
    let leg_len = rig.leg_length();

    let r_hip = wp_step[JointId::RightUpperLeg as usize];
    let r_ank = wp_step[JointId::RightFoot as usize];
    let r_dist = (r_ank - r_hip).length();
    assert!(
        r_dist <= leg_len - 0.001,
        "downhill leg hyperextended: {r_dist:.5} > {}",
        leg_len - 0.001
    );
    assert!(
        wp_step[JointId::LeftFoot as usize].y >= 0.22 + DEFAULT_ANKLE_HEIGHT_M - 0.003
            && wp_step[JointId::LeftToe as usize].y >= 0.22 - 0.003,
        "left foot penetrated +0.22 m step: foot_y={}, toe_y={}",
        wp_step[JointId::LeftFoot as usize].y,
        wp_step[JointId::LeftToe as usize].y
    );
    assert!(
        wp_step[JointId::RightFoot as usize].y >= -0.14 + DEFAULT_ANKLE_HEIGHT_M - 0.003
            && wp_step[JointId::RightToe as usize].y >= -0.14 - 0.003,
        "right foot penetrated -0.14 m step: foot_y={}, toe_y={}",
        wp_step[JointId::RightFoot as usize].y,
        wp_step[JointId::RightToe as usize].y
    );
}

#[test]
fn slope_adapt_normal_cone_42deg_and_sample_slope_gait() {
    let rest = Pose::default();
    let max_rad = 42.0_f32.to_radians();

    // Near-vertical wall and inverted normal must be clamped strictly within <= 42 deg.
    for raw_n in [
        Vec3::new(0.0, 0.05, -0.998),
        Vec3::new(0.99, 0.02, 0.0),
        Vec3::new(0.0, -1.0, 0.0),
        Vec3::new(0.6, -0.8, 0.0),
    ] {
        let p = SlopeAdaptParams {
            ground_normal: raw_n,
            left_normal: raw_n,
            right_normal: raw_n,
            ..SlopeAdaptParams::default()
        };
        let out = adapt_pose_to_terrain(&rest, &p);
        assert_pose_valid(&out.pose, "cone_clamp");
        assert!(out.longitudinal_slope_rad.abs() <= max_rad + 1e-4);
        assert!(out.lateral_slope_rad.abs() <= max_rad + 1e-4);
    }

    let slope_rad = 15.0_f32.to_radians();
    let terrain = SlopeAdaptParams {
        ground_normal: Vec3::new(0.0, slope_rad.cos(), -slope_rad.sin()),
        left_ground_y_m: 0.06,
        right_ground_y_m: -0.04,
        left_normal: Vec3::new(0.0, slope_rad.cos(), -slope_rad.sin()),
        right_normal: Vec3::new(0.0, slope_rad.cos(), -slope_rad.sin()),
        ..SlopeAdaptParams::default()
    };
    let gp = GaitParams::default();
    for i in 0..16 {
        let phi = i as f32 * 0.4;
        let out = sample_slope_gait(&gp, &terrain, phi, 1.4, 0.1);
        assert_pose_valid(&out.pose, "sample_slope_gait");
    }
}

// ---------------------------------------------------------------------------
// T10: Held<T> Steady Memoization, Invalidation, -0.0/+0.0 & NaN Caching, Bit Parity
// ---------------------------------------------------------------------------

#[test]
fn slice2b_held_memoization_steady_hits_invalidation_nan_and_bit_parity() {
    // 1. SeatingMemo
    {
        let mut p = SeatingParams::default();
        let mut held: Held<SeatingMemo> = Held::new();
        for i in 0..64 {
            let t = i as f32 * 0.05;
            let a = sample_seated_idle(&p, t);
            let b = sample_seated_idle_held(&p, t, &mut held);
            assert_eq!(a, b);
        }
        assert_eq!(held.misses(), 1);
        assert_eq!(held.hits(), 63);

        // Bit parity for sit_down and stand_up too.
        assert_eq!(
            sample_sit_down(&p, 0.42),
            sample_sit_down_held(&p, 0.42, &mut held)
        );
        assert_eq!(
            sample_stand_up(&p, 0.63),
            sample_stand_up_held(&p, 0.63, &mut held)
        );
        assert_eq!(held.misses(), 1);

        // -0.0 vs +0.0 hits same key.
        p.floor_y_m = -0.0;
        let _ = sample_seating_held(&p, SeatingPhase::SeatedIdle { t_s: 0.5 }, &mut held);
        assert_eq!(held.misses(), 1);

        // Mutating a field invalidates immediately.
        p.seat_height_m = 0.52;
        let _ = sample_seated_idle_held(&p, 0.5, &mut held);
        assert_eq!(held.misses(), 2);

        // Repeated NaN hits same key without thrashing.
        p.torso_lean_rad = f32::NAN;
        let _ = sample_seated_idle_held(&p, 0.5, &mut held);
        let m_after_nan = held.misses();
        let _ = sample_seated_idle_held(&p, 1.0, &mut held);
        assert_eq!(held.misses(), m_after_nan);
    }

    // 2. DoorMemo
    {
        let mut p = DoorOpenParams::default();
        let mut held: Held<DoorMemo> = Held::new();
        for i in 0..64 {
            let u = i as f32 / 63.0;
            assert_eq!(
                sample_door_open(&p, u),
                sample_door_open_held(&p, u, &mut held)
            );
        }
        assert_eq!(held.misses(), 1);
        assert_eq!(held.hits(), 63);
        p.action = DoorAction::Push;
        let _ = sample_door_open_held(&p, 0.5, &mut held);
        assert_eq!(held.misses(), 2);
        p.swing_arc_m = f32::NAN;
        let _ = sample_door_open_held(&p, 0.5, &mut held);
        assert_eq!(held.misses(), 3);
        let _ = sample_door_open_held(&p, 0.6, &mut held);
        assert_eq!(held.misses(), 3);
    }

    // 3. PickupMemo
    {
        let mut p = PickupParams::default();
        let mut held: Held<PickupMemo> = Held::new();
        for i in 0..64 {
            let u = i as f32 / 63.0;
            assert_eq!(
                sample_pickup_reach(&p, u),
                sample_pickup_reach_held(&p, u, &mut held)
            );
        }
        assert_eq!(held.misses(), 1);
        assert_eq!(held.hits(), 63);
        p.two_handed = true;
        let _ = sample_pickup_reach_held(&p, 0.5, &mut held);
        assert_eq!(held.misses(), 2);
    }

    // 4. LadderMemo
    {
        let mut p = LadderParams::default();
        let mut held: Held<LadderMemo> = Held::new();
        for i in 0..64 {
            let phase = i as f32 / 64.0;
            assert_eq!(
                sample_ladder_climb(&p, phase),
                sample_ladder_climb_held(&p, phase, &mut held)
            );
        }
        assert_eq!(held.misses(), 1);
        assert_eq!(held.hits(), 63);
        p.rung_spacing_m = 0.35;
        let _ = sample_ladder_climb_held(&p, 0.2, &mut held);
        assert_eq!(held.misses(), 2);
    }

    // 5. SlopeMemo
    {
        let base = evaluate_gait(&GaitParams::default(), 0.8, 1.4, 0.0);
        let mut p = SlopeAdaptParams {
            left_ground_y_m: 0.10,
            right_ground_y_m: -0.05,
            ..SlopeAdaptParams::default()
        };
        let mut held: Held<SlopeMemo> = Held::new();
        for _ in 0..64 {
            assert_eq!(
                adapt_pose_to_terrain(&base, &p),
                adapt_pose_to_terrain_held(&base, &p, &mut held)
            );
        }
        assert_eq!(held.misses(), 1);
        assert_eq!(held.hits(), 63);
        p.pelvis_drop_gain = 0.8;
        let _ = adapt_pose_to_terrain_held(&base, &p, &mut held);
        assert_eq!(held.misses(), 2);
    }
}

// ---------------------------------------------------------------------------
// T11: NaN / Inf / Extreme / Subnormal Fuzz Across All Slice 2B Evaluators
// ---------------------------------------------------------------------------

#[test]
fn nan_inf_huge_and_subnormal_fuzz_all_slice2b_evaluators() {
    let weird = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1.0e30,
        -1.0e30,
        1.0e-40,
        -0.0,
    ];

    for &w in &weird {
        let sp = SeatingParams {
            seat_height_m: w,
            floor_y_m: w,
            seat_back_z_m: w,
            foot_plant_z_m: w,
            stance_width_m: w,
            torso_lean_rad: w,
            arm_pose: SeatedArmPose::Armrest {
                height_above_seat_m: w,
                half_span_m: w,
            },
            breath_rate_hz: w,
            emphasis: w,
        };
        assert_pose_valid(&sample_sit_down(&sp, w).pose, "fuzz_sit_down");
        assert_pose_valid(&sample_seated_idle(&sp, w).pose, "fuzz_seated_idle");
        assert_pose_valid(&sample_stand_up(&sp, w).pose, "fuzz_stand_up");

        let bad_pose = Pose {
            root_pos: Vec3::splat(w),
            rotations: [Quat::from_xyzw(w, w, w, w); JointId::COUNT],
        };
        let mut s_sample = sample_sit_down(&sp, 0.5);
        s_sample.gait_blend_weight = w;
        assert_pose_valid(&blend_seating_with_gait(&bad_pose, &s_sample), "fuzz_blend");

        let dp = DoorOpenParams {
            hand: Side::Right,
            handle_offset_m: Vec3::splat(w),
            action: DoorAction::Pull,
            swing_arc_m: w,
            latch_twist_rad: w,
        };
        assert_pose_valid(&sample_door_open(&dp, w).pose, "fuzz_door_open");

        let pp = PickupParams {
            hand: Side::Left,
            object_offset_m: Vec3::splat(w),
            two_handed: true,
            carry_at_end: true,
        };
        assert_pose_valid(&sample_pickup_reach(&pp, w).pose, "fuzz_pickup_reach");

        let lp = LadderParams {
            rung_spacing_m: w,
            ladder_width_m: w,
            ladder_z_m: w,
            pitch_rad: w,
            climb_speed_mps: w,
            coordination: LadderCoordination::Diagonal,
            left_lead: true,
        };
        assert_pose_valid(&sample_ladder_climb(&lp, w).pose, "fuzz_ladder_climb");

        let tp = SlopeAdaptParams {
            ground_normal: Vec3::splat(w),
            left_ground_y_m: w,
            right_ground_y_m: w,
            left_normal: Vec3::new(w, -1.0, w),
            right_normal: Vec3::ZERO,
            lean_gain: w,
            pelvis_drop_gain: w,
        };
        assert_pose_valid(&adapt_pose_to_terrain(&bad_pose, &tp).pose, "fuzz_terrain");
        assert_pose_valid(
            &sample_slope_gait(&GaitParams::default(), &tp, w, w, w).pose,
            "fuzz_slope_gait",
        );
    }
}

// ---------------------------------------------------------------------------
// R1 Blind-Review Regression Tests (P1 + P2 Kinematic & Continuity Fixes)
// ---------------------------------------------------------------------------

#[test]
fn pickup_continuum_full_height_sweep_one_and_two_handed() {
    let heights = [
        0.00_f32, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 1.00, 1.10, 1.20,
        1.30, 1.40, 1.50, 1.60, 1.68, 1.70, 1.80, 1.85,
    ];

    for &y in &heights {
        // One-handed sweep across y in [0.0, 1.85] m.
        let p_one = PickupParams {
            hand: Side::Right,
            object_offset_m: ReachOffset::from_ground(0.12, y, 0.40),
            two_handed: false,
            carry_at_end: false,
        };
        let s_one = sample_pickup_reach(&p_one, 0.5);
        assert_pose_valid(&s_one.pose, "pickup_sweep_one");
        let err_one = (fk_palm_world(&s_one.pose, Side::Right) - s_one.object_target_pos).length();
        assert!(
            err_one <= 0.025,
            "one-handed pickup palm shortfall at y={y:.2}: err={err_one:.4} m > 0.025 m"
        );

        // Two-handed sweep across y in [0.0, 1.85] m.
        let p_two = PickupParams {
            hand: Side::Right,
            object_offset_m: ReachOffset::from_ground(0.0, y, 0.40),
            two_handed: true,
            carry_at_end: false,
        };
        let s_two = sample_pickup_reach(&p_two, 0.5);
        assert_pose_valid(&s_two.pose, "pickup_sweep_two");
        let l_target = s_two.object_target_pos - Vec3::X * 0.105;
        let r_target = s_two.object_target_pos + Vec3::X * 0.105;
        let err_l = (fk_palm_world(&s_two.pose, Side::Left) - l_target).length();
        let err_r = (fk_palm_world(&s_two.pose, Side::Right) - r_target).length();
        assert!(
            err_l <= 0.025 && err_r <= 0.025,
            "two-handed pickup palm shortfall at y={y:.2}: L={err_l:.4} m R={err_r:.4} m > 0.025 m"
        );
    }
}

#[test]
fn door_open_default_handle_and_wide_push_reach_accuracy() {
    let rig = RestRig::default();

    let cases = [
        ("default_pull", DoorOpenParams::default()),
        (
            "default_push",
            DoorOpenParams {
                action: DoorAction::Push,
                ..DoorOpenParams::default()
            },
        ),
        (
            "wide_push_042_default_handle",
            DoorOpenParams {
                action: DoorAction::Push,
                swing_arc_m: 0.42,
                ..DoorOpenParams::default()
            },
        ),
        (
            "wide_pull_042_z075",
            DoorOpenParams {
                handle_offset_m: ReachOffset::from_ground(0.16, 1.00, 0.75),
                action: DoorAction::Pull,
                swing_arc_m: 0.42,
                ..DoorOpenParams::default()
            },
        ),
        (
            "wide_push_042_z075",
            DoorOpenParams {
                handle_offset_m: ReachOffset::from_ground(0.16, 1.00, 0.75),
                action: DoorAction::Push,
                swing_arc_m: 0.42,
                ..DoorOpenParams::default()
            },
        ),
    ];

    for (label, params) in cases {
        let (wp0, _) = forward_kinematics(&rig, &sample_door_open(&params, 0.0).pose);
        let ref_lf = (
            wp0[JointId::LeftFoot as usize].x,
            wp0[JointId::LeftFoot as usize].z,
        );
        let ref_rf = (
            wp0[JointId::RightFoot as usize].x,
            wp0[JointId::RightFoot as usize].z,
        );

        for step in 0..=20 {
            let u = step as f32 * 0.05;
            let s = sample_door_open(&params, u);
            assert_pose_valid(&s.pose, label);

            let (wp, _) = forward_kinematics(&rig, &s.pose);
            let lf_drift = ((wp[JointId::LeftFoot as usize].x - ref_lf.0).powi(2)
                + (wp[JointId::LeftFoot as usize].z - ref_lf.1).powi(2))
            .sqrt();
            let rf_drift = ((wp[JointId::RightFoot as usize].x - ref_rf.0).powi(2)
                + (wp[JointId::RightFoot as usize].z - ref_rf.1).powi(2))
            .sqrt();
            assert!(
                lf_drift <= 1e-4 && rf_drift <= 1e-4,
                "{label} ankle drift at u={u:.2}: L={lf_drift:.5} R={rf_drift:.5}"
            );

            if (0.38..=0.68).contains(&u) {
                let err_fk = (fk_palm_world(&s.pose, params.hand) - s.handle_target_pos).length();
                let err_rep = (s.hand_world_pos - s.handle_target_pos).length();
                assert!(
                    err_fk <= 0.025 && err_rep <= 0.025,
                    "{label} reach err at u={u:.2}: fk={err_fk:.4} rep={err_rep:.4} target={:?}",
                    s.handle_target_pos
                );
            }
        }

        for &u in &[0.0, 0.30, 0.50, 0.75, 1.0] {
            assert_c1_continuous(
                |x| sample_door_open(&params, x).pose,
                u,
                1e-3,
                0.35,
                1.20,
                label,
            );
        }
    }
}

#[test]
fn ladder_shared_rung_alignment_slow_speed_and_tilted_slip() {
    let rig = RestRig::default();

    // 1. Shared discrete rung alignment across S in {0.30, 0.35, 0.40}, ascending/descending/
    //    slow-speed/static hold, and Diagonal/Lateral coordination.
    for &spacing in &[0.30_f32, 0.35, 0.40] {
        for &coord in &[LadderCoordination::Diagonal, LadderCoordination::Lateral] {
            for &speed in &[-0.60_f32, -0.06, 0.0, 0.06, 0.60] {
                let p = LadderParams {
                    rung_spacing_m: spacing,
                    climb_speed_mps: speed,
                    coordination: coord,
                    ..LadderParams::default()
                };
                let (sin_p, cos_p) = p.pitch_rad.sin_cos();
                let e_lad = Vec3::new(0.0, cos_p, sin_p);

                // Slow non-zero speeds must still advance an exact 2-rung cycle (2 * S).
                if speed.abs() > 1e-6 {
                    let expected_disp = 2.0 * spacing;
                    let actual_disp = p.climb_speed_mps.signum()
                        * sample_ladder_climb(&p, 0.0).full_cycle_delta_m.dot(e_lad);
                    assert!(
                        (actual_disp - expected_disp).abs() < 1e-5,
                        "slow/normal climb must advance 2*S={expected_disp:.4}, got {actual_disp:.4} (S={spacing}, v={speed})"
                    );
                }

                // Collect world rung coordinates along e_lad for all limbs in solid stance.
                let mut reference_rung: Option<f32> = None;
                for i in 0..80 {
                    let phase = i as f32 / 80.0;
                    let s = sample_ladder_climb(&p, phase);
                    assert_pose_valid(&s.pose, "ladder_rung_align");
                    let (wp, _) = forward_kinematics(&rig, &s.pose);

                    let limbs = [
                        (
                            "LF",
                            s.left_foot_contact,
                            wp[JointId::LeftFoot as usize] + s.cycle_displacement_m,
                        ),
                        (
                            "RF",
                            s.right_foot_contact,
                            wp[JointId::RightFoot as usize] + s.cycle_displacement_m,
                        ),
                        (
                            "LH",
                            s.left_hand_contact,
                            fk_palm_world(&s.pose, Side::Left) + s.cycle_displacement_m,
                        ),
                        (
                            "RH",
                            s.right_hand_contact,
                            fk_palm_world(&s.pose, Side::Right) + s.cycle_displacement_m,
                        ),
                    ];

                    for (name, contact, world_pos) in limbs {
                        if contact > 0.99 {
                            let r = world_pos.dot(e_lad);
                            if let Some(r0) = reference_rung {
                                let delta_rungs = (r - r0) / spacing;
                                let rung_err_m =
                                    (delta_rungs - delta_rungs.round()).abs() * spacing;
                                assert!(
                                    rung_err_m <= 0.003,
                                    "limb {name} off shared rung lattice by {rung_err_m:.5} m (S={spacing}, v={speed}, coord={coord:?}, phase={phase:.3}, delta_rungs={delta_rungs:.4})"
                                );
                            } else {
                                reference_rung = Some(r);
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. Tilted and deep ladders maintain <= 0.002 m stance slip across all 4 limbs.
    for &pitch in &[-0.08_f32, 0.0, 0.20, 0.35, 0.42] {
        for &ladder_z in &[0.26_f32, 0.34, 0.44] {
            for &spacing in &[0.30_f32, 0.35, 0.40] {
                let p = LadderParams {
                    rung_spacing_m: spacing,
                    ladder_z_m: ladder_z,
                    pitch_rad: pitch,
                    climb_speed_mps: 0.60,
                    ..LadderParams::default()
                };

                let mut lf_anchor: Option<Vec3> = None;
                let mut rf_anchor: Option<Vec3> = None;
                let mut lh_anchor: Option<Vec3> = None;
                let mut rh_anchor: Option<Vec3> = None;

                for i in 0..100 {
                    let phase = i as f32 / 100.0;
                    let s = sample_ladder_climb(&p, phase);
                    assert_pose_valid(&s.pose, "ladder_tilted_slip");
                    let (wp, _) = forward_kinematics(&rig, &s.pose);

                    // Contiguous stance intervals (no wrap crossing):
                    // LF: [0.00, 0.54], RF: [0.50, 0.99], RH: [0.00, 0.50], LH: [0.46, 0.96]
                    if phase <= 0.54 && s.left_foot_contact > 0.99 {
                        let pos = wp[JointId::LeftFoot as usize] + s.cycle_displacement_m;
                        if let Some(a) = lf_anchor {
                            let slip = (pos - a).length();
                            assert!(
                                slip <= 0.002,
                                "tilted LF slip {slip:.5} m > 0.002 (pitch={pitch}, z={ladder_z}, S={spacing}, phase={phase})"
                            );
                        } else {
                            lf_anchor = Some(pos);
                        }
                    }
                    if phase >= 0.50 && s.right_foot_contact > 0.99 {
                        let pos = wp[JointId::RightFoot as usize] + s.cycle_displacement_m;
                        if let Some(a) = rf_anchor {
                            let slip = (pos - a).length();
                            assert!(
                                slip <= 0.002,
                                "tilted RF slip {slip:.5} m > 0.002 (pitch={pitch}, z={ladder_z}, S={spacing}, phase={phase})"
                            );
                        } else {
                            rf_anchor = Some(pos);
                        }
                    }
                    if phase <= 0.50 && s.right_hand_contact > 0.99 {
                        let pos = fk_palm_world(&s.pose, Side::Right) + s.cycle_displacement_m;
                        if let Some(a) = rh_anchor {
                            let slip = (pos - a).length();
                            assert!(
                                slip <= 0.002,
                                "tilted RH slip {slip:.5} m > 0.002 (pitch={pitch}, z={ladder_z}, S={spacing}, phase={phase})"
                            );
                        } else {
                            rh_anchor = Some(pos);
                        }
                    }
                    if (0.46..=0.96).contains(&phase) && s.left_hand_contact > 0.99 {
                        let pos = fk_palm_world(&s.pose, Side::Left) + s.cycle_displacement_m;
                        if let Some(a) = lh_anchor {
                            let slip = (pos - a).length();
                            assert!(
                                slip <= 0.002,
                                "tilted LH slip {slip:.5} m > 0.002 (pitch={pitch}, z={ladder_z}, S={spacing}, phase={phase})"
                            );
                        } else {
                            lh_anchor = Some(pos);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn seating_mid_transition_reversals_mid_breath_handoff_and_extremes() {
    let rig = RestRig::default();
    let p = SeatingParams::default();
    let dt = 1.0 / 60.0;

    // Measure baseline single-frame pelvis & joint speed of un-reversed sit_down / stand_up at 60 Hz.
    let mut max_normal_dp = 0.0_f32;
    let mut max_normal_da = 0.0_f32;
    for i in 0..60 {
        let u0 = i as f32 * dt;
        let u1 = ((i + 1) as f32 * dt).min(1.0);
        for (a, b) in [
            (sample_sit_down(&p, u0).pose, sample_sit_down(&p, u1).pose),
            (sample_stand_up(&p, u0).pose, sample_stand_up(&p, u1).pose),
        ] {
            let (dp, da) = max_pose_delta(&a, &b);
            max_normal_dp = max_normal_dp.max(dp);
            max_normal_da = max_normal_da.max(da);
        }
    }

    // 1. Mid-sit -> begin_stand() and mid-stand -> begin_sit() at u in {0.2, 0.5, 0.7}.
    for &u_rev in &[0.2_f32, 0.5, 0.7] {
        // Reversal from SitDown -> StandUp via continuous stepping.
        let mut held: Held<SeatingMemo> = Held::new();
        let mut state = SeatingState::new(1.0, 1.0);
        let steps_to_u = (u_rev / dt).round() as usize;
        let mut prev = state.step(&p, 0.0, &mut held);
        for _ in 0..steps_to_u {
            prev = state.step(&p, dt, &mut held);
        }
        state.begin_stand();
        assert!(matches!(state.phase, SeatingPhase::StandUp { .. }));

        // At dt = 0.0 right after reversal, pose continuity must be exact (zero pop).
        let at_rev = state.step(&p, 0.0, &mut held);
        let (dp0, da0) = max_pose_delta(&prev.pose, &at_rev.pose);
        assert!(
            dp0 <= 1e-5 && da0 <= 1e-5,
            "mid-sit reversal instant pop at u={u_rev}: dp={dp0:.6} m, da={da0:.6} rad"
        );

        for frame in 0..30 {
            let curr = state.step(&p, dt, &mut held);
            assert_pose_valid(&curr.pose, "rev_sit_to_stand");
            let (dp, da) = max_pose_delta(&prev.pose, &curr.pose);
            assert!(
                dp <= max_normal_dp + 0.003,
                "mid-sit reversal at u={u_rev} frame={frame}: pelvis delta {dp:.4} m > {:.4} m",
                max_normal_dp + 0.003
            );
            assert!(
                da <= max_normal_da + 0.03,
                "mid-sit reversal at u={u_rev} frame={frame}: rot delta {da:.4} rad > {:.4} rad",
                max_normal_da + 0.03
            );
            let (wp_prev, _) = forward_kinematics(&rig, &prev.pose);
            let (wp_curr, _) = forward_kinematics(&rig, &curr.pose);
            for foot in [JointId::LeftFoot, JointId::RightFoot] {
                let foot_jump = (wp_curr[foot as usize] - wp_prev[foot as usize]).length();
                assert!(
                    foot_jump <= 0.015,
                    "mid-sit reversal foot pop at u={u_rev} frame={frame} {foot:?}: {foot_jump:.4} m"
                );
            }
            for j in [
                JointId::LeftFoot,
                JointId::RightFoot,
                JointId::LeftToe,
                JointId::RightToe,
            ] {
                assert!(
                    wp_curr[j as usize].y >= -0.004,
                    "mid-sit reversal floor dip at u={u_rev} frame={frame} {j:?}: y={:.4}",
                    wp_curr[j as usize].y
                );
            }
            prev = curr;
        }

        // Reversal from StandUp -> SitDown via continuous stepping.
        let mut state2 = SeatingState::new(1.0, 1.0);
        state2.phase = SeatingPhase::StandUp { u: 0.0 };
        let mut prev2 = state2.step(&p, 0.0, &mut held);
        for _ in 0..steps_to_u {
            prev2 = state2.step(&p, dt, &mut held);
        }
        state2.begin_sit();
        assert!(matches!(state2.phase, SeatingPhase::SitDown { .. }));

        let at_rev2 = state2.step(&p, 0.0, &mut held);
        let (dp0_2, da0_2) = max_pose_delta(&prev2.pose, &at_rev2.pose);
        assert!(
            dp0_2 <= 1e-5 && da0_2 <= 1e-5,
            "mid-stand reversal instant pop at u={u_rev}: dp={dp0_2:.6} m, da={da0_2:.6} rad"
        );

        for frame in 0..30 {
            let curr2 = state2.step(&p, dt, &mut held);
            assert_pose_valid(&curr2.pose, "rev_stand_to_sit");
            let (dp, da) = max_pose_delta(&prev2.pose, &curr2.pose);
            assert!(
                dp <= max_normal_dp + 0.003,
                "mid-stand reversal at u={u_rev} frame={frame}: pelvis delta {dp:.4} m > {:.4} m",
                max_normal_dp + 0.003
            );
            assert!(
                da <= max_normal_da + 0.03,
                "mid-stand reversal at u={u_rev} frame={frame}: rot delta {da:.4} rad > {:.4} rad",
                max_normal_da + 0.03
            );
            prev2 = curr2;
        }

        // Also verify reversal when `phase` is mutated directly without a prior `step()`.
        let mut state3 = SeatingState::new(1.0, 1.0);
        state3.phase = SeatingPhase::SitDown { u: u_rev };
        let pre = sample_sit_down(&p, u_rev);
        state3.begin_stand();
        let at_rev3 = state3.step(&p, 0.0, &mut held);
        let (dp3_0, da3_0) = max_pose_delta(&pre.pose, &at_rev3.pose);
        assert!(
            dp3_0 <= 1e-5 && da3_0 <= 1e-5,
            "direct phase reversal instant pop at u={u_rev}: dp={dp3_0:.6} m, da={da3_0:.6} rad"
        );
        let first = state3.step(&p, dt, &mut held);
        let (dp3, da3) = max_pose_delta(&pre.pose, &first.pose);
        assert!(
            dp3 <= max_normal_dp + 0.003 && da3 <= max_normal_da + 0.03,
            "direct phase reversal step delta at u={u_rev}: dp={dp3:.4} m, da={da3:.4} rad"
        );
    }

    // 2. Mid-breath SeatedIdle -> StandUp handoff must smoothly damp breath/sway without snap.
    for &frac in &[0.25_f32, 0.50, 0.75] {
        let mut held: Held<SeatingMemo> = Held::new();
        let mut state = SeatingState::new(1.0, 1.0);
        let t_idle = frac / p.breath_rate_hz;
        state.phase = SeatingPhase::SeatedIdle { t_s: t_idle };
        let before = state.step(&p, 0.0, &mut held);
        state.begin_stand();

        let mut prev = before;
        for frame in 0..20 {
            let curr = state.step(&p, dt, &mut held);
            assert_pose_valid(&curr.pose, "mid_breath_stand");
            let (dp, da) = max_pose_delta(&prev.pose, &curr.pose);
            assert!(
                dp <= 0.012 && da <= 0.06,
                "mid-breath handoff (frac={frac}, frame={frame}): dp={dp:.5} da={da:.5}"
            );
            prev = curr;
        }
    }

    // 3. Extreme seat_back / foot_plant + tall seat_height stay grounded without ankle drift.
    let extreme_p = SeatingParams {
        seat_height_m: 0.78,
        seat_back_z_m: -0.42,
        foot_plant_z_m: 0.38,
        ..SeatingParams::default()
    };
    let (wp_ref, _) = forward_kinematics(&rig, &sample_sit_down(&extreme_p, 0.40).pose);
    for step in 4..=10 {
        let u = step as f32 * 0.1;
        let s = sample_sit_down(&extreme_p, u);
        assert_pose_valid(&s.pose, "seating_extreme");
        let (wp, _) = forward_kinematics(&rig, &s.pose);
        for foot in [JointId::LeftFoot, JointId::RightFoot] {
            let drift = ((wp[foot as usize].x - wp_ref[foot as usize].x).powi(2)
                + (wp[foot as usize].z - wp_ref[foot as usize].z).powi(2))
            .sqrt();
            assert!(
                drift <= 2e-3,
                "extreme seating ankle drift at u={u:.1} {foot:?}: {drift:.5} m"
            );
            assert!(wp[foot as usize].y >= -0.002);
        }
    }
}

#[test]
fn terrain_c1_flat_boundary_near_zero_continuity() {
    let rest = Pose::default();
    let gait = evaluate_gait(&GaitParams::default(), 0.4, 1.35, 0.0);
    let flat_p = SlopeAdaptParams::default();

    for (label, base) in [("rest", &rest), ("gait", &gait)] {
        let flat_out = adapt_pose_to_terrain(base, &flat_p);
        assert_eq!(flat_out.pelvis_delta_m, Vec3::ZERO);

        // Near-zero step height across the flat boundary.
        for &eps_y in &[1e-6_f32, 1e-5, 1e-4, 5e-4] {
            let near_step = SlopeAdaptParams {
                left_ground_y_m: eps_y,
                ..SlopeAdaptParams::default()
            };
            let out = adapt_pose_to_terrain(base, &near_step);
            assert_pose_valid(&out.pose, label);
            let (dp, da) = max_pose_delta(&flat_out.pose, &out.pose);
            assert!(
                dp < 0.0005 && out.pelvis_delta_m.length() < 0.0005,
                "{label} near-zero step (eps_y={eps_y}) pelvis jump {dp:.6} m >= 0.5 mm (delta={:?})",
                out.pelvis_delta_m
            );
            assert!(
                da < 0.005,
                "{label} near-zero step (eps_y={eps_y}) rot jump {da:.6} rad >= 0.005"
            );
        }

        // Near-zero slope angle across the flat boundary.
        for &deg in &[0.001_f32, 0.01, 0.05] {
            let rad = deg.to_radians();
            let n = Vec3::new(0.0, rad.cos(), -rad.sin());
            let near_slope = SlopeAdaptParams {
                ground_normal: n,
                left_normal: n,
                right_normal: n,
                ..SlopeAdaptParams::default()
            };
            let out = adapt_pose_to_terrain(base, &near_slope);
            assert_pose_valid(&out.pose, label);
            let (dp, da) = max_pose_delta(&flat_out.pose, &out.pose);
            assert!(
                dp < 0.0005 && out.pelvis_delta_m.length() < 0.0005,
                "{label} near-zero slope ({deg} deg) pelvis jump {dp:.6} m >= 0.5 mm (delta={:?})",
                out.pelvis_delta_m
            );
            assert!(
                da < 0.005,
                "{label} near-zero slope ({deg} deg) rot jump {da:.6} rad >= 0.005"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// R2 Blind-Review Regression Tests (P2 Fixes)
// ---------------------------------------------------------------------------

#[test]
fn ladder_r2_spacing_036_0375_and_wide_054_stance_slip_and_shared_rungs() {
    let rig = RestRig::default();

    let mut cases = Vec::new();
    for &spacing in &[0.36_f32, 0.37, 0.375] {
        for &pitch in &[-0.08_f32, 0.06, 0.20, 0.42] {
            cases.push(LadderParams {
                rung_spacing_m: spacing,
                pitch_rad: pitch,
                climb_speed_mps: 0.60,
                ..LadderParams::default()
            });
        }
    }
    for &spacing in &[0.30_f32, 0.35, 0.36, 0.37, 0.375, 0.40, 0.42] {
        cases.push(LadderParams {
            rung_spacing_m: spacing,
            ladder_width_m: 0.54,
            ladder_z_m: 0.44,
            pitch_rad: 0.42,
            climb_speed_mps: 0.60,
            ..LadderParams::default()
        });
    }

    for p in cases {
        let (sin_p, cos_p) = p.pitch_rad.sin_cos();
        let e_lad = Vec3::new(0.0, cos_p, sin_p);

        let mut lf_anchor: Option<Vec3> = None;
        let mut rf_anchor: Option<Vec3> = None;
        let mut lh_anchor: Option<Vec3> = None;
        let mut rh_anchor: Option<Vec3> = None;
        let mut reference_rung: Option<f32> = None;

        for i in 0..100 {
            let phase = i as f32 / 100.0;
            let s = sample_ladder_climb(&p, phase);
            assert_pose_valid(&s.pose, "ladder_r2");
            let (wp, _) = forward_kinematics(&rig, &s.pose);

            let lf_pos = wp[JointId::LeftFoot as usize] + s.cycle_displacement_m;
            let rf_pos = wp[JointId::RightFoot as usize] + s.cycle_displacement_m;
            let lh_pos = fk_palm_world(&s.pose, Side::Left) + s.cycle_displacement_m;
            let rh_pos = fk_palm_world(&s.pose, Side::Right) + s.cycle_displacement_m;

            // Verify all 4 limbs share the exact same discrete rung lattice.
            for (name, contact, world_pos) in [
                ("LF", s.left_foot_contact, lf_pos),
                ("RF", s.right_foot_contact, rf_pos),
                ("LH", s.left_hand_contact, lh_pos),
                ("RH", s.right_hand_contact, rh_pos),
            ] {
                if contact > 0.99 {
                    let r = world_pos.dot(e_lad);
                    if let Some(r0) = reference_rung {
                        let delta_rungs = (r - r0) / p.rung_spacing_m;
                        let rung_err_m =
                            (delta_rungs - delta_rungs.round()).abs() * p.rung_spacing_m;
                        assert!(
                            rung_err_m <= 0.003,
                            "R2 ladder limb {name} off shared rung by {rung_err_m:.5} m (S={}, w={}, z={}, pitch={}, phase={phase:.3})",
                            p.rung_spacing_m,
                            p.ladder_width_m,
                            p.ladder_z_m,
                            p.pitch_rad
                        );
                    } else {
                        reference_rung = Some(r);
                    }
                }
            }

            // Contiguous stance intervals (no wrap crossing) must stay <= 2 mm slip.
            if phase <= 0.54 && s.left_foot_contact > 0.99 {
                if let Some(a) = lf_anchor {
                    let slip = (lf_pos - a).length();
                    assert!(
                        slip <= 0.002,
                        "R2 LF slip {slip:.5} m > 0.002 (S={}, w={}, z={}, pitch={}, phase={phase})",
                        p.rung_spacing_m,
                        p.ladder_width_m,
                        p.ladder_z_m,
                        p.pitch_rad
                    );
                } else {
                    lf_anchor = Some(lf_pos);
                }
            }
            if phase >= 0.50 && s.right_foot_contact > 0.99 {
                if let Some(a) = rf_anchor {
                    let slip = (rf_pos - a).length();
                    assert!(
                        slip <= 0.002,
                        "R2 RF slip {slip:.5} m > 0.002 (S={}, w={}, z={}, pitch={}, phase={phase})",
                        p.rung_spacing_m,
                        p.ladder_width_m,
                        p.ladder_z_m,
                        p.pitch_rad
                    );
                } else {
                    rf_anchor = Some(rf_pos);
                }
            }
            if phase <= 0.50 && s.right_hand_contact > 0.99 {
                if let Some(a) = rh_anchor {
                    let slip = (rh_pos - a).length();
                    assert!(
                        slip <= 0.002,
                        "R2 RH slip {slip:.5} m > 0.002 (S={}, w={}, z={}, pitch={}, phase={phase})",
                        p.rung_spacing_m,
                        p.ladder_width_m,
                        p.ladder_z_m,
                        p.pitch_rad
                    );
                } else {
                    rh_anchor = Some(rh_pos);
                }
            }
            if (0.46..=0.96).contains(&phase) && s.left_hand_contact > 0.99 {
                if let Some(a) = lh_anchor {
                    let slip = (lh_pos - a).length();
                    assert!(
                        slip <= 0.002,
                        "R2 LH slip {slip:.5} m > 0.002 (S={}, w={}, z={}, pitch={}, phase={phase})",
                        p.rung_spacing_m,
                        p.ladder_width_m,
                        p.ladder_z_m,
                        p.pitch_rad
                    );
                } else {
                    lh_anchor = Some(lh_pos);
                }
            }
        }
    }
}

#[test]
fn door_open_r2_pull_short_arcs_and_far_handles_full_contact_accuracy() {
    let rig = RestRig::default();

    for &swing_arc in &[0.05_f32, 0.10, 0.15, 0.22, 0.42] {
        for &z in &[0.22_f32, 0.56, 0.65, 0.75] {
            let p = DoorOpenParams {
                hand: Side::Right,
                handle_offset_m: ReachOffset::from_ground(0.16, 1.00, z),
                action: DoorAction::Pull,
                swing_arc_m: swing_arc,
                latch_twist_rad: 0.48,
            };

            let (wp0, _) = forward_kinematics(&rig, &sample_door_open(&p, 0.0).pose);
            let ref_lf = (
                wp0[JointId::LeftFoot as usize].x,
                wp0[JointId::LeftFoot as usize].z,
            );
            let ref_rf = (
                wp0[JointId::RightFoot as usize].x,
                wp0[JointId::RightFoot as usize].z,
            );

            // Check across the entire full-contact window including u = 0.70.
            for &u in &[0.33_f32, 0.40, 0.50, 0.60, 0.68, 0.70] {
                let s = sample_door_open(&p, u);
                assert_pose_valid(&s.pose, "door_pull_r2");
                assert!(
                    s.hand_contact > 0.99,
                    "expected full contact at u={u} (arc={swing_arc}, z={z}), got {}",
                    s.hand_contact
                );

                let err_fk = (fk_palm_world(&s.pose, Side::Right) - s.handle_target_pos).length();
                let err_rep = (s.hand_world_pos - s.handle_target_pos).length();
                assert!(
                    err_fk < 0.025 && err_rep < 0.025,
                    "R2 Pull palm error >= 25 mm (arc={swing_arc}, z={z}, u={u}): fk={err_fk:.4} rep={err_rep:.4} target={:?}",
                    s.handle_target_pos
                );

                let (wp, _) = forward_kinematics(&rig, &s.pose);
                let lf_drift = ((wp[JointId::LeftFoot as usize].x - ref_lf.0).powi(2)
                    + (wp[JointId::LeftFoot as usize].z - ref_lf.1).powi(2))
                .sqrt();
                let rf_drift = ((wp[JointId::RightFoot as usize].x - ref_rf.0).powi(2)
                    + (wp[JointId::RightFoot as usize].z - ref_rf.1).powi(2))
                .sqrt();
                assert!(
                    lf_drift <= 1e-4 && rf_drift <= 1e-4,
                    "R2 Pull ankle drift (arc={swing_arc}, z={z}, u={u}): L={lf_drift:.5} R={rf_drift:.5}"
                );
            }
        }
    }
}

#[test]
fn seating_r2_is_standing_complete_waits_for_zero_blend_offset() {
    let p = SeatingParams::default();
    let gait_pose = evaluate_gait(&GaitParams::default(), 0.7, 1.3, 0.05);
    let mut held: Held<SeatingMemo> = Held::new();
    let dt = 1.0 / 60.0;
    let fast_stand_dur = 0.25_f32;

    // Measure baseline single-frame velocity of un-reversed StandUp at stand_duration_s = 0.25 s.
    let mut max_normal_dp = 0.0_f32;
    let mut max_normal_da = 0.0_f32;
    let du_fast = dt / fast_stand_dur;
    for i in 0..20 {
        let u0 = (i as f32 * du_fast).min(1.0);
        let u1 = ((i + 1) as f32 * du_fast).min(1.0);
        let (dp, da) = max_pose_delta(&sample_stand_up(&p, u0).pose, &sample_stand_up(&p, u1).pose);
        max_normal_dp = max_normal_dp.max(dp);
        max_normal_da = max_normal_da.max(da);
    }

    // Fast stand_duration_s = 0.25 s, reversing SitDown at u = 0.5.
    let mut state = SeatingState::new(1.0, fast_stand_dur);
    let mut prev = state.step(&p, 0.0, &mut held);
    for _ in 0..30 {
        prev = state.step(&p, dt, &mut held);
    }
    state.begin_stand();
    assert!(!state.is_standing_complete());

    // Exact zero-pop at dt = 0.0 right after reversal.
    let at_rev = state.step(&p, 0.0, &mut held);
    let (dp0, da0) = max_pose_delta(&prev.pose, &at_rev.pose);
    assert!(
        dp0 <= 1e-5 && da0 <= 1e-5,
        "R2 fast reversal instant pop: dp={dp0:.6} m da={da0:.6} rad"
    );

    let mut completed_sample = None;
    for frame in 0..60 {
        let curr = state.step(&p, dt, &mut held);
        assert_pose_valid(&curr.pose, "seating_r2_fast_rev");

        // Smooth frame-to-frame transition bounded by normal fast-stand velocity.
        let (dp, da) = max_pose_delta(&prev.pose, &curr.pose);
        assert!(
            dp <= max_normal_dp + 0.005 && da <= max_normal_da + 0.05,
            "R2 fast reversal frame={frame} pop: dp={dp:.4} m (limit {:.4}) da={da:.4} rad (limit {:.4})",
            max_normal_dp + 0.005,
            max_normal_da + 0.05
        );

        if state.is_standing_complete() {
            completed_sample = Some(curr);
            // When `is_standing_complete()` flips true, blend offset must already be zero
            // so output matches exact `sample_stand_up(&p, 1.0)` with zero gait-handoff pop.
            let exact_end = sample_stand_up(&p, 1.0);
            let (end_dp, end_da) = max_pose_delta(&curr.pose, &exact_end.pose);
            assert!(
                end_dp <= 1e-6 && end_da <= 1e-6,
                "R2 is_standing_complete() flipped true with active blend offset: dp={end_dp:.6} m da={end_da:.6} rad"
            );
            assert!(
                curr.gait_blend_weight <= 1e-6,
                "R2 gait_blend_weight should be 0.0 on completion, got {}",
                curr.gait_blend_weight
            );

            // Handoff to gait must be exact zero-pop identity.
            let handed_off = blend_seating_with_gait(&gait_pose, &curr);
            let (g_dp, g_da) = max_pose_delta(&handed_off, &gait_pose);
            assert!(
                g_dp <= 1e-6 && g_da <= 1e-6,
                "R2 gait handoff pop on completion: dp={g_dp:.6} da={g_da:.6}"
            );
            break;
        }
        prev = curr;
    }
    assert!(
        completed_sample.is_some(),
        "R2 fast stand reversal should complete cleanly within 1 s"
    );

    // Also verify: if `stand_duration_s` is shortened after `begin_stand()` so `u` reaches 1.0
    // before an already-started crossfade finishes, `is_standing_complete()` stays false until
    // the blend offset decays completely to zero.
    let mut state2 = SeatingState::new(1.0, 1.0);
    state2.phase = SeatingPhase::SitDown { u: 0.5 };
    let _ = state2.step(&p, 0.0, &mut held);
    state2.begin_stand(); // starts a 0.25 s blend
    state2.stand_duration_s = 0.25; // shorten so u reaches 1.0 in 0.115 s (< 0.25 s)
    let mid = state2.step(&p, 0.15, &mut held);
    assert!(
        matches!(state2.phase, SeatingPhase::StandUp { u } if u >= 1.0 - 1e-6),
        "expected u == 1.0 after 0.15 s"
    );
    assert!(
        !state2.is_standing_complete(),
        "is_standing_complete() must stay false while crossfade blend is still active"
    );
    let _ = mid;
    let done = state2.step(&p, 0.15, &mut held);
    assert!(state2.is_standing_complete());
    let (done_dp, done_da) = max_pose_delta(&done.pose, &sample_stand_up(&p, 1.0).pose);
    assert!(
        done_dp <= 1e-6 && done_da <= 1e-6,
        "blend must be exactly zero once is_standing_complete() flips true"
    );
}

#[test]
fn terrain_r2_near_flat_step_exchange_derivative_continuity() {
    let rest = Pose::default();
    let gait = evaluate_gait(&GaitParams::default(), 0.4, 1.35, 0.0);
    let eps = 2e-5_f32;

    for (label, base) in [("rest", &rest), ("gait", &gait)] {
        // Hold right_ground_y_m at 0.006 m and sweep left_ground_y_m across [0.002, 0.010] m
        // (through the 0.006 m dominance exchange point), verifying smooth finite-difference
        // derivatives with no hard-max slope jump.
        for i in 0..=16 {
            let left_y = 0.002 + (i as f32) * 0.0005;
            assert_c1_continuous(
                |ly| {
                    let p = SlopeAdaptParams {
                        left_ground_y_m: ly,
                        right_ground_y_m: 0.006,
                        ..SlopeAdaptParams::default()
                    };
                    adapt_pose_to_terrain(base, &p).pose
                },
                left_y,
                eps,
                0.05,
                0.30,
                &format!("terrain_r2_exchange_{label}_ly={left_y:.4}"),
            );
        }
    }
}
