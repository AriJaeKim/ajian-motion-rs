//! End-to-end integration tests verifying unified `Pose.root_pos` conventions,
//! A-pose-to-T-pose retargeting accuracy, BVH export consistency, and glob-import hygiene.

use ajian_motion::bvh::{BvhConfig, export_bvh};
use ajian_motion::compose::{EventKind, MotionEvent, Scene, Side, ValidatedScene, evaluate_pose};
use ajian_motion::gait::{GaitParams, GaitState, evaluate_gait};
use ajian_motion::gestures::{GestureKind, evaluate_gesture, neutral_pose};
// Explicitly exercise wildcard imports from both `rig` and `retarget` to ensure
// `TOPOLOGICAL_ORDER` has no E0659 glob-import ambiguity.
use ajian_motion::retarget::*;
use ajian_motion::rig::*;
use ajian_motion::types::{DEFAULT_HIPS_Y_M, JointId, Pose};
use glam::{Quat, Vec3};

/// Computes world positions of all 22 joints on a `TargetRig` given a retargeted `Pose`.
fn target_fk(target: &TargetRig, pose: &Pose) -> ([Vec3; JointId::COUNT], [Quat; JointId::COUNT]) {
    let mut world_pos = [Vec3::ZERO; JointId::COUNT];
    let mut world_rot = [Quat::IDENTITY; JointId::COUNT];
    let rest_world = target.rest_world_rotations();

    for &joint in &TOPOLOGICAL_ORDER {
        let idx = joint as usize;
        let local_rot = safe_normalize_quat(pose.rotations[idx]);
        match joint.parent() {
            None => {
                world_pos[idx] = pose.root_pos;
                world_rot[idx] = local_rot;
            }
            Some(parent) => {
                let p = parent as usize;
                let parent_rest_offset = rest_world[p].conjugate()
                    * (target.rest_positions[idx] - target.rest_positions[p]);
                world_pos[idx] = world_pos[p] + world_rot[p] * parent_rest_offset;
                world_rot[idx] = safe_normalize_quat(world_rot[p] * local_rot);
            }
        }
    }

    (world_pos, world_rot)
}

/// Extracts the first frame's root translation `(x, y, z)` in centimetres from a BVH string.
fn first_bvh_root_cm(bvh: &str) -> Vec3 {
    let mut after_frame_time = false;
    for line in bvh.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("Frame Time:") {
            after_frame_time = true;
            continue;
        }
        if after_frame_time && !trimmed.is_empty() {
            let nums: Vec<f32> = trimmed
                .split_whitespace()
                .take(3)
                .map(|s| s.parse::<f32>().expect("root float"))
                .collect();
            return Vec3::new(nums[0], nums[1], nums[2]);
        }
    }
    panic!("BVH contained no motion frames");
}

fn sample_wave_and_walk_scene() -> Scene {
    Scene {
        label: "WaveAndWalk".into(),
        seconds: 4.5,
        events: vec![
            MotionEvent {
                at: 0.4,
                duration: 2.2,
                kind: EventKind::Walk {
                    count: 4,
                    stride: 0.36,
                    side: Side::Right,
                },
            },
            MotionEvent {
                at: 0.6,
                duration: 2.4,
                kind: EventKind::Wave {
                    side: Side::Right,
                    cycles: 2.0,
                    size: 0.75,
                    yaw: 10.0,
                },
            },
            MotionEvent {
                at: 2.8,
                duration: 1.4,
                kind: EventKind::Arm {
                    side: Side::Left,
                    lift: 60.0,
                    spread: 20.0,
                    bend: 35.0,
                    twist: 8.0,
                    wrist: 5.0,
                    roll: 0.0,
                },
            },
        ],
    }
}

#[test]
fn end_to_end_root_pos_and_grounding_agree_across_gait_gestures_compose_fk_bvh_and_retarget() {
    let rig = RestRig::default();
    let target_t = TargetRig::canonical_t_pose();

    // 1. Canonical rest pose across Pose::default, gait(0), and gestures::neutral_pose.
    let rest_default = Pose::default();
    let rest_gait = evaluate_gait(&GaitParams::default(), 0.0, 0.0, 0.0);
    let rest_gesture = neutral_pose();
    assert_eq!(rest_default.root_pos, Vec3::new(0.0, DEFAULT_HIPS_Y_M, 0.0));
    assert_eq!(rest_gait, rest_default);
    assert_eq!(rest_gesture, rest_default);

    let (rest_pos, _) = forward_kinematics(&rig, &rest_default);
    assert!((rest_pos[JointId::Hips as usize].y - 0.910).abs() < 1e-5);
    assert!((rest_pos[JointId::LeftFoot as usize].y - DEFAULT_ANKLE_HEIGHT_M).abs() < 1e-5);
    assert!((rest_pos[JointId::RightFoot as usize].y - DEFAULT_ANKLE_HEIGHT_M).abs() < 1e-5);
    assert!((rest_pos[JointId::LeftToe as usize].y - 0.025).abs() < 1e-5);
    assert!((rest_pos[JointId::RightToe as usize].y - 0.025).abs() < 1e-5);

    // 2. Gait walking, running, and walk-stop poses through FK, BVH, and retarget.
    let gait_params = GaitParams::default();
    let mut gait_state = GaitState::default();
    let mut gait_frames = Vec::new();
    for step in 0..24 {
        let speed = if step < 12 { 1.3 } else { 0.0 };
        gait_frames.push(gait_state.step(&gait_params, 1.0 / 30.0, speed, 0.0));
    }
    for &phase in &[0.0_f32, 0.8, 1.6, core::f32::consts::PI, 4.7] {
        gait_frames.push(evaluate_gait(&gait_params, phase, 1.25, 0.0));
        gait_frames.push(evaluate_gait(&gait_params, phase, 3.2, 0.0));
    }

    for (idx, pose) in gait_frames.iter().enumerate() {
        let (pos, _) = forward_kinematics(&rig, pose);
        let hips_y = pos[JointId::Hips as usize].y;
        assert!(
            (0.75..=1.02).contains(&hips_y),
            "gait frame {idx} hips_y={hips_y} out of realistic range (must not be ~0.0 or ~1.81)"
        );
        // At least the stance foot stays close to ground (<= 0.14 m) and never plunges underground.
        let min_ankle_y = pos[JointId::LeftFoot as usize]
            .y
            .min(pos[JointId::RightFoot as usize].y);
        assert!(
            (-0.08..=0.18).contains(&min_ankle_y),
            "gait frame {idx} min_ankle_y={min_ankle_y} drifted from ground"
        );

        let retargeted = retarget_pose(pose, &target_t);
        assert!(
            (0.75..=1.02).contains(&retargeted.root_pos.y),
            "retargeted gait frame {idx} root_pos.y={} out of range",
            retargeted.root_pos.y
        );
    }
    let gait_bvh = export_bvh(&rig.offsets, &gait_frames, 30.0, BvhConfig::default())
        .expect("gait BVH export");
    let gait_bvh_root_cm = first_bvh_root_cm(&gait_bvh);
    assert!(
        (80.0..=96.0).contains(&gait_bvh_root_cm.y),
        "gait BVH root Y should be ~90 cm, got {}",
        gait_bvh_root_cm.y
    );

    // 3. All 6 gestures through FK, BVH, and retarget.
    for kind in GestureKind::ALL {
        let mid = evaluate_gesture(kind, 1.0, 2.0).pose;
        let (pos, _) = forward_kinematics(&rig, &mid);
        let hips_y = pos[JointId::Hips as usize].y;
        let expected_range = if matches!(kind, GestureKind::Squat) {
            0.55..=0.95
        } else {
            0.80..=0.95
        };
        assert!(
            expected_range.contains(&hips_y),
            "gesture {kind:?} hips_y={hips_y} out of expected range {expected_range:?}"
        );
        for foot in [JointId::LeftFoot, JointId::RightFoot] {
            let fy = pos[foot as usize].y;
            assert!(
                (0.05..=0.10).contains(&fy),
                "gesture {kind:?} {foot:?} ankle y={fy} must stay grounded near 0.075 m"
            );
        }

        let bvh =
            export_bvh(&rig.offsets, &[mid], 60.0, BvhConfig::default()).expect("gesture BVH");
        let root_cm = first_bvh_root_cm(&bvh);
        assert!(
            (root_cm.y - hips_y * 100.0).abs() < 1e-2,
            "gesture {kind:?} BVH root Y ({}) must match FK hips Y ({})",
            root_cm.y,
            hips_y * 100.0
        );

        let retargeted = retarget_pose(&mid, &target_t);
        let (tgt_pos, _) = target_fk(&target_t, &retargeted);
        assert!(
            (tgt_pos[JointId::Hips as usize].y - hips_y).abs() < 0.02,
            "gesture {kind:?} retargeted hips_y={} diverged from source hips_y={hips_y}",
            tgt_pos[JointId::Hips as usize].y
        );
        for foot in [JointId::LeftFoot, JointId::RightFoot] {
            let fy = tgt_pos[foot as usize].y;
            assert!(
                (0.04..=0.11).contains(&fy),
                "gesture {kind:?} retargeted {foot:?} y={fy} must stay near ground"
            );
        }
    }

    // 4. Composed scene (both evaluate_pose and ValidatedScene::evaluate_pose) through FK, BVH, retarget.
    let scene = sample_wave_and_walk_scene();
    let validated = ValidatedScene::new(scene.clone()).expect("valid scene");
    let mut compose_frames = Vec::new();
    for step in 0..=18 {
        let t = scene.seconds * (step as f32) / 18.0;
        let pose = evaluate_pose(&scene, t).expect("compose evaluate_pose");
        assert_eq!(pose, validated.evaluate_pose(t));
        compose_frames.push(pose);

        let (pos, _) = forward_kinematics(&rig, &pose);
        let hips_y = pos[JointId::Hips as usize].y;
        assert!(
            (0.80..=0.95).contains(&hips_y),
            "compose t={t} hips_y={hips_y} out of range (must not be ~0.0 or ~1.81)"
        );
        // At least one planted foot must stay near REST_SOLE_Y_M (~0.075 m), swing foot <= 0.14 m.
        let l_y = pos[JointId::LeftFoot as usize].y;
        let r_y = pos[JointId::RightFoot as usize].y;
        assert!(
            (0.05..=0.14).contains(&l_y) && (0.05..=0.14).contains(&r_y),
            "compose t={t} ankles drifted: L={l_y}, R={r_y}"
        );
        assert!(
            l_y.min(r_y) <= 0.095,
            "compose t={t} must keep stance foot grounded near 0.075 m: L={l_y}, R={r_y}"
        );

        let retargeted = retarget_pose(&pose, &target_t);
        assert!(
            (0.80..=0.95).contains(&retargeted.root_pos.y),
            "retargeted compose t={t} root_pos.y={} out of range",
            retargeted.root_pos.y
        );
    }

    let compose_bvh = export_bvh(&rig.offsets, &compose_frames, 30.0, BvhConfig::default())
        .expect("compose BVH export");
    let compose_bvh_root_cm = first_bvh_root_cm(&compose_bvh);
    assert!(
        (85.0..=95.0).contains(&compose_bvh_root_cm.y),
        "compose BVH root Y should be ~90.4 cm, got {}",
        compose_bvh_root_cm.y
    );
}

#[test]
fn retargeting_gait_gestures_and_compose_onto_canonical_t_pose_preserves_arm_angles() {
    let rig = RestRig::default();
    let target_t = TargetRig::canonical_t_pose();
    let target_t_no_fingers = TargetRig::from_rest_positions(canonical_t_pose_positions());

    let scene = sample_wave_and_walk_scene();
    let validated = ValidatedScene::new(scene).expect("valid scene");

    let test_poses: Vec<(&str, Pose)> = vec![
        ("rest_a_pose", Pose::default()),
        (
            "gait_walk",
            evaluate_gait(&GaitParams::default(), 1.1, 1.3, 0.0),
        ),
        (
            "gait_run",
            evaluate_gait(&GaitParams::default(), 2.4, 3.2, 0.25),
        ),
        (
            "gesture_wave",
            evaluate_gesture(GestureKind::Wave, 1.0, 2.0).pose,
        ),
        (
            "gesture_cheer",
            evaluate_gesture(GestureKind::Cheer, 1.0, 2.0).pose,
        ),
        (
            "gesture_offer",
            evaluate_gesture(GestureKind::Offer, 1.0, 2.0).pose,
        ),
        (
            "gesture_work_stance",
            evaluate_gesture(GestureKind::WorkStance, 1.0, 2.0).pose,
        ),
        ("compose_wave", validated.evaluate_pose(1.75)),
        ("compose_arm_lift", validated.evaluate_pose(3.5)),
    ];

    const ARM_SEGMENTS: [(JointId, JointId); 4] = [
        (JointId::LeftUpperArm, JointId::LeftLowerArm),
        (JointId::LeftLowerArm, JointId::LeftHand),
        (JointId::RightUpperArm, JointId::RightLowerArm),
        (JointId::RightLowerArm, JointId::RightHand),
    ];

    for (label, source_pose) in &test_poses {
        let (src_pos, _) = forward_kinematics(&rig, source_pose);

        for (tgt_label, target) in [
            ("t_pose_with_fingers", &target_t),
            ("t_pose_no_fingers", &target_t_no_fingers),
        ] {
            let retargeted = retarget_pose(source_pose, target);
            let (tgt_pos, _) = target_fk(target, &retargeted);

            for &(joint, child) in &ARM_SEGMENTS {
                let src_dir = (src_pos[child as usize] - src_pos[joint as usize]).normalize();
                let tgt_dir = (tgt_pos[child as usize] - tgt_pos[joint as usize]).normalize();
                let angle_err_deg = src_dir.dot(tgt_dir).clamp(-1.0, 1.0).acos().to_degrees();
                assert!(
                    angle_err_deg < 0.5,
                    "[{label} -> {tgt_label}] arm segment {:?}->{:?} angle error = {angle_err_deg:.3} deg (src={src_dir}, tgt={tgt_dir})",
                    joint,
                    child
                );
            }
        }
    }

    // Verify canonical_t_pose_positions() + RetargetOptions::t_pose_source() remain available
    // for callers explicitly retargeting from a T-pose source.
    let t_opts = RetargetOptions::t_pose_source();
    assert_eq!(t_opts.source_rest_positions, canonical_t_pose_positions());
    let t_identity = retarget_pose_with_options(&Pose::default(), &target_t, &t_opts);
    for j in JointId::ALL {
        assert!(t_identity.rot(j).dot(Quat::IDENTITY).abs() > 1.0 - 1e-5);
    }
}
