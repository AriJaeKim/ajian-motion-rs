use ajian_motion::{
    JointId, check,
    compose::{EventKind, MotionEvent, Side},
    conversational_hands::{Choice, Cue, Form, Hand},
    digits::{Pose51, palm},
    gesture_pose::{overlay, plan_scene},
    stride::{self, course::Gait},
};

fn beat() -> Cue {
    serde_json::from_str(r#"{"form":"beat","at":0.17,"duration":0.86,"emphasis":1}"#).unwrap()
}

#[test]
fn reference_midpoints_at_sixty_hz() {
    // Public v6.4.0 generate(), seed 244, rounded to six decimal places.
    for (kind, speed, root, hip_x) in [
        (
            Gait::Walk,
            1.18,
            [-0.016983, 0.897962, 0.879508],
            -0.021761_f64,
        ),
        (Gait::Run, 3.42, [0.000473, 0.839928, 2.553514], 0.054609),
        (Gait::Sprint, 5.48, [-0.000241, 0.81758, 3.673541], 0.171502),
    ] {
        let poses = stride::generate(kind, speed, 1.5, 0., 244).unwrap();
        assert_eq!(poses.len(), 91);
        assert!(poses[45].root_pos.abs_diff_eq(root.into(), 5.01e-7));
        assert!((poses[45].rotations[0].x.abs() - hip_x.abs()).abs() < 5.01e-7);
    }
}

#[test]
fn turn_through_stop_and_restart() {
    let poses = stride::route(
        &[(3.1, 0.6), (0., 0.25), (3.6, 0.6)],
        &[(0., 0.), (0.5, 15.), (1., 55.)],
        0.66,
        244,
        false,
    )
    .unwrap();
    assert_eq!(poses.len(), 259);
    assert!(poses.last().unwrap().root_pos.x.abs() > 1.);
    assert!(
        poses
            .iter()
            .all(|p| p.rotations.iter().all(|q| q.is_normalized()))
    );
}

#[test]
fn invalid_profiles_are_rejected() {
    assert!(stride::generate(Gait::Walk, 4., 2., 0., 0).is_err());
    assert!(stride::generate(Gait::Run, 3., f64::NAN, 0., 0).is_err());
    assert!(
        stride::route(
            &[(1., 1.), (3., 1.)],
            &[(0., 0.), (0., 20.)],
            0.66,
            0,
            false
        )
        .is_err()
    );
    assert!(
        plan_scene(
            &[Cue {
                duration: 0.85,
                ..beat()
            }],
            &[]
        )
        .is_err()
    );
}

#[test]
fn scene_reservations_redirect_or_block() {
    let events = [MotionEvent {
        at: 0.2,
        duration: 1.,
        kind: EventKind::Rotate {
            joint: JointId::RightHand,
            xyz: [5., 0., 0.],
        },
    }];
    assert_eq!(
        plan_scene(&[beat()], &events).unwrap()[0].lead,
        Some(Side::Left)
    );
    for cue in [
        Cue {
            side: Hand::Right,
            ..beat()
        },
        Cue {
            form: Form::Extent,
            ..beat()
        },
    ] {
        assert_eq!(
            plan_scene(&[cue], &events).unwrap()[0].choice,
            Choice::Blocked
        );
    }
}

#[test]
fn hold_keeps_original_index_after_time_sort() {
    let cues = [
        Cue {
            at: 0.94,
            duration: 0.9,
            form: Form::Hold,
            ..beat()
        },
        beat(),
    ];
    let plan = plan_scene(&cues, &[]).unwrap();
    assert_eq!(plan[1].choice, Choice::Hold);
    assert_eq!(plan[1].extends, Some(1));
    assert!(plan[0].sample(Side::Right, 1.2).is_some());
}

#[test]
fn short_beat_survives_on_final_frame_grid() {
    let plan = plan_scene(&[beat()], &[]).unwrap();
    let neutral = Pose51::default();
    let mut poses = vec![neutral; 121];
    overlay(&mut poses, 2., &plan).unwrap();
    assert_eq!(poses[0], neutral);
    assert_eq!(poses[120], neutral);
    assert!(
        poses
            .iter()
            .any(|p| p.rotations[palm(Side::Right)] != neutral.rotations[palm(Side::Right)])
    );
    assert!(poses.iter().all(|p| p.root_pos == neutral.root_pos
        && p.rotations[palm(Side::Left)] == neutral.rotations[palm(Side::Left)]));
    let m = check::measure(&poses, 2.).unwrap();
    assert!(check::report("beat", &m).starts_with("beat | 2.00 s | 121 frames at 60 fps"));
}

#[test]
fn excessive_turn_rejects_entire_overlay() {
    let plan = plan_scene(&[beat()], &[]).unwrap();
    let mut poses = vec![Pose51::default(); 3];
    let before = poses.clone();
    assert!(overlay(&mut poses, 1., &plan).is_err());
    assert_eq!(poses, before);
}

#[test]
fn checker_reads_named_props_and_rejects_bad_row_lengths() {
    use std::fs::File;
    let name = format!(
        "ajian-check-{}-{}.json",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let path = std::env::temp_dir().join(&name);
    let file = File::create_new(&path).unwrap();
    let mut row = vec![0., 0.91, 0.];
    row.extend([0., 0., 0., 1.].repeat(51));
    let track =
        serde_json::json!({"duration":1.0,"poses":vec![row;61],"props":{"cup":{},"book":{}}});
    serde_json::to_writer(file, &track).unwrap();
    let outcome = check::check(&path);
    std::fs::write(&path, br#"{"duration":1.0,"poses":[[0]]}"#).unwrap();
    let error = check::check(&path).unwrap_err();
    std::fs::remove_file(path).unwrap();
    let (metrics, report) = outcome.unwrap();
    assert_eq!(metrics.props, ["book", "cup"]);
    assert!(report.starts_with(&name));
    assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
}

#[test]
fn subnormal_heading_interval_is_rejected() {
    let levels = [(1.2, 0.5), (5.0, 0.7)];
    let turns = [(0.0, 0.0), (1e-310, 1.0)];
    assert!(stride::route(&levels, &turns, 0.66, 244, false).is_err());
}

#[test]
fn overlay_turn_limit_is_scale_invariant() {
    let plan = plan_scene(&[beat()], &[]).unwrap();
    let wrist = palm(Side::Right);
    for scale in [0.5, 2.0] {
        let mut poses = vec![Pose51::default(); 121];
        for p in &mut poses {
            p.rotations[wrist] = glam::DQuat::IDENTITY * scale;
        }
        let mut jump = poses.clone();
        let first = (0..121)
            .find(|&i| plan[0].sample(Side::Right, i as f64 / 60.).is_some())
            .unwrap();
        jump[first - 1].rotations[wrist] = glam::DQuat::from_rotation_x(1.) * scale;
        overlay(&mut poses, 2., &plan).unwrap();
        assert!(overlay(&mut jump, 2., &plan).is_err());
    }
}

#[test]
fn adjacent_scene_reservation_allows_right_hand() {
    let event = MotionEvent {
        at: 0.2,
        duration: 1.,
        kind: EventKind::Rotate {
            joint: JointId::RightHand,
            xyz: [5., 0., 0.],
        },
    };
    for (at, expected) in [(1.2, Choice::Launch), (1.199, Choice::Blocked)] {
        let cue = Cue {
            at,
            side: Hand::Right,
            ..beat()
        };
        assert_eq!(
            plan_scene(&[cue], std::slice::from_ref(&event)).unwrap()[0].choice,
            expected
        );
    }
}
