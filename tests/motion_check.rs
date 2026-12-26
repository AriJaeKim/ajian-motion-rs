//! Analytic fixtures from the public Ajian motion checker smoke suite.
use ajian_motion::check::{CheckError, Kind, Measurements, measure, measure_clip};
use ajian_motion::compose::{Side, ValidatedScene};
use ajian_motion::digits::{LABELS, Pose51, ROW_LEN, carry_digits, index, palm};
use glam::{DQuat, DVec3};
use std::f64::consts::{PI, TAU};

fn clip(mut edit: impl FnMut(&mut Pose51, usize, f64)) -> Measurements {
    let mut poses = vec![Pose51::default(); 61];
    for (i, p) in poses.iter_mut().enumerate() {
        edit(p, i, i as f64 / 30.);
    }
    measure(&poses, 2.).unwrap()
}

fn kinds(m: &Measurements) -> Vec<Kind> {
    m.found.iter().map(|f| f.kind).collect()
}

fn rotate(p: &mut Pose51, id: usize, degrees: f64) {
    p.rotations[index(id).unwrap()] = DQuat::from_rotation_x(degrees.to_radians());
}

#[test]
fn stationary_neutral() {
    let m = clip(|_, _, _| {});
    assert!(m.found.is_empty());
    assert!((m.load - 1.).abs() < 1e-6 && m.stood > 1.8);
    assert_eq!((m.frames, m.fps, m.plants, m.level), (61, 30., 4, 0.002));
    assert_eq!(m.flight, None);
}

#[test]
fn smooth_glide() {
    let m = clip(|p, _, t| p.root_pos.x = 0.015 * (1. - (PI * (t - 0.5).clamp(0., 1.)).cos()));
    assert_eq!(kinds(&m), [Kind::Slide; 4]);
    assert!((m.slide - 0.030).abs() < 0.0001);
    assert!(
        m.found
            .iter()
            .all(|f| f.span == Some([0., 2.]) && f.value == 0.03)
    );
}

#[test]
fn arm_impulse_is_one_pop() {
    let m = clip(|p, i, _| {
        if i == 30 {
            rotate(p, 33, 5.);
        }
    });
    assert_eq!(kinds(&m), [Kind::Pop]);
    assert_eq!(m.found[0].at, 1.);
    assert!(m.found[0].part.unwrap().starts_with("right"));
}

#[test]
fn finger_fold_is_local() {
    let m = clip(|p, _, _| rotate(p, 36, 130.));
    assert_eq!(kinds(&m), [Kind::Fingers]);
    assert_eq!(m.found[0].part, Some("rightIndexProximal"));
    assert_eq!(m.fold, 130.);
    assert!(clip(|p, _, _| rotate(p, 36, 90.)).found.is_empty());
}

#[test]
fn follow_uses_median_world_turn_per_hand() {
    for (hand, label) in [(9, "leftHand"), (35, "rightHand")] {
        for count in [1, 2, 3, 5] {
            let m = clip(|p, _, t| {
                rotate(p, hand, 22.5 * t);
                for d in 0..count {
                    rotate(p, hand + 1 + 3 * d, -22.5 * t);
                }
            });
            if count < 3 {
                assert!(m.found.is_empty());
                continue;
            }
            assert_eq!(kinds(&m), [Kind::Follow]);
            let f = &m.found[0];
            assert_eq!(
                (f.part, f.palm, f.digits, f.value),
                (Some(label), Some(20.25), Some(0.), 20.25)
            );
            let [a, b] = f.span.unwrap();
            assert_eq!(f.at, b);
            assert!((b - a - 0.9).abs() < 1e-6);
        }
    }
}

#[test]
fn lifted_leg_is_out_of_balance() {
    let m = clip(|p, _, _| rotate(p, 69, -30.));
    assert_eq!(kinds(&m), [Kind::Balance]);
    assert!(m.lean >= 0.05);
}

#[test]
fn sinusoidal_sway() {
    let m = clip(|p, _, t| p.root_pos.x = 0.1 * (TAU * t).sin());
    assert!((m.grip - 0.4024).abs() < 0.02);
    assert!(kinds(&m).contains(&Kind::Slide) && kinds(&m).contains(&Kind::Balance));
}

#[test]
fn ballistic_hops() {
    for pull in [1., 2.] {
        let m = clip(|p, _, t| {
            let x = t - 0.7;
            p.root_pos.y += (pull * (2.4 * x - 0.5 * 9.81 * x * x)).max(0.);
        });
        assert_eq!(m.flights, 1);
        assert!((m.flight.unwrap() - pull).abs() < 0.02);
        assert_eq!(kinds(&m).contains(&Kind::Fall), pull == 2.);
    }
}

#[test]
fn isolated_dip() {
    let mut poses = vec![Pose51::default(); 61];
    poses[30].root_pos.y -= 0.012;
    let m = measure(&poses, 12.).unwrap();
    assert_eq!(kinds(&m), [Kind::Dip]);
    assert_eq!((m.dip, m.found[0].at), (0.012, 6.));
}

#[test]
fn isolated_load() {
    let mut poses = vec![Pose51::default(); 9];
    for (i, p) in poses.iter_mut().enumerate() {
        p.root_pos.y += 0.5 * 5. * 9.81 * ((i as f64 - 4.) / 60.).powi(2);
    }
    let m = measure(&poses, 8. / 60.).unwrap();
    assert_eq!(kinds(&m), [Kind::Load]);
    assert_eq!(m.load, 6.);
}

#[test]
fn isolated_grip() {
    let mut poses = vec![Pose51::default(); 9];
    for (i, p) in poses.iter_mut().enumerate() {
        p.root_pos.x = 0.5 * 1.2 * 9.81 * ((i as f64 - 4.) / 200.).powi(2);
    }
    let m = measure(&poses, 8. / 200.).unwrap();
    assert_eq!(kinds(&m), [Kind::Grip]);
    assert_eq!(m.grip, 1.2);
    assert_eq!(m.stood, 0.);
}

#[test]
fn sign_flips_and_nonunit_quaternions_do_not_change_motion() {
    let m = clip(|p, i, _| {
        rotate(p, 36, 70.);
        if i % 2 == 1 {
            for q in &mut p.rotations {
                *q *= -2.;
            }
        }
    });
    assert!(m.found.is_empty());
    assert_eq!(m.fold, 70.);
}

#[test]
fn tiny_quaternions_preserve_unit_rotations_and_finger_warnings() {
    let expected = DQuat::from_xyzw(13., 0., 0., 7.).normalize();
    for scale in [2e-163, f64::from_bits(1)] {
        let q = DQuat::from_xyzw(13. * scale, 0., 0., 7. * scale);
        let mut pose = Pose51::default();
        pose.rotations[0] = q;
        pose.rotations[index(36).unwrap()] = q;
        let world = pose.forward_kinematics().unwrap();
        assert!(world.rotations()[0].abs_diff_eq(expected, 1e-14));
        let m = measure(&[pose; 9], 1.).unwrap();
        assert!((m.fold - (2. * 13_f64.atan2(7.)).to_degrees()).abs() < 0.0001);
        assert!(kinds(&m).contains(&Kind::Fingers));
    }
}

#[test]
fn flight_rounding_overflow_is_rejected() {
    let poses = [0., 0.2, 0.01, 0.01, 0.01, 0.01, 0., 0., 0.].map(|dy| {
        let mut pose = Pose51::default();
        pose.root_pos.y += dy;
        pose
    });
    assert_eq!(
        measure(&poses, 8e-154).unwrap_err(),
        CheckError::NonFiniteMeasurement
    );
}

#[test]
fn malformed_clips_fail_before_analysis() {
    let mut poses = vec![Pose51::default(); 9];
    assert_eq!(measure(&poses[..8], 1.).unwrap_err(), CheckError::TooShort);
    for t in [0., -1., f64::NAN, f64::INFINITY, f64::MIN_POSITIVE] {
        assert_eq!(measure(&poses, t).unwrap_err(), CheckError::InvalidDuration);
    }
    let mut world = poses[0].forward_kinematics().unwrap();
    let before = world;
    for bad in [
        DQuat::from_array([0.; 4]),
        DQuat::NAN,
        DQuat::from_array([f64::INFINITY; 4]),
    ] {
        poses[4].rotations[42] = bad;
        assert_eq!(measure(&poses, 1.).unwrap_err(), CheckError::InvalidPose(4));
        assert!(carry_digits(&mut world, Side::Right, bad).is_none());
        assert_eq!(world, before);
    }
    poses[4] = Pose51::default();
    poses[6].root_pos.x = f64::NAN;
    assert_eq!(measure(&poses, 1.).unwrap_err(), CheckError::InvalidPose(6));
}

#[test]
fn exchange_row_order_and_endpoints() {
    let mut row = [0.; ROW_LEN];
    row[1] = 0.91;
    for w in row[6..].iter_mut().step_by(4) {
        *w = 1.;
    }
    let p = Pose51::from_row(&row);
    assert_eq!(p, Pose51::default());
    assert_eq!(LABELS[index(50).unwrap()], "rightThumbDistal");
    assert_eq!(index(25), None);
    let world = p.forward_kinematics().unwrap();
    for (id, s) in [(9, -1.), (35, 1.)] {
        let hand = world.positions()[index(id).unwrap()];
        assert!(hand.distance(DVec3::new(s * 0.354, 0.919, 0.019)) < 1e-10);
        let thumb = world.positions()[index(id + 15).unwrap()];
        assert!((thumb - hand).distance(DVec3::new(s * 0.031, -0.076, 0.060)) < 1e-10);
    }
}

#[test]
fn late_wrist_edits_preserve_all_thirty_nontrivial_local_channels() {
    let mut start = Pose51::default();
    for (j, q) in start.rotations.iter_mut().enumerate() {
        *q = DQuat::from_rotation_z(j as f64 * 0.01) * DQuat::from_rotation_y(0.17);
    }
    let mut world = start.forward_kinematics().unwrap();
    for i in 0..61 {
        for side in [Side::Left, Side::Right] {
            let before = world;
            let q = DQuat::from_rotation_x(i as f64 * 0.02) * DQuat::from_rotation_z(0.4);
            carry_digits(&mut world, side, q).unwrap();
            let h = palm(side);
            assert!(world.rotations()[h].dot(q).abs() > 0.999999);
            for j in 0..51 {
                if !(h..=h + 15).contains(&j) {
                    assert_eq!(world.rotations()[j], before.rotations()[j]);
                    assert_eq!(world.positions()[j], before.positions()[j]);
                }
            }
        }
        let local = world.to_local();
        let rebuilt = local.forward_kinematics().unwrap();
        for j in (9..24).chain(28..43) {
            assert!(local.rotations[j].dot(start.rotations[j]).abs() > 0.9999);
            assert!(rebuilt.positions()[j].distance(world.positions()[j]) < 1e-10);
        }
    }
}

#[test]
fn composed_wrist_overlays_keep_fingers_attached() {
    for (side, hand) in [("left", 9), ("right", 35)] {
        for event in [
            format!(r#""kind":"wave","side":"{side}","size":0.85"#),
            format!(r#""kind":"arm","side":"{side}","lift":55,"bend":55"#),
            format!(r#""kind":"walk","side":"{side}","count":4"#),
            r#""kind":"squat","depth":0.31"#.to_string(),
        ] {
            let json = format!(
                r#"{{"label":"follow","seconds":3.3,"events":[
            {{"at":0.4,"duration":2.4,{event}}},
            {{"kind":"rotate","joint":{hand},"at":0.7,"duration":1.1,"xyz":[8,3,2]}}]}}"#
            );
            let scene = ValidatedScene::from_json(&json).unwrap();
            for fps in [21, 30] {
                let clip = scene.compile_clip(fps).unwrap();
                let m = measure_clip(&clip).unwrap();
                assert!(
                    !m.found
                        .iter()
                        .any(|f| matches!(f.kind, Kind::Fingers | Kind::Follow))
                );
                for frame in &clip.poses {
                    let p = Pose51::from(frame).forward_kinematics().unwrap().to_local();
                    for j in (9..24).chain(28..43) {
                        assert!(p.rotations[j].w.abs() > 0.9999);
                    }
                }
            }
        }
    }
}

#[test]
fn fingertip_travel_counts_even_when_the_last_joint_is_stationary() {
    let m = clip(|p, i, _| {
        if i == 30 {
            rotate(p, 12, 90.);
        }
    });
    assert_eq!(kinds(&m), [Kind::Pop]);
    assert_eq!(m.found[0].part, Some("leftIndexDistal"));
    assert_eq!(m.found[0].at, 1.);
}

#[test]
fn landing_filter_requires_a_persistent_change_on_the_same_leg() {
    let transient = clip(|p, i, _| {
        if i == 30 {
            rotate(p, 69, -10.);
        }
    });
    assert!(kinds(&transient).contains(&Kind::Pop));
    let lasting = clip(|p, i, _| {
        if i >= 30 {
            rotate(p, 69, -10.);
        }
    });
    assert!(!kinds(&lasting).contains(&Kind::Pop));
    let other_leg = clip(|p, i, _| {
        if i >= 30 {
            rotate(p, 69, -10.);
        }
        if i == 30 {
            rotate(p, 83, -10.);
        }
    });
    assert!(
        other_leg
            .found
            .iter()
            .any(|f| f.kind == Kind::Pop && f.part.unwrap().starts_with("right"))
    );
}

#[test]
fn brief_and_unbounded_airborne_intervals_do_not_count_as_flights() {
    let m = clip(|p, i, _| {
        if i < 6 || (25..29).contains(&i) || i >= 55 {
            p.root_pos.y += 0.02;
        }
    });
    assert_eq!((m.flights, m.flight), (0, None));
}

#[test]
fn both_hands_report_their_own_worst_interval() {
    let m = clip(|p, _, t| {
        for hand in [9, 35] {
            let angle = if hand == 9 {
                t.min(1.) * 45.
            } else {
                (t - 1.).max(0.) * 45.
            };
            rotate(p, hand, angle);
            for d in 0..5 {
                rotate(p, hand + 1 + 3 * d, -angle);
            }
        }
    });
    let warnings: Vec<_> = m.found.iter().filter(|f| f.kind == Kind::Follow).collect();
    assert_eq!(warnings.len(), 2);
    assert_eq!(warnings[0].part, Some("leftHand"));
    assert_eq!(warnings[1].part, Some("rightHand"));
    assert!(warnings[0].at < warnings[1].at);
}

#[test]
fn body_adapter_preserves_world_hand_turns_and_authored_curls() {
    use ajian_motion::{
        JointId, Pose,
        rig::{RestRig, forward_kinematics},
    };
    let mut extended = Pose51::default();
    for i in (9..24).chain(28..43) {
        extended.rotations[i] = DQuat::from_rotation_x(i as f64 * 0.012);
    }
    let authored = extended;
    let rig = RestRig::default();
    for frame in 0..61 {
        let mut body = Pose::default();
        for j in JointId::ALL {
            let a = frame as f32 * 0.001 * j as usize as f32;
            body.set_rot(
                j,
                glam::Quat::from_rotation_x(a) * glam::Quat::from_rotation_y(a * 0.3),
            );
        }
        extended.set_body(&body);
        let world = extended.forward_kinematics().unwrap();
        let (_, reference) = forward_kinematics(&rig, &body);
        for (j, side) in [
            (JointId::LeftHand, Side::Left),
            (JointId::RightHand, Side::Right),
        ] {
            let q = world.rotations()[palm(side)];
            assert!(q.dot(reference[j as usize].as_dquat()).abs() > 0.9999);
        }
        let local = world.to_local();
        for i in (9..24).chain(28..43) {
            assert!(local.rotations[i].dot(authored.rotations[i]).abs() > 0.9999);
        }
    }
}
