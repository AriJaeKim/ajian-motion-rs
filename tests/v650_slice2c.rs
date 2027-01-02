//! Comprehensive unit & property test suite for v6.5.0 Slice 2C:
//! - `Detail::Body` vs `Detail::Full` parity on `stride::{generate_with_detail, route_with_detail, cycle_with_detail}`
//! - `stride::Cycle` wrap continuity (`C^0`/`C^1`/`C^2`), `CycleRootMode`, `CycleSpec`, `tile()` + `check::measure`
//! - `Cycle::sample` exactness, periodicity, advancing progression, and NaN/Inf/extreme fuzzing
//! - `Held<T>` bit-for-bit parity and per-field invalidation across every single field of
//!   `GaitParams`/`GaitSteadyInput`, `StairParams`, `JumpParams`, and `VaultParams`.

use core::f32::consts::TAU;

use ajian_motion::check::{self, Kind};
use ajian_motion::digits::{BODY_PACKED_INDICES, JOINTS, Pose51};
use ajian_motion::gait::{GaitMemo, GaitParams, evaluate_gait, evaluate_gait_held};
use ajian_motion::skills::{
    JumpKind, JumpMemo, JumpParams, LadderCoordination, LadderParams, SeatedArmPose, SeatingParams,
    StairMemo, StairParams, VaultMemo, VaultParams, VaultStyle, sample_jump, sample_jump_held,
    sample_stair_phase, sample_stair_phase_held, sample_vault, sample_vault_held,
};
use ajian_motion::stride::{
    Cycle, CycleRootMode, CycleSpec, course::Gait, cycle, cycle_spec, cycle_with_detail, generate,
    generate_with_detail, route, route_with_detail,
};
use ajian_motion::{Detail, Held};
use glam::{DQuat, DVec3};

fn is_digit_index(i: usize) -> bool {
    (9..=23).contains(&i) || (28..=42).contains(&i)
}

fn assert_pose51_valid(p: &Pose51, label: &str) {
    assert!(
        p.root_pos.is_finite(),
        "{label}: non-finite root_pos {:?}",
        p.root_pos
    );
    for (j, q) in p.rotations.iter().enumerate() {
        assert!(q.is_finite(), "{label}: non-finite quat at joint {j}");
        let err = (q.length() - 1.0).abs();
        assert!(err < 1e-9, "{label}: joint {j} unit norm error {err}");
    }
    assert!(
        p.forward_kinematics().is_some(),
        "{label}: forward_kinematics() failed"
    );
}

fn assert_body_parity(full: &[Pose51], body: &[Pose51], exact_root: bool, label: &str) {
    assert_eq!(full.len(), body.len(), "{label}: frame count mismatch");
    let mut full_digits_active = false;
    for (f_idx, (pf, pb)) in full.iter().zip(body.iter()).enumerate() {
        if exact_root {
            assert_eq!(
                pb.root_pos, pf.root_pos,
                "{label} frame {f_idx}: root_pos mismatch"
            );
        } else {
            let root_err = (pb.root_pos - pf.root_pos).length();
            assert!(
                root_err < 1e-3,
                "{label} frame {f_idx}: sprint root_pos delta {root_err:.6} >= 1e-3"
            );
        }
        for &j in &BODY_PACKED_INDICES {
            assert_eq!(
                pb.rotations[j], pf.rotations[j],
                "{label} frame {f_idx} body joint {j} mismatch"
            );
        }
        for j in 0..JOINTS {
            if is_digit_index(j) {
                assert_eq!(
                    pb.rotations[j],
                    DQuat::IDENTITY,
                    "{label} frame {f_idx} digit {j} should be identity under Detail::Body"
                );
                if (pf.rotations[j].dot(DQuat::IDENTITY).abs() - 1.0).abs() > 1e-4 {
                    full_digits_active = true;
                }
            }
        }
    }
    assert!(
        full_digits_active,
        "{label}: expected Detail::Full to articulate digits"
    );
}

fn assert_cycle_wrap_c1(c: &Cycle, label: &str) {
    let m = c.loop_frames().len();
    assert!(m >= 12, "{label}: loop must have at least 12 frames");
    assert_eq!(c.frames.len(), m + 1);
    assert!((c.period_s - (m as f64) / c.hz).abs() < 1e-12);

    let dt = 1.0 / c.hz;
    let f0 = &c.frames[0];
    let f1 = &c.frames[1];
    let fm_prev = &c.frames[m - 1];
    let fm = &c.frames[m];

    assert_pose51_valid(f0, &format!("{label} frame 0"));
    assert_pose51_valid(fm, &format!("{label} frame M"));

    // Exact C^0 closure on rotations (same hemisphere) and root translation mode.
    for j in 0..JOINTS {
        let dot_end = f0.rotations[j].dot(fm.rotations[j]);
        assert!(
            dot_end > 1.0 - 1e-9,
            "{label} joint {j}: endpoint hemisphere mismatch dot={dot_end}"
        );
        let dot_prev = fm_prev.rotations[j].dot(f0.rotations[j]);
        assert!(
            dot_prev > 0.0,
            "{label} joint {j}: wrap sign flip between M-1 and 0 (dot={dot_prev})"
        );
    }

    match c.root_mode {
        CycleRootMode::InPlace => {
            assert_eq!(
                f0.root_pos, fm.root_pos,
                "{label}: InPlace root_pos must close exactly"
            );
        }
        CycleRootMode::Advancing => {
            let err = (fm.root_pos - f0.root_pos - c.cycle_translation_m).length();
            assert!(err < 1e-12, "{label}: Advancing root_pos closure err={err}");
        }
    }

    // C^1/C^2 velocity & acceleration wrap continuity across the seam (M-2, M-1, 0, 1, 2).
    let fm_prev2 = &c.frames[m - 2];
    let f2 = &c.frames[2];
    let v_m2 = (fm_prev.root_pos - fm_prev2.root_pos) / dt;
    let v_left = (fm.root_pos - fm_prev.root_pos) / dt;
    let v_right = (f1.root_pos - f0.root_pos) / dt;
    let v_p1 = (f2.root_pos - f1.root_pos) / dt;
    let pos_dv_seam = (v_right - v_left).length();
    let pos_dv_expected = 0.5 * ((v_left - v_m2) + (v_p1 - v_right));
    let pos_seam_residual = ((v_right - v_left) - pos_dv_expected).length();
    assert!(
        pos_dv_seam < 0.35 && pos_seam_residual < 0.15,
        "{label}: root velocity seam jump {pos_dv_seam:.4} m/s (residual {pos_seam_residual:.4})"
    );

    let ang_vel = |a: DQuat, b: DQuat| -> DVec3 {
        let dq = a.inverse() * b;
        let dq = if dq.w < 0.0 { -dq } else { dq };
        DVec3::new(dq.x, dq.y, dq.z) * (2.0 / dt)
    };
    for j in 0..JOINTS {
        let w_left = ang_vel(fm_prev.rotations[j], fm.rotations[j]);
        let w_right = ang_vel(f0.rotations[j], f1.rotations[j]);
        let seam_dv = (w_right - w_left).length();

        let mut max_interior_dv = 0.0_f64;
        for i in 1..m {
            let w_prev = ang_vel(c.frames[i - 1].rotations[j], c.frames[i].rotations[j]);
            let w_next = ang_vel(c.frames[i].rotations[j], c.frames[i + 1].rotations[j]);
            max_interior_dv = max_interior_dv.max((w_next - w_prev).length());
        }
        assert!(
            seam_dv <= (max_interior_dv * 1.25 + 0.25).max(0.5),
            "{label} joint {j}: angular velocity seam jump {seam_dv:.4} rad/s exceeds interior max {max_interior_dv:.4}",
        );
    }
}

#[test]
fn stride_detail_body_matches_full_on_generate_route_and_cycle() {
    // 1. generate_with_detail: Walk, Run, Sprint, and turning Walk.
    for (idx, (gait, speed, turn, exact_root, label)) in [
        (Gait::Walk, 1.18, 0.0, true, "generate Walk"),
        (Gait::Walk, 1.25, 40.0, true, "generate Walk turn"),
        (Gait::Run, 2.80, 0.0, true, "generate Run"),
        (Gait::Sprint, 4.80, 0.0, false, "generate Sprint"),
    ]
    .into_iter()
    .enumerate()
    {
        let explicit_full =
            generate_with_detail(gait, speed, 1.6, turn, 244, Detail::Full).expect("generate Full");
        if idx == 0 {
            let default_full = generate(gait, speed, 1.6, turn, 244).expect("generate default");
            assert_eq!(default_full, explicit_full);
        }

        let body =
            generate_with_detail(gait, speed, 1.6, turn, 244, Detail::Body).expect("generate Body");
        assert_body_parity(&explicit_full, &body, exact_root, label);
    }

    // 2. route_with_detail (non-sprint speed transition + turn, both lead sides).
    let levels = [(1.15, 0.6), (2.55, 0.6)];
    let turns = [(0.0, 0.0), (1.0, 25.0)];
    for left_lead in [false, true] {
        let explicit_full = route_with_detail(&levels, &turns, 0.5, 99, left_lead, Detail::Full)
            .expect("route Full");
        if !left_lead {
            let default_full = route(&levels, &turns, 0.5, 99, left_lead).expect("route default");
            assert_eq!(default_full, explicit_full);
        }

        let body = route_with_detail(&levels, &turns, 0.5, 99, left_lead, Detail::Body)
            .expect("route Body");
        assert_body_parity(
            &explicit_full,
            &body,
            true,
            if left_lead {
                "route left_lead"
            } else {
                "route right_lead"
            },
        );
    }

    // 3. cycle_with_detail: Walk, Run, Sprint.
    for (idx, (gait, speed, exact_root, label)) in [
        (Gait::Walk, 1.20, true, "cycle Walk"),
        (Gait::Run, 2.80, true, "cycle Run"),
        (Gait::Sprint, 4.80, false, "cycle Sprint"),
    ]
    .into_iter()
    .enumerate()
    {
        let explicit_full =
            cycle_with_detail(gait, speed, 1, 244, Detail::Full).expect("cycle Full");
        if idx == 0 {
            let default_full = cycle(gait, speed, 1, 244).expect("cycle default");
            assert_eq!(default_full, explicit_full);
        }

        let body = cycle_with_detail(gait, speed, 1, 244, Detail::Body).expect("cycle Body");
        assert_eq!(body.period_s, explicit_full.period_s);
        assert_eq!(body.hz, explicit_full.hz);
        assert_body_parity(&explicit_full.frames, &body.frames, exact_root, label);
    }

    // 4. LadderClimb cycle_spec: Full applies analytical rung grip, Body skips digits.
    let ladder_spec = CycleSpec::LadderClimb {
        params: LadderParams::default(),
        cycles: 1,
    };
    let ladder_full =
        cycle_spec(&ladder_spec, 60, CycleRootMode::InPlace, Detail::Full).expect("ladder full");
    let ladder_body =
        cycle_spec(&ladder_spec, 60, CycleRootMode::InPlace, Detail::Body).expect("ladder body");
    assert_body_parity(
        &ladder_full.frames,
        &ladder_body.frames,
        true,
        "cycle LadderClimb",
    );
}

#[test]
fn stride_cycle_zero_seam_discontinuity_and_tiled_check_measure() {
    let cases: [(&str, CycleSpec, u32); 10] = [
        (
            "FittedStride Walk 1.2",
            CycleSpec::FittedStride {
                gait: Gait::Walk,
                speed_mps: 1.2,
                cycles: 1,
                seed: 244,
                left_lead: false,
            },
            60,
        ),
        (
            "FittedStride Walk 1.2 2cyc left",
            CycleSpec::FittedStride {
                gait: Gait::Walk,
                speed_mps: 1.2,
                cycles: 2,
                seed: 17,
                left_lead: true,
            },
            60,
        ),
        (
            "FittedStride Run 2.8",
            CycleSpec::FittedStride {
                gait: Gait::Run,
                speed_mps: 2.8,
                cycles: 1,
                seed: 244,
                left_lead: false,
            },
            60,
        ),
        (
            "FittedStride Sprint 4.8",
            CycleSpec::FittedStride {
                gait: Gait::Sprint,
                speed_mps: 4.8,
                cycles: 1,
                seed: 244,
                left_lead: false,
            },
            60,
        ),
        (
            "RealtimeGait Walk",
            CycleSpec::RealtimeGait {
                params: GaitParams::default(),
                speed_mps: 1.35,
                cycles: 1,
            },
            60,
        ),
        (
            "RealtimeGait Run",
            CycleSpec::RealtimeGait {
                params: GaitParams::default(),
                speed_mps: 3.1,
                cycles: 1,
            },
            90,
        ),
        (
            "Stairs Ascent",
            CycleSpec::Stairs {
                params: StairParams::default(),
                cycles: 1,
            },
            60,
        ),
        (
            "CrouchMove",
            CycleSpec::CrouchMove {
                crouch_01: 0.75,
                cycles: 1,
            },
            60,
        ),
        (
            "LadderClimb",
            CycleSpec::LadderClimb {
                params: LadderParams {
                    coordination: LadderCoordination::Diagonal,
                    ..LadderParams::default()
                },
                cycles: 1,
            },
            60,
        ),
        (
            "SeatedIdle",
            CycleSpec::SeatedIdle {
                params: SeatingParams {
                    arm_pose: SeatedArmPose::Lap,
                    ..SeatingParams::default()
                },
                cycles: 1,
            },
            60,
        ),
    ];

    for (name, spec, hz) in cases {
        for mode in [CycleRootMode::InPlace, CycleRootMode::Advancing] {
            let label = format!("{name} ({mode:?})");
            let c = cycle_spec(&spec, hz, mode, Detail::Full).expect(&label);
            assert_cycle_wrap_c1(&c, &label);

            // Tile 3 consecutive loops and verify zero Kind::Pop at loop seams T and 2T.
            let tiled = c.tile(3);
            let m = c.loop_frames().len();
            assert_eq!(tiled.len(), 3 * m + 1);
            let total_s = 3.0 * c.period_s;
            let meas = check::measure(&tiled, total_s).expect("check::measure on tiled cycle");

            let seam_pops: Vec<_> = meas
                .found
                .iter()
                .filter(|f| {
                    f.kind == Kind::Pop
                        && ((f.at - c.period_s).abs() <= 0.06
                            || (f.at - 2.0 * c.period_s).abs() <= 0.06)
                })
                .collect();
            assert!(
                seam_pops.is_empty(),
                "{label}: found Kind::Pop at loop seam(s) T={:.3}, 2T={:.3}: {seam_pops:?}",
                c.period_s,
                2.0 * c.period_s
            );
        }
    }
}

#[test]
fn stride_cycle_sample_exactness_root_modes_c1_and_fuzz() {
    let spec = CycleSpec::FittedStride {
        gait: Gait::Walk,
        speed_mps: 1.25,
        cycles: 1,
        seed: 77,
        left_lead: false,
    };

    let c_inplace =
        cycle_spec(&spec, 60, CycleRootMode::InPlace, Detail::Full).expect("inplace cycle");
    let c_adv =
        cycle_spec(&spec, 60, CycleRootMode::Advancing, Detail::Full).expect("advancing cycle");

    assert!(c_inplace.cycle_translation_m.z > 0.8);
    assert!((c_inplace.cycle_translation_m - c_adv.cycle_translation_m).length() < 1e-12);

    // Exact knot reproduction at every frame i / hz.
    for (i, expected) in c_inplace.frames.iter().enumerate() {
        let sampled = c_inplace.sample((i as f64) / c_inplace.hz);
        assert!((sampled.root_pos - expected.root_pos).length() < 1e-12);
        for j in 0..JOINTS {
            assert!(sampled.rotations[j].dot(expected.rotations[j]).abs() > 1.0 - 1e-12);
        }
    }

    // Periodicity for InPlace and linear progression for Advancing across positive & negative wraps.
    let probe_t = 0.37 * c_inplace.period_s;
    let base_ip = c_inplace.sample(probe_t);
    let base_adv = c_adv.sample(probe_t);
    for k in [-3_i32, -1, 1, 2, 5] {
        let t = probe_t + f64::from(k) * c_inplace.period_s;
        let s_ip = c_inplace.sample(t);
        assert!((s_ip.root_pos - base_ip.root_pos).length() < 1e-9);
        for j in 0..JOINTS {
            assert!(s_ip.rotations[j].dot(base_ip.rotations[j]).abs() > 1.0 - 1e-9);
        }

        let s_adv = c_adv.sample(t);
        let expected_root = base_adv.root_pos + c_adv.cycle_translation_m * f64::from(k);
        assert!(
            (s_adv.root_pos - expected_root).length() < 1e-9,
            "advancing shift mismatch at k={k}"
        );
        for j in 0..JOINTS {
            assert!(s_adv.rotations[j].dot(base_adv.rotations[j]).abs() > 1.0 - 1e-9);
        }
    }

    // C^1 continuity of Cycle::sample across t = 0 and t = period_s.
    let eps = 1e-4_f64;
    for seam in [0.0, c_adv.period_s, -c_adv.period_s] {
        let pl = c_adv.sample(seam - eps);
        let pm = c_adv.sample(seam);
        let pr = c_adv.sample(seam + eps);
        let vl = (pm.root_pos - pl.root_pos) / eps;
        let vr = (pr.root_pos - pm.root_pos) / eps;
        assert!(
            (vr - vl).length() < 0.35,
            "sample root velocity jump at seam {seam}: vl={vl:?} vr={vr:?}"
        );
    }

    // Fuzz NaN, Inf, huge, negative, and subnormal timestamps -> always finite & unit quats.
    for t in [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::MAX,
        f64::MIN,
        1e30,
        -1e30,
        1e-300,
        -0.0,
        0.0,
    ] {
        assert_pose51_valid(&c_inplace.sample(t), &format!("inplace sample({t})"));
        assert_pose51_valid(&c_adv.sample(t), &format!("advancing sample({t})"));
    }

    // Validation rejects invalid cycle requests cleanly.
    assert!(cycle(Gait::Walk, f64::NAN, 1, 0).is_err());
    assert!(cycle(Gait::Walk, f64::INFINITY, 1, 0).is_err());
    assert!(cycle(Gait::Walk, 0.2, 1, 0).is_err());
    assert!(cycle(Gait::Walk, 1.2, 0, 0).is_err());
    assert!(cycle(Gait::Walk, 1.2, 99, 0).is_err());
    assert!(cycle_spec(&spec, 23, CycleRootMode::InPlace, Detail::Full).is_err());
    assert!(cycle_spec(&spec, 241, CycleRootMode::InPlace, Detail::Full).is_err());

    // Static SeatedIdle (breath_rate_hz = 0.0) works; tiny positive rate rejected cleanly.
    let static_seat = cycle_spec(
        &CycleSpec::SeatedIdle {
            params: SeatingParams {
                breath_rate_hz: 0.0,
                ..SeatingParams::default()
            },
            cycles: 1,
        },
        60,
        CycleRootMode::InPlace,
        Detail::Body,
    )
    .expect("static seated idle cycle");
    assert_cycle_wrap_c1(&static_seat, "static SeatedIdle");
    assert!(
        cycle_spec(
            &CycleSpec::SeatedIdle {
                params: SeatingParams {
                    breath_rate_hz: 0.01,
                    ..SeatingParams::default()
                },
                cycles: 1,
            },
            60,
            CycleRootMode::InPlace,
            Detail::Body,
        )
        .is_err()
    );

    // Tile with 0 repeats returns empty buffer safely.
    assert!(c_inplace.tile(0).is_empty());
}

#[test]
fn held_memos_bit_parity_and_invalidation_on_every_parameter_field() {
    // -------------------------------------------------------------------------
    // 1. GaitMemo / evaluate_gait_held (all 11 GaitParams fields + speed + turn = 13 fields)
    // -------------------------------------------------------------------------
    let base_gait = GaitParams::default();
    let mut gait_held: Held<GaitMemo> = Held::new();
    for i in 0..64 {
        let phase = (i as f32) * (TAU / 64.0);
        assert_eq!(
            evaluate_gait(&base_gait, phase, 2.25, 0.15),
            evaluate_gait_held(&base_gait, phase, 2.25, 0.15, &mut gait_held)
        );
    }
    assert_eq!((gait_held.misses(), gait_held.hits()), (1, 63));

    let gait_mutations: [(&str, GaitParams, f32, f32); 13] = [
        (
            "run_start_speed_mps",
            GaitParams {
                run_start_speed_mps: 1.75,
                ..base_gait
            },
            2.25,
            0.15,
        ),
        (
            "run_full_speed_mps",
            GaitParams {
                run_full_speed_mps: 3.1,
                ..base_gait
            },
            2.25,
            0.15,
        ),
        (
            "max_speed_mps",
            GaitParams {
                max_speed_mps: 4.5,
                ..base_gait
            },
            2.25,
            0.15,
        ),
        (
            "full_walk_speed_mps",
            GaitParams {
                full_walk_speed_mps: 0.85,
                ..base_gait
            },
            2.25,
            0.15,
        ),
        (
            "stride_scale",
            GaitParams {
                stride_scale: 1.15,
                ..base_gait
            },
            2.25,
            0.15,
        ),
        (
            "arm_swing_scale",
            GaitParams {
                arm_swing_scale: 0.85,
                ..base_gait
            },
            2.25,
            0.15,
        ),
        (
            "settle_omega_rad_s",
            GaitParams {
                settle_omega_rad_s: 10.5,
                ..base_gait
            },
            2.25,
            0.15,
        ),
        (
            "settle_pitch_gain",
            GaitParams {
                settle_pitch_gain: 0.08,
                ..base_gait
            },
            2.25,
            0.15,
        ),
        (
            "settle_roll_gain",
            GaitParams {
                settle_roll_gain: 0.07,
                ..base_gait
            },
            2.25,
            0.15,
        ),
        (
            "settle_max_pitch_rad",
            GaitParams {
                settle_max_pitch_rad: 0.35,
                ..base_gait
            },
            2.25,
            0.15,
        ),
        (
            "settle_max_roll_rad",
            GaitParams {
                settle_max_roll_rad: 0.22,
                ..base_gait
            },
            2.25,
            0.15,
        ),
        ("speed_mps", base_gait, 2.30, 0.15),
        ("turn_rad_s", base_gait, 2.25, -0.15),
    ];
    for (field, p, spd, turn) in gait_mutations {
        let mut h: Held<GaitMemo> = Held::new();
        assert_eq!(
            evaluate_gait(&base_gait, 0.7, 2.25, 0.15),
            evaluate_gait_held(&base_gait, 0.7, 2.25, 0.15, &mut h)
        );
        assert_eq!(h.misses(), 1);
        assert_eq!(
            evaluate_gait(&p, 0.7, spd, turn),
            evaluate_gait_held(&p, 0.7, spd, turn, &mut h),
            "GaitMemo parity failed for field {field}"
        );
        assert_eq!(
            h.misses(),
            2,
            "GaitMemo failed to invalidate on field {field}"
        );
    }

    // -------------------------------------------------------------------------
    // 2. StairMemo / sample_stair_phase_held (all 8 StairParams fields)
    // -------------------------------------------------------------------------
    let base_stair = StairParams::default();
    let mut stair_held: Held<StairMemo> = Held::new();
    for i in 0..64 {
        let phase = (i as f32) / 64.0;
        assert_eq!(
            sample_stair_phase(&base_stair, phase),
            sample_stair_phase_held(&base_stair, phase, &mut stair_held)
        );
    }
    assert_eq!((stair_held.misses(), stair_held.hits()), (1, 63));

    let stair_mutations: [(&str, StairParams); 8] = [
        (
            "tread_m",
            StairParams {
                tread_m: 0.35,
                ..base_stair
            },
        ),
        (
            "rise_m",
            StairParams {
                rise_m: -0.176,
                ..base_stair
            },
        ),
        (
            "speed_mps",
            StairParams {
                speed_mps: 1.6,
                ..base_stair
            },
        ),
        (
            "run_blend",
            StairParams {
                run_blend: 0.5,
                ..base_stair
            },
        ),
        (
            "skip",
            StairParams {
                skip: 2,
                ..base_stair
            },
        ),
        (
            "left_lead",
            StairParams {
                left_lead: false,
                ..base_stair
            },
        ),
        (
            "assertive",
            StairParams {
                assertive: 0.3,
                ..base_stair
            },
        ),
        (
            "emphasis",
            StairParams {
                emphasis: 0.75,
                ..base_stair
            },
        ),
    ];
    for (field, p) in stair_mutations {
        let mut h: Held<StairMemo> = Held::new();
        assert_eq!(
            sample_stair_phase(&base_stair, 0.3),
            sample_stair_phase_held(&base_stair, 0.3, &mut h)
        );
        assert_eq!(
            sample_stair_phase(&p, 0.3),
            sample_stair_phase_held(&p, 0.3, &mut h),
            "StairMemo parity failed for field {field}"
        );
        assert_eq!(
            h.misses(),
            2,
            "StairMemo failed to invalidate on field {field}"
        );
    }

    // -------------------------------------------------------------------------
    // 3. JumpMemo / sample_jump_held (all 10 JumpParams fields)
    // -------------------------------------------------------------------------
    let base_jump = JumpParams::default();
    let mut jump_held: Held<JumpMemo> = Held::new();
    for i in 0..64 {
        let t = -0.35 + (i as f32) * 0.02;
        assert_eq!(
            sample_jump(&base_jump, t),
            sample_jump_held(&base_jump, t, &mut jump_held)
        );
    }
    assert_eq!((jump_held.misses(), jump_held.hits()), (1, 63));

    let jump_mutations: [(&str, JumpParams); 10] = [
        (
            "kind",
            JumpParams {
                kind: JumpKind::Stride,
                ..base_jump
            },
        ),
        (
            "height_m",
            JumpParams {
                height_m: 0.30,
                ..base_jump
            },
        ),
        (
            "drop_m",
            JumpParams {
                drop_m: 0.40,
                ..base_jump
            },
        ),
        (
            "speed_mps",
            JumpParams {
                speed_mps: 4.5,
                ..base_jump
            },
        ),
        (
            "advance_m",
            JumpParams {
                advance_m: 0.25,
                ..base_jump
            },
        ),
        (
            "before_s",
            JumpParams {
                before_s: 1.1,
                ..base_jump
            },
        ),
        (
            "after_s",
            JumpParams {
                after_s: 1.3,
                ..base_jump
            },
        ),
        (
            "arm",
            JumpParams {
                arm: 1.15,
                ..base_jump
            },
        ),
        (
            "energy",
            JumpParams {
                energy: 1.2,
                ..base_jump
            },
        ),
        (
            "hz",
            JumpParams {
                hz: 120,
                ..base_jump
            },
        ),
    ];
    for (field, p) in jump_mutations {
        let mut h: Held<JumpMemo> = Held::new();
        assert_eq!(
            sample_jump(&base_jump, 0.12),
            sample_jump_held(&base_jump, 0.12, &mut h)
        );
        assert_eq!(
            sample_jump(&p, 0.12),
            sample_jump_held(&p, 0.12, &mut h),
            "JumpMemo parity failed for field {field}"
        );
        assert_eq!(
            h.misses(),
            2,
            "JumpMemo failed to invalidate on field {field}"
        );
    }

    // -------------------------------------------------------------------------
    // 4. VaultMemo / sample_vault_held (all 9 VaultParams fields)
    // -------------------------------------------------------------------------
    let base_vault = VaultParams::default();
    let mut vault_held: Held<VaultMemo> = Held::new();
    for i in 0..64 {
        let u = -0.2 + (i as f32) * 0.02;
        assert_eq!(
            sample_vault(&base_vault, u),
            sample_vault_held(&base_vault, u, &mut vault_held)
        );
    }
    assert_eq!((vault_held.misses(), vault_held.hits()), (1, 63));

    let vault_mutations: [(&str, VaultParams); 9] = [
        (
            "height_m",
            VaultParams {
                height_m: 0.95,
                ..base_vault
            },
        ),
        (
            "depth_m",
            VaultParams {
                depth_m: 0.30,
                ..base_vault
            },
        ),
        (
            "style",
            VaultParams {
                style: VaultStyle::Double,
                ..base_vault
            },
        ),
        (
            "speed_mps",
            VaultParams {
                speed_mps: 2.8,
                ..base_vault
            },
        ),
        (
            "exit_speed_mps",
            VaultParams {
                exit_speed_mps: 3.1,
                ..base_vault
            },
        ),
        (
            "left",
            VaultParams {
                left: true,
                ..base_vault
            },
        ),
        (
            "exchange",
            VaultParams {
                exchange: true,
                ..base_vault
            },
        ),
        (
            "arm",
            VaultParams {
                arm: 1.15,
                ..base_vault
            },
        ),
        (
            "energy",
            VaultParams {
                energy: 0.85,
                ..base_vault
            },
        ),
    ];
    for (field, p) in vault_mutations {
        let mut h: Held<VaultMemo> = Held::new();
        assert_eq!(
            sample_vault(&base_vault, 0.45),
            sample_vault_held(&base_vault, 0.45, &mut h)
        );
        assert_eq!(
            sample_vault(&p, 0.45),
            sample_vault_held(&p, 0.45, &mut h),
            "VaultMemo parity failed for field {field}"
        );
        assert_eq!(
            h.misses(),
            2,
            "VaultMemo failed to invalidate on field {field}"
        );
    }

    // -0.0 == +0.0 and distinct NaN payloads hit steady cache without thrashing.
    let mut nan_held: Held<GaitMemo> = Held::new();
    let p_zero = evaluate_gait_held(&base_gait, 0.2, 0.0, -0.0, &mut nan_held);
    let p_neg_zero = evaluate_gait_held(&base_gait, 0.2, -0.0, 0.0, &mut nan_held);
    assert_eq!(p_zero, p_neg_zero);
    assert_eq!((nan_held.misses(), nan_held.hits()), (1, 1));

    let nan_a = f32::from_bits(0x7fc0_0001);
    let nan_b = f32::from_bits(0x7fff_4321);
    let p_nan_a = evaluate_gait_held(&base_gait, 0.2, nan_a, nan_a, &mut nan_held);
    let p_nan_b = evaluate_gait_held(&base_gait, 0.2, nan_b, nan_b, &mut nan_held);
    assert_eq!(p_nan_a, p_nan_b);
    assert_eq!((nan_held.misses(), nan_held.hits()), (2, 2));
}
