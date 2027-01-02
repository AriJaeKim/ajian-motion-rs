//! Zero-external-dependency timing and heap-allocation smoke benchmark for
//! `ajian-motion`.
//!
//! Exercises `evaluate_gait` / `evaluate_gait_held`, `evaluate_gesture`,
//! `ValidatedScene::evaluate_pose`, body and digit FK (`Detail::Full` vs `Detail::Body`),
//! `carry_digits`, `gesture_pose::apply_with_detail`, `retarget_pose` / `retarget_pose_held`,
//! Slice 1 & 2 analytical skills (`Held<T>` vs uncached), `stride::Cycle::sample`, and
//! `export_bvh` over 10,000 measured iterations each and reports median ns/eval plus exact
//! heap allocation counts.

use std::alloc::{GlobalAlloc, Layout, System};
use std::f32::consts::TAU;
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use ajian_motion::bvh::{BvhConfig, export_bvh};
use ajian_motion::compose::{EventKind, MotionEvent, Scene, Side, ValidatedScene};
use ajian_motion::conversational_hands::Cue;
use ajian_motion::digits::{Pose51, apply_analytical_grip, carry_digits};
use ajian_motion::gait::{GaitMemo, GaitParams, evaluate_gait, evaluate_gait_held};
use ajian_motion::gesture_pose::{apply_with_detail, plan_scene};
use ajian_motion::gestures::{GestureKind, evaluate_gesture};
use ajian_motion::retarget::{
    RETARGET_KEY_WORDS, RetargetMemo, RetargetOptions, TargetRig, retarget_pose, retarget_pose_held,
};
use ajian_motion::rig::{RestRig, forward_kinematics};
use ajian_motion::skills::{
    DoorMemo, DoorOpenParams, JumpMemo, JumpParams, LadderMemo, LadderParams, PickupMemo,
    PickupParams, SeatingMemo, SeatingParams, SlopeAdaptParams, SlopeMemo, StairMemo, StairParams,
    VaultMemo, VaultParams, adapt_pose_to_terrain_held, sample_door_open_held, sample_jump,
    sample_jump_held, sample_ladder_climb_held, sample_pickup_reach_held, sample_seated_idle,
    sample_seated_idle_held, sample_stair_phase, sample_stair_phase_held, sample_vault,
    sample_vault_held,
};
use ajian_motion::stride::{self, CycleRootMode, CycleSpec, course::Gait};
use ajian_motion::{Detail, Held, Pose};

const WARMUP_ITERS: usize = 500;
const BATCHES: usize = 100;
const ITERS_PER_BATCH: usize = 100;
const TOTAL_ITERS: usize = BATCHES * ITERS_PER_BATCH;

struct CountingAlloc;

static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

// SAFETY: Every method delegates directly to `std::alloc::System` with identical
// arguments and preconditions, only incrementing a relaxed atomic counter.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

struct BenchStats {
    name: &'static str,
    median_ns: f64,
    p95_ns: f64,
    mean_ns: f64,
    total_ms: f64,
    allocs: usize,
    expect_zero_alloc: bool,
}

fn run_bench<F>(name: &'static str, expect_zero_alloc: bool, mut f: F) -> BenchStats
where
    F: FnMut(usize),
{
    for i in 0..WARMUP_ITERS {
        f(i);
    }

    let mut batch_ns = [0.0_f64; BATCHES];
    let allocs_before = ALLOC_CALLS.load(Ordering::Relaxed);
    let wall_start = Instant::now();

    for (batch_idx, slot) in batch_ns.iter_mut().enumerate() {
        let base = batch_idx * ITERS_PER_BATCH;
        let t0 = Instant::now();
        for offset in 0..ITERS_PER_BATCH {
            f(base + offset);
        }
        let elapsed_ns = t0.elapsed().as_nanos() as f64;
        *slot = elapsed_ns / (ITERS_PER_BATCH as f64);
    }

    let total_ms = wall_start.elapsed().as_secs_f64() * 1_000.0;
    let allocs = ALLOC_CALLS.load(Ordering::Relaxed) - allocs_before;

    batch_ns.sort_by(|a, b| a.total_cmp(b));
    let median_ns = 0.5 * (batch_ns[BATCHES / 2 - 1] + batch_ns[BATCHES / 2]);
    let p95_ns = batch_ns[(BATCHES * 95) / 100 - 1];
    let mean_ns = batch_ns.iter().sum::<f64>() / (BATCHES as f64);

    BenchStats {
        name,
        median_ns,
        p95_ns,
        mean_ns,
        total_ms,
        allocs,
        expect_zero_alloc,
    }
}

fn build_sample_scene() -> ValidatedScene {
    let scene = Scene {
        label: "QuickBenchWalkWave".into(),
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
    };
    ValidatedScene::new(scene).expect("sample scene must validate")
}

fn main() {
    let gait_params = GaitParams::default();
    let stair_params = StairParams::default();
    let jump_params = JumpParams::default();
    let vault_params = VaultParams::default();
    let seating_params = SeatingParams::default();
    let door_params = DoorOpenParams::default();
    let pickup_params = PickupParams::default();
    let ladder_params = LadderParams::default();
    let slope_params = SlopeAdaptParams {
        ground_normal: glam::Vec3::new(0.0, 0.94, -0.34).normalize(),
        left_ground_y_m: 0.12,
        right_ground_y_m: -0.06,
        left_normal: glam::Vec3::new(0.0, 0.94, -0.34).normalize(),
        right_normal: glam::Vec3::new(0.0, 0.94, -0.34).normalize(),
        ..SlopeAdaptParams::default()
    };

    let validated_scene = build_sample_scene();
    let rig = RestRig::default();
    let target_t = TargetRig::canonical_t_pose();
    let opts_full = RetargetOptions::default();
    let opts_body = RetargetOptions {
        detail: Detail::Body,
        ..RetargetOptions::default()
    };
    let bvh_cfg = BvhConfig::default();

    let cues: Vec<Cue> =
        serde_json::from_str(r#"[{"at":0.0,"duration":1.2,"form":"beat","side":"right"}]"#)
            .expect("valid cue");
    let gesture_plan = plan_scene(&cues, &[]).expect("valid gesture plan");

    let walk_cycle_full =
        stride::cycle_with_detail(Gait::Walk, 1.2, 1, 244, Detail::Full).expect("walk full cycle");
    let walk_cycle_body =
        stride::cycle_with_detail(Gait::Walk, 1.2, 1, 244, Detail::Body).expect("walk body cycle");
    let gait_cycle_adv = stride::cycle_spec(
        &CycleSpec::RealtimeGait {
            params: gait_params,
            speed_mps: 1.35,
            cycles: 1,
        },
        60,
        CycleRootMode::Advancing,
        Detail::Body,
    )
    .expect("realtime gait advancing cycle");

    // Pre-generate 16 varied poses so FK, retarget, terrain, and BVH export measure
    // pure downstream cost across non-trivial joint rotations.
    let mut sample_poses = [Pose::default(); 16];
    let mut sample_p51 = [Pose51::default(); 16];
    for i in 0..16 {
        sample_poses[i] = match i % 3 {
            0 => evaluate_gait(
                &gait_params,
                (i as f32) * (TAU / 16.0),
                1.3 + 0.1 * (i as f32),
                0.15,
            ),
            1 => {
                let kind = GestureKind::ALL[i % GestureKind::ALL.len()];
                evaluate_gesture(kind, 0.35 + 0.08 * (i as f32), 2.0).pose
            }
            _ => validated_scene.evaluate_pose(0.25 * (i as f32)),
        };
        let mut p51 = Pose51::from(&sample_poses[i]);
        apply_analytical_grip(&mut p51, Side::Right, 0.65);
        sample_p51[i] = p51;
    }

    let mut gait_held: Held<GaitMemo> = Held::new();
    let mut retarget_held_full: Held<RetargetMemo, RETARGET_KEY_WORDS> = Held::new();
    let mut retarget_held_body: Held<RetargetMemo, RETARGET_KEY_WORDS> = Held::new();
    let mut stair_held: Held<StairMemo> = Held::new();
    let mut jump_held: Held<JumpMemo> = Held::new();
    let mut vault_held: Held<VaultMemo> = Held::new();
    let mut seating_held: Held<SeatingMemo> = Held::new();
    let mut door_held: Held<DoorMemo> = Held::new();
    let mut pickup_held: Held<PickupMemo> = Held::new();
    let mut ladder_held: Held<LadderMemo> = Held::new();
    let mut slope_held: Held<SlopeMemo> = Held::new();

    let mut world = Pose51::default().forward_kinematics().unwrap();
    let results = [
        run_bench("evaluate_gait", true, |i| {
            let phase = ((i & 1023) as f32) * (TAU / 1024.0);
            let pose = evaluate_gait(
                black_box(&gait_params),
                black_box(phase),
                black_box(2.35),
                black_box(0.15),
            );
            black_box(pose);
        }),
        run_bench("evaluate_gait_held", true, |i| {
            let phase = ((i & 1023) as f32) * (TAU / 1024.0);
            let pose = evaluate_gait_held(
                black_box(&gait_params),
                black_box(phase),
                black_box(2.35),
                black_box(0.15),
                &mut gait_held,
            );
            black_box(pose);
        }),
        run_bench("evaluate_gesture", true, |i| {
            let kind = GestureKind::ALL[i % GestureKind::ALL.len()];
            let t_s = 0.15 + ((i & 255) as f32) * (1.70 / 255.0);
            let sample = evaluate_gesture(black_box(kind), black_box(t_s), black_box(2.0));
            black_box(sample);
        }),
        run_bench("ValidatedScene::evaluate_pose", true, |i| {
            let t_s = ((i & 511) as f32) * (4.5 / 511.0);
            let pose = black_box(&validated_scene).evaluate_pose(black_box(t_s));
            black_box(pose);
        }),
        run_bench("forward_kinematics (22)", true, |i| {
            let pose = &sample_poses[i & 15];
            let fk = forward_kinematics(black_box(&rig), black_box(pose));
            black_box(fk);
        }),
        run_bench("Pose51::fk (Detail::Full)", true, |i| {
            let pose = &sample_p51[i & 15];
            black_box(
                black_box(pose)
                    .forward_kinematics_with_detail(Detail::Full)
                    .unwrap(),
            );
        }),
        run_bench("Pose51::fk (Detail::Body)", true, |i| {
            let pose = &sample_p51[i & 15];
            black_box(
                black_box(pose)
                    .forward_kinematics_with_detail(Detail::Body)
                    .unwrap(),
            );
        }),
        run_bench("gesture_pose (Detail::Full)", true, |i| {
            let mut pose = sample_p51[i & 15];
            let t = 0.15 + ((i & 127) as f64) * (0.9 / 128.0);
            let mask = apply_with_detail(&mut pose, black_box(t), &gesture_plan, Detail::Full)
                .expect("gesture full");
            black_box((pose, mask));
        }),
        run_bench("gesture_pose (Detail::Body)", true, |i| {
            let mut pose = sample_p51[i & 15];
            let t = 0.15 + ((i & 127) as f64) * (0.9 / 128.0);
            let mask = apply_with_detail(&mut pose, black_box(t), &gesture_plan, Detail::Body)
                .expect("gesture body");
            black_box((pose, mask));
        }),
        run_bench("carry_digits", true, |i| {
            let q = sample_poses[i & 15]
                .rot(ajian_motion::JointId::RightHand)
                .as_dquat();
            carry_digits(black_box(&mut world), Side::Right, black_box(q)).unwrap();
        }),
        run_bench("retarget_pose (uncached)", true, |i| {
            let pose = &sample_poses[i & 15];
            let out = retarget_pose(black_box(pose), black_box(&target_t));
            black_box(out);
        }),
        run_bench("retarget_pose_held (Full)", true, |i| {
            let pose = &sample_poses[i & 15];
            let out = retarget_pose_held(
                black_box(pose),
                black_box(&target_t),
                black_box(&opts_full),
                &mut retarget_held_full,
            );
            black_box(out);
        }),
        run_bench("retarget_pose_held (Body)", true, |i| {
            let pose = &sample_poses[i & 15];
            let out = retarget_pose_held(
                black_box(pose),
                black_box(&target_t),
                black_box(&opts_body),
                &mut retarget_held_body,
            );
            black_box(out);
        }),
        run_bench("sample_stair_phase", true, |i| {
            let phase = ((i & 255) as f32) / 256.0;
            black_box(sample_stair_phase(
                black_box(&stair_params),
                black_box(phase),
            ));
        }),
        run_bench("sample_stair_phase_held", true, |i| {
            let phase = ((i & 255) as f32) / 256.0;
            black_box(sample_stair_phase_held(
                black_box(&stair_params),
                black_box(phase),
                &mut stair_held,
            ));
        }),
        run_bench("sample_jump", true, |i| {
            let t = -0.35 + ((i & 255) as f32) * 0.005;
            black_box(sample_jump(black_box(&jump_params), black_box(t)));
        }),
        run_bench("sample_jump_held", true, |i| {
            let t = -0.35 + ((i & 255) as f32) * 0.005;
            black_box(sample_jump_held(
                black_box(&jump_params),
                black_box(t),
                &mut jump_held,
            ));
        }),
        run_bench("sample_vault", true, |i| {
            let u = -0.20 + ((i & 255) as f32) * 0.005;
            black_box(sample_vault(black_box(&vault_params), black_box(u)));
        }),
        run_bench("sample_vault_held", true, |i| {
            let u = -0.20 + ((i & 255) as f32) * 0.005;
            black_box(sample_vault_held(
                black_box(&vault_params),
                black_box(u),
                &mut vault_held,
            ));
        }),
        run_bench("sample_seated_idle", true, |i| {
            let t = ((i & 255) as f32) * 0.05;
            black_box(sample_seated_idle(black_box(&seating_params), black_box(t)));
        }),
        run_bench("sample_seated_idle_held", true, |i| {
            let t = ((i & 255) as f32) * 0.05;
            black_box(sample_seated_idle_held(
                black_box(&seating_params),
                black_box(t),
                &mut seating_held,
            ));
        }),
        run_bench("sample_door_open_held", true, |i| {
            let u = ((i & 255) as f32) / 255.0;
            black_box(sample_door_open_held(
                black_box(&door_params),
                black_box(u),
                &mut door_held,
            ));
        }),
        run_bench("sample_pickup_reach_held", true, |i| {
            let u = ((i & 255) as f32) / 255.0;
            black_box(sample_pickup_reach_held(
                black_box(&pickup_params),
                black_box(u),
                &mut pickup_held,
            ));
        }),
        run_bench("sample_ladder_climb_held", true, |i| {
            let p = ((i & 255) as f32) / 256.0;
            black_box(sample_ladder_climb_held(
                black_box(&ladder_params),
                black_box(p),
                &mut ladder_held,
            ));
        }),
        run_bench("adapt_pose_to_terrain_held", true, |i| {
            let pose = &sample_poses[i & 15];
            black_box(adapt_pose_to_terrain_held(
                black_box(pose),
                black_box(&slope_params),
                &mut slope_held,
            ));
        }),
        run_bench("Cycle::sample (Full)", true, |i| {
            let t = ((i & 511) as f64) * 0.017;
            black_box(black_box(&walk_cycle_full).sample(black_box(t)));
        }),
        run_bench("Cycle::sample (Body)", true, |i| {
            let t = ((i & 511) as f64) * 0.017;
            black_box(black_box(&walk_cycle_body).sample(black_box(t)));
        }),
        run_bench("Cycle::sample (Advancing)", true, |i| {
            let t = ((i & 511) as f64) * 0.017;
            black_box(black_box(&gait_cycle_adv).sample(black_box(t)));
        }),
        run_bench("export_bvh (1 frame)", false, |i| {
            let idx = i & 15;
            let frame = &sample_poses[idx..=idx];
            let bvh = export_bvh(
                black_box(&rig.offsets),
                black_box(frame),
                black_box(60.0),
                black_box(bvh_cfg),
            )
            .expect("valid BVH export");
            black_box(bvh.len());
        }),
    ];

    println!(
        "ajian-motion quick_bench ({TOTAL_ITERS} iterations/bench, {BATCHES}x{ITERS_PER_BATCH} batches, {WARMUP_ITERS} warmup)"
    );
    println!(
        "{:<32} {:>12} {:>12} {:>12} {:>10} {:>10}",
        "benchmark", "median ns", "p95 ns", "mean ns", "total ms", "allocs"
    );
    println!("{}", "-".repeat(94));

    for stat in &results {
        println!(
            "{:<32} {:>12.1} {:>12.1} {:>12.1} {:>10.2} {:>10}",
            stat.name, stat.median_ns, stat.p95_ns, stat.mean_ns, stat.total_ms, stat.allocs
        );
    }

    let find = |name: &str| {
        results
            .iter()
            .find(|r| r.name == name)
            .map(|r| r.median_ns)
            .unwrap_or(1.0)
    };
    println!();
    println!("Speedup summary (median ns):");
    println!(
        "  Pose51::fk Full -> Body:          {:.2}x",
        find("Pose51::fk (Detail::Full)") / find("Pose51::fk (Detail::Body)").max(0.1)
    );
    println!(
        "  gesture_pose Full -> Body:        {:.2}x",
        find("gesture_pose (Detail::Full)") / find("gesture_pose (Detail::Body)").max(0.1)
    );
    println!(
        "  retarget uncached -> held(Body):  {:.2}x",
        find("retarget_pose (uncached)") / find("retarget_pose_held (Body)").max(0.1)
    );
    println!(
        "  seated_idle uncached -> held:     {:.2}x",
        find("sample_seated_idle") / find("sample_seated_idle_held").max(0.1)
    );
    println!(
        "  Cycle::sample Full -> Body:       {:.2}x",
        find("Cycle::sample (Full)") / find("Cycle::sample (Body)").max(0.1)
    );

    for stat in &results {
        if stat.expect_zero_alloc {
            assert_eq!(
                stat.allocs, 0,
                "{} performed {} heap allocations across {} iterations (expected 0)",
                stat.name, stat.allocs, TOTAL_ITERS
            );
        }
    }
}

// This example has its own counting allocator and no other tests running
// alongside it. Keep the allocation contract covered by --all-targets.
#[test]
fn warmed_digit_fk_carry_detail_body_held_and_cycle_sample_allocate_nothing() {
    let pose = Pose51::default();
    let fk = run_bench("digit FK", true, |_| {
        black_box(black_box(&pose).forward_kinematics().unwrap());
    });
    let fk_body = run_bench("digit FK body", true, |_| {
        black_box(
            black_box(&pose)
                .forward_kinematics_with_detail(Detail::Body)
                .unwrap(),
        );
    });
    let mut world = pose.forward_kinematics().unwrap();
    let carry = run_bench("digit carry", true, |i| {
        let q = glam::DQuat::from_rotation_x((i % 100) as f64 * 0.01);
        carry_digits(black_box(&mut world), Side::Left, q).unwrap();
    });
    assert_eq!((fk.allocs, fk_body.allocs, carry.allocs), (0, 0, 0));

    let cues: Vec<Cue> =
        serde_json::from_str(r#"[{"at":0.0,"duration":1.0,"form":"beat"}]"#).unwrap();
    let plan = plan_scene(&cues, &[]).unwrap();
    let walk_cycle = stride::cycle_with_detail(Gait::Walk, 1.2, 1, 244, Detail::Body).unwrap();
    let gait_params = GaitParams::default();
    let mut gait_held: Held<GaitMemo> = Held::new();
    let _ = evaluate_gait_held(&gait_params, 0.0, 1.4, 0.0, &mut gait_held);

    let before = ALLOC_CALLS.load(Ordering::Relaxed);
    let mut frame = pose;
    let mask = apply_with_detail(&mut frame, 0.5, &plan, Detail::Body).unwrap();
    black_box(frame);
    black_box(ajian_motion::stride::inference::forward(
        black_box(&[[0.; 21]; 5]),
        &[0.; 12],
    ));
    black_box(evaluate_gait_held(
        &gait_params,
        1.2,
        1.4,
        0.0,
        &mut gait_held,
    ));
    black_box(walk_cycle.sample(0.42));
    assert_ne!(mask, 0);
    assert_eq!(ALLOC_CALLS.load(Ordering::Relaxed), before);
}
