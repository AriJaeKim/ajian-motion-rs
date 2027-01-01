//! Zero-external-dependency timing and heap-allocation smoke benchmark for
//! `ajian-motion`.
//!
//! Exercises `evaluate_gait`, `evaluate_gesture`, `ValidatedScene::evaluate_pose`,
//! body and digit FK, `carry_digits`, `retarget_pose`, and `export_bvh` over 10,000 measured
//! iterations each and reports median ns/eval plus exact heap allocation counts.

use std::alloc::{GlobalAlloc, Layout, System};
use std::f32::consts::TAU;
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use ajian_motion::Pose;
use ajian_motion::bvh::{BvhConfig, export_bvh};
use ajian_motion::compose::{EventKind, MotionEvent, Scene, Side, ValidatedScene};
use ajian_motion::digits::{Pose51, carry_digits};
use ajian_motion::gait::{GaitParams, evaluate_gait};
use ajian_motion::gestures::{GestureKind, evaluate_gesture};
use ajian_motion::retarget::{TargetRig, retarget_pose};
use ajian_motion::rig::{RestRig, forward_kinematics};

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
    let validated_scene = build_sample_scene();
    let rig = RestRig::default();
    let target_t = TargetRig::canonical_t_pose();
    let bvh_cfg = BvhConfig::default();

    // Pre-generate 16 varied poses so FK, retarget, and BVH export measure
    // pure downstream cost across non-trivial joint rotations.
    let mut sample_poses = [Pose::default(); 16];
    for (i, slot) in sample_poses.iter_mut().enumerate() {
        *slot = match i % 3 {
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
    }

    let mut world = Pose51::default().forward_kinematics().unwrap();
    let results = [
        run_bench("evaluate_gait", true, |i| {
            let phase = ((i & 1023) as f32) * (TAU / 1024.0);
            let speed = if (i & 1) == 0 { 1.35 } else { 3.10 };
            let turn = if (i & 3) == 0 { 0.25 } else { 0.0 };
            let pose = evaluate_gait(
                black_box(&gait_params),
                black_box(phase),
                black_box(speed),
                black_box(turn),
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
        run_bench("forward_kinematics", true, |i| {
            let pose = &sample_poses[i & 15];
            let fk = forward_kinematics(black_box(&rig), black_box(pose));
            black_box(fk);
        }),
        run_bench("Pose51::forward_kinematics", true, |i| {
            let pose = Pose51::from(black_box(&sample_poses[i & 15]));
            black_box(pose.forward_kinematics().unwrap());
        }),
        run_bench("carry_digits", true, |i| {
            let q = sample_poses[i & 15]
                .rot(ajian_motion::JointId::RightHand)
                .as_dquat();
            carry_digits(black_box(&mut world), Side::Right, black_box(q)).unwrap();
        }),
        run_bench("retarget_pose", true, |i| {
            let pose = &sample_poses[i & 15];
            let out = retarget_pose(black_box(pose), black_box(&target_t));
            black_box(out);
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
        "{:<30} {:>12} {:>12} {:>12} {:>10} {:>10}",
        "benchmark", "median ns", "p95 ns", "mean ns", "total ms", "allocs"
    );
    println!("{}", "-".repeat(92));

    for stat in &results {
        println!(
            "{:<30} {:>12.1} {:>12.1} {:>12.1} {:>10.2} {:>10}",
            stat.name, stat.median_ns, stat.p95_ns, stat.mean_ns, stat.total_ms, stat.allocs
        );
    }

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
fn warmed_digit_fk_and_carry_allocate_nothing() {
    let pose = Pose51::default();
    let fk = run_bench("digit FK", true, |_| {
        black_box(black_box(&pose).forward_kinematics().unwrap());
    });
    let mut world = pose.forward_kinematics().unwrap();
    let carry = run_bench("digit carry", true, |i| {
        let q = glam::DQuat::from_rotation_x((i % 100) as f64 * 0.01);
        carry_digits(black_box(&mut world), Side::Left, q).unwrap();
    });
    assert_eq!((fk.allocs, carry.allocs), (0, 0));
    let cues: Vec<ajian_motion::conversational_hands::Cue> =
        serde_json::from_str(r#"[{"at":0.0,"duration":1.0,"form":"beat"}]"#).unwrap();
    let plan = ajian_motion::gesture_pose::plan_scene(&cues, &[]).unwrap();
    let before = ALLOC_CALLS.load(Ordering::Relaxed);
    let mut frame = pose;
    let mask = ajian_motion::gesture_pose::apply(&mut frame, 0.5, &plan).unwrap();
    black_box(frame);
    black_box(ajian_motion::stride::inference::forward(
        black_box(&[[0.; 21]; 5]),
        &[0.; 12],
    ));
    assert_ne!(mask, 0);
    assert_eq!(ALLOC_CALLS.load(Ordering::Relaxed), before);
}
