//! Dedicated zero-heap-allocation gate for Slice 2C realtime evaluators:
//! `evaluate_gait_held`, `sample_stair_phase_held`, `sample_jump_held`, `sample_vault_held`,
//! `stride::Cycle::sample`, `Pose51::forward_kinematics_with_detail(Detail::Body)`, and
//! `gesture_pose::apply_with_detail(..., Detail::Body)`.
//!
//! Runs as a single sequential `#[test]` inside its own integration test binary so the global
//! `CountingAlloc` counter cannot race with parallel tests under `--test-threads=2`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::f32::consts::TAU;
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering};

use ajian_motion::conversational_hands::Cue;
use ajian_motion::gait::{GaitMemo, GaitParams, evaluate_gait_held};
use ajian_motion::gesture_pose::{apply_with_detail, plan_scene};
use ajian_motion::skills::{
    JumpMemo, JumpParams, StairMemo, StairParams, VaultMemo, VaultParams, sample_jump_held,
    sample_stair_phase_held, sample_vault_held,
};
use ajian_motion::stride::{CycleRootMode, CycleSpec, course::Gait, cycle_spec, cycle_with_detail};
use ajian_motion::{Detail, Held};

struct CountingAlloc;

static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

// SAFETY: Delegates directly to `std::alloc::System` with identical arguments, only
// incrementing a relaxed atomic counter.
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

fn assert_zero_alloc<F: FnMut(usize)>(label: &str, iters: usize, mut f: F) {
    for i in 0..16 {
        f(i);
    }
    let before = ALLOC_CALLS.load(Ordering::Relaxed);
    for i in 0..iters {
        f(i);
    }
    let delta = ALLOC_CALLS.load(Ordering::Relaxed) - before;
    assert_eq!(
        delta, 0,
        "{label} performed {delta} heap allocations across {iters} iterations (expected 0)"
    );
}

#[test]
fn slice2c_realtime_evaluators_perform_zero_heap_allocations() {
    let gait_params = GaitParams::default();
    let stair_params = StairParams::default();
    let jump_params = JumpParams::default();
    let vault_params = VaultParams::default();

    let mut gait_held: Held<GaitMemo> = Held::new();
    let mut stair_held: Held<StairMemo> = Held::new();
    let mut jump_held: Held<JumpMemo> = Held::new();
    let mut vault_held: Held<VaultMemo> = Held::new();

    let cycle_full = cycle_with_detail(Gait::Walk, 1.2, 1, 244, Detail::Full).unwrap();
    let cycle_body = cycle_with_detail(Gait::Walk, 1.2, 1, 244, Detail::Body).unwrap();
    let cycle_adv = cycle_spec(
        &CycleSpec::FittedStride {
            gait: Gait::Run,
            speed_mps: 2.8,
            cycles: 1,
            seed: 244,
            left_lead: false,
        },
        60,
        CycleRootMode::Advancing,
        Detail::Body,
    )
    .unwrap();

    let cues: Vec<Cue> =
        serde_json::from_str(r#"[{"at":0.0,"duration":1.2,"form":"beat","side":"right"}]"#)
            .unwrap();
    let plan = plan_scene(&cues, &[]).unwrap();

    assert_zero_alloc("evaluate_gait_held", 2000, |i| {
        let phi = ((i & 255) as f32) * (TAU / 256.0);
        black_box(evaluate_gait_held(
            &gait_params,
            phi,
            2.35,
            0.12,
            &mut gait_held,
        ));
    });

    assert_zero_alloc("sample_stair_phase_held", 2000, |i| {
        let phase = ((i & 255) as f32) / 256.0;
        black_box(sample_stair_phase_held(
            &stair_params,
            phase,
            &mut stair_held,
        ));
    });

    assert_zero_alloc("sample_jump_held", 2000, |i| {
        let t = -0.35 + ((i & 255) as f32) * 0.005;
        black_box(sample_jump_held(&jump_params, t, &mut jump_held));
    });

    assert_zero_alloc("sample_vault_held", 2000, |i| {
        let u = -0.20 + ((i & 255) as f32) * 0.005;
        black_box(sample_vault_held(&vault_params, u, &mut vault_held));
    });

    assert_zero_alloc("Cycle::sample (InPlace Full)", 2000, |i| {
        let t = ((i & 511) as f64) * 0.013 - 1.5;
        black_box(black_box(&cycle_full).sample(black_box(t)));
    });

    assert_zero_alloc("Cycle::sample (InPlace Body)", 2000, |i| {
        let t = ((i & 511) as f64) * 0.013;
        black_box(black_box(&cycle_body).sample(black_box(t)));
    });

    assert_zero_alloc("Cycle::sample (Advancing Body)", 2000, |i| {
        let t = ((i & 511) as f64) * 0.019;
        black_box(black_box(&cycle_adv).sample(black_box(t)));
    });

    assert_zero_alloc("Cycle::sample (NaN/Inf/extreme)", 2000, |i| {
        let t = match i & 3 {
            0 => f64::NAN,
            1 => f64::INFINITY,
            2 => f64::NEG_INFINITY,
            _ => f64::MAX,
        };
        black_box(black_box(&cycle_adv).sample(black_box(t)));
    });

    assert_zero_alloc("Cycle::sample + FK(Body) + gesture(Body)", 1000, |i| {
        let t = ((i & 255) as f64) * 0.011;
        let mut p = black_box(&cycle_body).sample(t);
        let mask = apply_with_detail(&mut p, 0.5, &plan, Detail::Body).unwrap();
        let fk = p.forward_kinematics_with_detail(Detail::Body).unwrap();
        black_box((mask, fk));
    });
}
