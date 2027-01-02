//! Dedicated zero-heap-allocation gate for Slice 2B analytical skills (`seating`, `interact`,
//! `ladder`, and `terrain`).
//!
//! Runs as a single sequential `#[test]` inside its own integration test binary so the global
//! `CountingAlloc` counter cannot race with parallel tests under `--test-threads=2`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::f32::consts::TAU;
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering};

use ajian_motion::gait::{GaitParams, evaluate_gait};
use ajian_motion::{
    DoorMemo, DoorOpenParams, Held, LadderMemo, LadderParams, PickupMemo, PickupParams,
    SeatingMemo, SeatingParams, SeatingState, SlopeAdaptParams, SlopeMemo, adapt_pose_to_terrain,
    adapt_pose_to_terrain_held, blend_seating_with_gait, sample_door_open, sample_door_open_held,
    sample_ladder_climb, sample_ladder_climb_held, sample_pickup_reach, sample_pickup_reach_held,
    sample_seated_idle, sample_seated_idle_held, sample_sit_down, sample_sit_down_held,
    sample_slope_gait, sample_stand_up, sample_stand_up_held,
};
use glam::Vec3;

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
fn slice2b_analytical_skills_perform_zero_heap_allocations() {
    let gait_params = GaitParams::default();
    let gait_pose = evaluate_gait(&gait_params, 0.7, 1.4, 0.1);

    let seating_params = SeatingParams::default();
    let door_params = DoorOpenParams::default();
    let pickup_params = PickupParams {
        two_handed: true,
        carry_at_end: true,
        ..PickupParams::default()
    };
    let ladder_params = LadderParams::default();
    let slope_params = SlopeAdaptParams {
        ground_normal: Vec3::new(0.0, 0.94, -0.34).normalize(),
        left_ground_y_m: 0.12,
        right_ground_y_m: -0.08,
        left_normal: Vec3::new(0.0, 0.94, -0.34).normalize(),
        right_normal: Vec3::new(0.0, 0.94, -0.34).normalize(),
        ..SlopeAdaptParams::default()
    };

    let mut seating_held: Held<SeatingMemo> = Held::new();
    let mut seating_state = SeatingState::default();
    let mut door_held: Held<DoorMemo> = Held::new();
    let mut pickup_held: Held<PickupMemo> = Held::new();
    let mut ladder_held: Held<LadderMemo> = Held::new();
    let mut slope_held: Held<SlopeMemo> = Held::new();

    assert_zero_alloc("sample_sit_down", 1000, |i| {
        let u = ((i & 255) as f32) / 255.0;
        black_box(sample_sit_down(&seating_params, u));
    });

    assert_zero_alloc("sample_seated_idle", 1000, |i| {
        let t = (i as f32) * 0.016;
        black_box(sample_seated_idle(&seating_params, t));
    });

    assert_zero_alloc("sample_stand_up", 1000, |i| {
        let u = ((i & 255) as f32) / 255.0;
        black_box(sample_stand_up(&seating_params, u));
    });

    assert_zero_alloc("sample_sit_down_held", 1000, |i| {
        let u = ((i & 255) as f32) / 255.0;
        black_box(sample_sit_down_held(&seating_params, u, &mut seating_held));
    });

    assert_zero_alloc("sample_seated_idle_held", 1000, |i| {
        let t = (i as f32) * 0.016;
        black_box(sample_seated_idle_held(
            &seating_params,
            t,
            &mut seating_held,
        ));
    });

    assert_zero_alloc("sample_stand_up_held", 1000, |i| {
        let u = ((i & 255) as f32) / 255.0;
        black_box(sample_stand_up_held(&seating_params, u, &mut seating_held));
    });

    assert_zero_alloc("SeatingState::step", 1000, |i| {
        if i == 25 {
            seating_state.begin_stand();
        } else if i == 35 {
            seating_state.begin_sit();
        }
        black_box(seating_state.step(&seating_params, 1.0 / 60.0, &mut seating_held));
    });

    assert_zero_alloc("blend_seating_with_gait", 1000, |i| {
        let u = ((i & 255) as f32) / 255.0;
        let sample = sample_sit_down_held(&seating_params, u, &mut seating_held);
        black_box(blend_seating_with_gait(&gait_pose, &sample));
    });

    assert_zero_alloc("sample_door_open", 1000, |i| {
        let u = ((i & 255) as f32) / 255.0;
        black_box(sample_door_open(&door_params, u));
    });

    assert_zero_alloc("sample_door_open_held", 1000, |i| {
        let u = ((i & 255) as f32) / 255.0;
        black_box(sample_door_open_held(&door_params, u, &mut door_held));
    });

    assert_zero_alloc("sample_pickup_reach", 1000, |i| {
        let u = ((i & 255) as f32) / 255.0;
        black_box(sample_pickup_reach(&pickup_params, u));
    });

    assert_zero_alloc("sample_pickup_reach_held", 1000, |i| {
        let u = ((i & 255) as f32) / 255.0;
        black_box(sample_pickup_reach_held(
            &pickup_params,
            u,
            &mut pickup_held,
        ));
    });

    assert_zero_alloc("sample_ladder_climb", 1000, |i| {
        let phase = ((i & 255) as f32) / 256.0;
        black_box(sample_ladder_climb(&ladder_params, phase));
    });

    assert_zero_alloc("sample_ladder_climb_held", 1000, |i| {
        let phase = ((i & 255) as f32) / 256.0;
        black_box(sample_ladder_climb_held(
            &ladder_params,
            phase,
            &mut ladder_held,
        ));
    });

    assert_zero_alloc("adapt_pose_to_terrain", 1000, |_| {
        black_box(adapt_pose_to_terrain(black_box(&gait_pose), &slope_params));
    });

    assert_zero_alloc("adapt_pose_to_terrain_held", 1000, |_| {
        black_box(adapt_pose_to_terrain_held(
            black_box(&gait_pose),
            &slope_params,
            &mut slope_held,
        ));
    });

    assert_zero_alloc("sample_slope_gait", 1000, |i| {
        let phi = ((i & 255) as f32) * (TAU / 256.0);
        black_box(sample_slope_gait(
            &gait_params,
            &slope_params,
            phi,
            1.4,
            0.1,
        ));
    });
}
