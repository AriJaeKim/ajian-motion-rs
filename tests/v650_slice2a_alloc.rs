//! Dedicated zero-heap-allocation gate for Slice 2A Core Infra hot paths.
//!
//! Runs as a single sequential `#[test]` inside its own integration test binary so the
//! global `CountingAlloc` counter cannot race with parallel tests under `--test-threads=2`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::f32::consts::TAU;
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering};

use ajian_motion::compose::Side;
use ajian_motion::conversational_hands::Cue;
use ajian_motion::digits::{Pose51, apply_analytical_grip};
use ajian_motion::gait::{GaitMemo, GaitParams, evaluate_gait_held};
use ajian_motion::gesture_pose::{apply_with_detail, plan_scene};
use ajian_motion::retarget::{
    RETARGET_KEY_WORDS, RetargetMemo, RetargetOptions, TargetRig, retarget_pose_held,
};
use ajian_motion::skills::{
    jump::{JumpMemo, JumpParams, sample_jump_held},
    kin::{ArmIkTarget, solve_arm_ik, upper_chest_world_frame},
    recovery::{CrouchMoveMemo, ReversalMemo, sample_crouch_move_held, sample_reversal_held},
    stairs::{StairMemo, StairParams, sample_stair_phase_held},
    vault::{VaultMemo, VaultParams, sample_vault_held},
};
use ajian_motion::{Detail, Held, Pose};
use glam::{Quat, Vec3};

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
fn slice2a_core_infra_hot_paths_perform_zero_heap_allocations() {
    let gait_params = GaitParams::default();
    let stair_params = StairParams::default();
    let jump_params = JumpParams::default();
    let vault_params = VaultParams::default();
    let target_rig = TargetRig::canonical_t_pose();
    let opts_full = RetargetOptions::default();
    let opts_body = RetargetOptions {
        detail: Detail::Body,
        ..RetargetOptions::default()
    };

    let cues: Vec<Cue> =
        serde_json::from_str(r#"[{"at":0.0,"duration":1.2,"form":"beat","side":"right"}]"#)
            .unwrap();
    let plan = plan_scene(&cues, &[]).unwrap();

    let mut gait_held: Held<GaitMemo> = Held::new();
    let mut retarget_held_full: Held<RetargetMemo, RETARGET_KEY_WORDS> = Held::new();
    let mut retarget_held_body: Held<RetargetMemo, RETARGET_KEY_WORDS> = Held::new();
    let mut stair_held: Held<StairMemo> = Held::new();
    let mut jump_held: Held<JumpMemo> = Held::new();
    let mut vault_held: Held<VaultMemo> = Held::new();
    let mut reversal_held: Held<ReversalMemo> = Held::new();
    let mut crouch_held: Held<CrouchMoveMemo> = Held::new();

    let base_pose = evaluate_gait_held(&gait_params, 0.7, 2.2, 0.1, &mut gait_held);
    let base_p51 = Pose51::from(&base_pose);

    assert_zero_alloc("Pose51::forward_kinematics_with_detail(Body)", 1000, |_| {
        let w = black_box(&base_p51)
            .forward_kinematics_with_detail(Detail::Body)
            .unwrap();
        black_box(w.to_local_with_detail(Detail::Body));
    });

    assert_zero_alloc("apply_analytical_grip", 1000, |i| {
        let mut p = base_p51;
        apply_analytical_grip(&mut p, Side::Right, (i as f32) * 0.001);
        black_box(p);
    });

    assert_zero_alloc("gesture_pose::apply_with_detail(Body)", 1000, |i| {
        let mut p = base_p51;
        let t = ((i & 127) as f64) * (1.0 / 128.0);
        let mask = apply_with_detail(&mut p, t, &plan, Detail::Body).unwrap();
        black_box((p, mask));
    });

    assert_zero_alloc("Pose::to_right_handed", 1000, |_| {
        black_box(black_box(&base_pose).to_right_handed());
    });

    assert_zero_alloc("evaluate_gait_held", 1000, |i| {
        let phi = ((i & 255) as f32) * (TAU / 256.0);
        black_box(evaluate_gait_held(
            &gait_params,
            phi,
            2.2,
            0.1,
            &mut gait_held,
        ));
    });

    assert_zero_alloc("retarget_pose_held(Full)", 1000, |_| {
        black_box(retarget_pose_held(
            black_box(&base_pose),
            &target_rig,
            &opts_full,
            &mut retarget_held_full,
        ));
    });

    assert_zero_alloc("retarget_pose_held(Body)", 1000, |_| {
        black_box(retarget_pose_held(
            black_box(&base_pose),
            &target_rig,
            &opts_body,
            &mut retarget_held_body,
        ));
    });

    assert_zero_alloc("sample_stair_phase_held", 1000, |i| {
        let phase = ((i & 255) as f32) / 256.0;
        black_box(sample_stair_phase_held(
            &stair_params,
            phase,
            &mut stair_held,
        ));
    });

    assert_zero_alloc("sample_jump_held", 1000, |i| {
        let t = -0.3 + ((i & 255) as f32) * 0.005;
        black_box(sample_jump_held(&jump_params, t, &mut jump_held));
    });

    assert_zero_alloc("sample_vault_held", 1000, |i| {
        let u = -0.2 + ((i & 255) as f32) * 0.005;
        black_box(sample_vault_held(&vault_params, u, &mut vault_held));
    });

    assert_zero_alloc("sample_reversal_held", 1000, |i| {
        let u = ((i & 255) as f32) / 255.0;
        black_box(sample_reversal_held(2.4, 1.0, u, &mut reversal_held));
    });

    assert_zero_alloc("sample_crouch_move_held", 1000, |i| {
        let phase = ((i & 255) as f32) / 256.0;
        black_box(sample_crouch_move_held(0.8, phase, &mut crouch_held));
    });

    assert_zero_alloc("kin::solve_arm_ik", 1000, |i| {
        let mut p = Pose::default();
        let (uc_pos, uc_rot) = upper_chest_world_frame(&p);
        let z = 0.25 + ((i & 63) as f32) * 0.006;
        let w = solve_arm_ik(
            &mut p,
            uc_rot,
            uc_pos,
            ArmIkTarget {
                side: 1.0,
                wrist_world: Vec3::new(0.18, 1.15, z),
                hand_world_rot: Quat::IDENTITY,
                elbow_pole_local: Vec3::new(0.65, -0.55, -0.52),
                weight: 1.0,
            },
        );
        black_box((p, w));
    });
}
