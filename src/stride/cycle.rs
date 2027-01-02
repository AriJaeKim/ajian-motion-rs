//! Seamless periodic locomotion and analytical skill cycle synthesis.
//!
//! Generates endpoint-inclusive (`M + 1` frames on `[0, period_s]`, `M >= 12`) loops with
//! exact `C^0` wrap closure across `0 == period_s` and smooth frame-resolution resampling
//! (quintic `2K`-cycle cross-fade on fitted strides; periodic analytical phase evaluation on
//! skills), compatible directly with [`crate::check::measure`] and zero-allocation piecewise
//! linear/SLERP realtime sampling via [`Cycle::sample`].

use std::f64::consts::TAU;

use glam::{DQuat, DVec3};

use crate::compose::Side;
use crate::digits::{BODY_PACKED_INDICES, JOINTS, Pose51, apply_analytical_grip, unit};
use crate::gait::{GaitMemo, GaitParams, evaluate_gait_held};
use crate::held::Held;
use crate::skills::{
    kin::sanitize_f32,
    ladder::{LadderMemo, LadderParams, sample_ladder_climb_held},
    recovery::{CrouchMoveMemo, sample_crouch_move_held},
    seating::{SeatingMemo, SeatingParams, sample_seated_idle_held},
    stairs::{StairMemo, StairParams, sample_stair_phase_held},
};
use crate::stride::{
    course::{Frame, Gait, HZ},
    phase::{smoother, stats},
    pose,
    timeline::{self, PAD},
};
use crate::types::Detail;

/// Minimum frames per generated loop (`M >= 12`).
const MIN_LOOP_FRAMES: usize = 12;

/// Maximum frames per generated cycle to prevent runaway allocations on near-static speeds.
const MAX_CYCLE_FRAMES: usize = 65_536;

/// Root translation handling across a generated [`Cycle`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CycleRootMode {
    /// Linear per-cycle translation is subtracted so `frames[0] == frames[last]` in place,
    /// while net per-cycle displacement is reported in [`Cycle::cycle_translation_m`].
    #[default]
    InPlace,
    /// Root translation advances over the cycle so
    /// `frames[last].root_pos == frames[0].root_pos + cycle_translation_m`.
    Advancing,
}

/// Source motion specification for [`cycle_spec`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CycleSpec {
    FittedStride {
        gait: Gait,
        speed_mps: f64,
        cycles: u32,
        seed: u32,
        left_lead: bool,
    },
    RealtimeGait {
        params: GaitParams,
        speed_mps: f32,
        cycles: u32,
    },
    Stairs {
        params: StairParams,
        cycles: u32,
    },
    CrouchMove {
        crouch_01: f32,
        cycles: u32,
    },
    LadderClimb {
        params: LadderParams,
        cycles: u32,
    },
    SeatedIdle {
        params: SeatingParams,
        cycles: u32,
    },
}

/// Periodic motion loop with exact `C^0` wrap closure and zero-allocation realtime sampling.
#[derive(Debug, Clone, PartialEq)]
pub struct Cycle {
    /// Endpoint-inclusive frames (`M + 1` samples on `[0, period_s]`, `M >= 12`).
    /// Compatible directly with `check::measure(&cycle.frames, cycle.period_s)`.
    pub frames: Vec<Pose51>,
    /// Exact loop duration in seconds (`(frames.len() - 1) as f64 / hz`).
    pub period_s: f64,
    /// Sampling frequency in Hz.
    pub hz: f64,
    /// Net world translation over one full loop (`(0, dy, dz)` in metres).
    pub cycle_translation_m: DVec3,
    /// Root mode applied to `frames`.
    pub root_mode: CycleRootMode,
    /// Detail level used when synthesizing and sampling this cycle.
    pub detail: Detail,
}

impl Cycle {
    /// Returns the `M` half-open unique loop frames `&frames[..frames.len() - 1]`
    /// so indexing `i = (i + 1) % cycle.loop_frames().len()` wraps cleanly with no duplicate frame.
    #[inline]
    pub fn loop_frames(&self) -> &[Pose51] {
        &self.frames[..self.frames.len().saturating_sub(1)]
    }

    /// Tiles `repeats` consecutive loops (`repeats >= 1`) into a single continuous
    /// endpoint-inclusive buffer (`repeats * M + 1` frames) for multi-cycle
    /// `check::measure` seam verification or BVH bake.
    pub fn tile(&self, repeats: usize) -> Vec<Pose51> {
        if repeats == 0 || self.frames.is_empty() {
            return Vec::new();
        }
        let loop_slice = self.loop_frames();
        if loop_slice.is_empty() {
            return vec![self.frames[0]; repeats + 1];
        }
        let m = loop_slice.len();
        let mut out = Vec::with_capacity(repeats * m + 1);
        for rep in 0..repeats {
            let offset = match self.root_mode {
                CycleRootMode::InPlace => DVec3::ZERO,
                CycleRootMode::Advancing => self.cycle_translation_m * (rep as f64),
            };
            for frame in loop_slice {
                let mut f = *frame;
                f.root_pos += offset;
                out.push(f);
            }
        }
        let mut end = self.frames[0];
        if self.root_mode == CycleRootMode::Advancing {
            end.root_pos += self.cycle_translation_m * (repeats as f64);
        }
        out.push(end);
        out
    }

    /// Evaluates the periodic loop at arbitrary time `time_s` (seconds) with zero heap allocations.
    ///
    /// - Uses piecewise linear root interpolation and shortest-arc quaternion SLERP between
    ///   adjacent baked frames, wrapping with exact `C^0` closure across `0` and multiples of
    ///   [`Self::period_s`] (including negative times).
    /// - Under [`Detail::Body`], iterates only [`BODY_PACKED_INDICES`] and leaves all 30 digit
    ///   joints at [`DQuat::IDENTITY`] with zero digit quaternion work.
    /// - Under [`CycleRootMode::Advancing`], adds `floor(time_s / period_s) * cycle_translation_m`
    ///   to `root_pos` while guarding against non-finite overflow on extreme timestamps.
    /// - Sanitizes non-finite inputs (`NaN`, `±Inf`) and always returns finite root positions and
    ///   unit-norm quaternions across all 51 joints.
    #[inline]
    pub fn sample(&self, time_s: f64) -> Pose51 {
        if self.frames.is_empty() {
            return Pose51::default();
        }
        let m = self.frames.len() - 1;
        if m == 0 || !self.period_s.is_finite() || self.period_s <= 0.0 {
            return sanitize_pose51(&self.frames[0], self.detail);
        }

        let cycles_f = if time_s.is_finite() {
            let q = time_s / self.period_s;
            if q.is_finite() { q } else { 0.0 }
        } else {
            0.0
        };
        let whole_cycles = cycles_f.floor();
        let local_u = (cycles_f - whole_cycles).clamp(0.0, 1.0);

        let pos = local_u * (m as f64);
        let idx = pos.floor() as usize;
        let (i0, i1, alpha) = if idx >= m {
            (m, m, 0.0)
        } else {
            (idx, idx + 1, (pos - idx as f64).clamp(0.0, 1.0))
        };

        let a = &self.frames[i0];
        let b = &self.frames[i1];

        let mut root_pos = if a.root_pos.is_finite() && b.root_pos.is_finite() {
            a.root_pos.lerp(b.root_pos, alpha)
        } else {
            DVec3::new(0.0, 0.91, 0.0)
        };

        if self.root_mode == CycleRootMode::Advancing
            && whole_cycles != 0.0
            && self.cycle_translation_m.is_finite()
        {
            let shifted = root_pos + self.cycle_translation_m * whole_cycles;
            if shifted.is_finite() {
                root_pos = shifted;
            }
        }

        let same_frame = i0 == i1;
        let mut rotations = [DQuat::IDENTITY; JOINTS];
        match self.detail {
            Detail::Full => {
                for (j, slot) in rotations.iter_mut().enumerate() {
                    *slot = sample_joint(a.rotations[j], b.rotations[j], alpha, same_frame);
                }
            }
            Detail::Body => {
                for &j in &BODY_PACKED_INDICES {
                    rotations[j] = sample_joint(a.rotations[j], b.rotations[j], alpha, same_frame);
                }
            }
        }

        Pose51 {
            root_pos,
            rotations,
        }
    }
}

/// Generates a 60 Hz in-place seamless fitted stride cycle (`Detail::Full`).
pub fn cycle(gait: Gait, speed_mps: f64, cycles: u32, seed: u32) -> Result<Cycle, &'static str> {
    cycle_with_detail(gait, speed_mps, cycles, seed, Detail::Full)
}

/// Generates a 60 Hz in-place seamless fitted stride cycle at explicit [`Detail`].
pub fn cycle_with_detail(
    gait: Gait,
    speed_mps: f64,
    cycles: u32,
    seed: u32,
    detail: Detail,
) -> Result<Cycle, &'static str> {
    cycle_spec(
        &CycleSpec::FittedStride {
            gait,
            speed_mps,
            cycles,
            seed,
            left_lead: false,
        },
        HZ as u32,
        CycleRootMode::InPlace,
        detail,
    )
}

/// Generates a seamless cycle for any fitted stride or analytical periodic skill at `hz` (`24..=240`).
pub fn cycle_spec(
    spec: &CycleSpec,
    hz: u32,
    root_mode: CycleRootMode,
    detail: Detail,
) -> Result<Cycle, &'static str> {
    if !(24..=240).contains(&hz) {
        return Err("invalid cycle sample rate");
    }
    let hz_f = hz as f64;
    match *spec {
        CycleSpec::FittedStride {
            gait,
            speed_mps,
            cycles,
            seed,
            left_lead,
        } => build_fitted_stride_cycle(
            gait, speed_mps, cycles, seed, left_lead, hz_f, root_mode, detail,
        ),
        CycleSpec::RealtimeGait {
            params,
            speed_mps,
            cycles,
        } => build_realtime_gait_cycle(&params, speed_mps, cycles, hz_f, root_mode, detail),
        CycleSpec::Stairs { params, cycles } => {
            build_stairs_cycle(&params, cycles, hz_f, root_mode, detail)
        }
        CycleSpec::CrouchMove { crouch_01, cycles } => {
            build_crouch_move_cycle(crouch_01, cycles, hz_f, root_mode, detail)
        }
        CycleSpec::LadderClimb { params, cycles } => {
            build_ladder_cycle(&params, cycles, hz_f, root_mode, detail)
        }
        CycleSpec::SeatedIdle { params, cycles } => {
            build_seated_idle_cycle(&params, cycles, hz_f, root_mode, detail)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_fitted_stride_cycle(
    gait: Gait,
    speed_mps: f64,
    cycles: u32,
    seed: u32,
    left_lead: bool,
    hz_f: f64,
    root_mode: CycleRootMode,
    detail: Detail,
) -> Result<Cycle, &'static str> {
    let range = match gait {
        Gait::Walk => 0.85..=1.48,
        Gait::Run => 1.92..=4.05,
        Gait::Sprint => 4.1..=6.2,
    };
    if !speed_mps.is_finite() || !range.contains(&speed_mps) {
        return Err("invalid stride request");
    }
    if cycles == 0 || cycles > 8 {
        return Err("invalid cycle count");
    }

    let k = cycles as f64;
    let is_run = gait != Gait::Walk;
    let cad_nom = stats(speed_mps, is_run)[0].max(60.0);
    // Pad generously so stochastic cadence drift never starves the 2K-cycle window,
    // including slow 8-cycle walks down to 0.85 m/s.
    let f_stride_min = (cad_nom * 0.88) / 120.0;
    let seconds = ((2.0 * k + 1.75) / f_stride_min).clamp(2.6, 28.0);
    let raw_count = (seconds * HZ).round_ties_even() as usize + 1;

    // Constant-speed straight trajectory keeps Walk, Run, and Sprint in pure steady state
    // throughout [0, seconds] without a start-up speed ramp.
    let straight_frames: Vec<Frame> = (0..raw_count)
        .map(|i| {
            let t = i as f64 / HZ;
            let dist = speed_mps * t;
            Frame {
                speed: speed_mps,
                heading: 0.0,
                path: DVec3::new(0.0, 0.0, dist),
                distance: dist,
            }
        })
        .collect();

    let (mut steps, mut rng, t_axis) =
        timeline::decode(&straight_frames, Some(gait), seed, left_lead, None)?;
    let mut rendered = pose::render(&mut steps, &mut rng, &t_axis, None, detail)?;
    rendered.copy_within(PAD..PAD + raw_count, 0);
    rendered.truncate(raw_count);
    if rendered
        .iter()
        .any(|p| p.forward_kinematics_with_detail(detail).is_none())
    {
        return Err("non-finite stride output");
    }

    let phi_arr: Vec<f64> = steps[PAD..PAD + raw_count].iter().map(|s| s.phi).collect();
    let phi_first = phi_arr[0];
    let phi_last = phi_arr[raw_count - 1];
    if !phi_first.is_finite() || !phi_last.is_finite() || (phi_last - phi_first) < 2.0 * k + 0.25 {
        return Err("insufficient phase span for seamless cycle");
    }

    // Center the 2K-cycle cross-fade strictly inside the decoded interior.
    let margin = 0.5 * ((phi_last - phi_first) - 2.0 * k);
    let phi_0 = phi_first + margin;

    let idx_0 = phase_to_frame_index(&phi_arr, phi_0);
    let idx_k = phase_to_frame_index(&phi_arr, phi_0 + k);
    let raw_period_s = (idx_k - idx_0) / HZ;
    if !raw_period_s.is_finite() || raw_period_s <= 0.0 {
        return Err("invalid cycle period");
    }

    let m = ((raw_period_s * hz_f).round() as usize).max(MIN_LOOP_FRAMES);
    let period_s = (m as f64) / hz_f;

    let p0 = sample_pose51_catmull_rom(&rendered, idx_0, detail);
    let pk = sample_pose51_catmull_rom(&rendered, idx_k, detail);
    let idx_2k = phase_to_frame_index(&phi_arr, phi_0 + 2.0 * k);
    let p2k = sample_pose51_catmull_rom(&rendered, idx_2k, detail);

    // Mean K-cycle progression across the two consecutive K-cycle halves.
    let avg_dz = 0.5 * ((pk.root_pos.z - p0.root_pos.z) + (p2k.root_pos.z - pk.root_pos.z));
    let avg_dx = 0.5 * ((pk.root_pos.x - p0.root_pos.x) + (p2k.root_pos.x - pk.root_pos.x));
    let cycle_translation_m = DVec3::new(0.0, 0.0, avg_dz);

    // Detrended pose G(u) for u in [0, 2K]: identical stance/swing phase at u and u + K.
    let eval_detrended = |u: f64| -> Pose51 {
        let f_idx = phase_to_frame_index(&phi_arr, phi_0 + u);
        let mut p = sample_pose51_catmull_rom(&rendered, f_idx, detail);
        let frac = u / k;
        p.root_pos.x -= frac * avg_dx;
        p.root_pos.z -= frac * avg_dz;
        p
    };

    // Phase-locked 2K-cycle quintic cross-fade:
    //   P~(s) = blend(G(u + K), G(u), w(s)),  w(s) = 6s^5 - 15s^4 + 10s^3
    // produces exact C^0 wrap closure at s = 0 == 1 and smooth frame-resolution transitions
    // across the seam (piecewise Catmull-Rom resampling and linear/SLERP sampling).
    let mut frames = Vec::with_capacity(m + 1);
    for i in 0..=m {
        let s = (i as f64) / (m as f64);
        let u = k * s;
        let w = smoother(s, 0.0, 1.0);
        let a = eval_detrended(u + k);
        let b = eval_detrended(u);
        let mut blended = blend_pose51(&a, &b, w, detail);
        if root_mode == CycleRootMode::Advancing {
            blended.root_pos += cycle_translation_m * s;
        }
        frames.push(blended);
    }

    // Re-zero initial Z so loop starts at z = 0 while preserving natural lateral sway X and Y.
    let z0 = frames[0].root_pos.z;
    for frame in &mut frames {
        frame.root_pos.z -= z0;
    }

    finalize_cycle_frames(
        frames,
        period_s,
        hz_f,
        cycle_translation_m,
        root_mode,
        detail,
    )
}

fn build_realtime_gait_cycle(
    params: &GaitParams,
    speed_mps: f32,
    cycles: u32,
    hz_f: f64,
    root_mode: CycleRootMode,
    detail: Detail,
) -> Result<Cycle, &'static str> {
    if cycles == 0 || cycles > 16 {
        return Err("invalid cycle count");
    }
    let speed = if speed_mps.is_finite() {
        speed_mps.clamp(0.0, params.max_speed_mps.max(0.5))
    } else {
        0.0
    };
    let cad_hz = f64::from(params.cadence_hz(speed)).max(0.5);
    let single_period_s = 2.0 / cad_hz;
    let m = (((cycles as f64) * single_period_s * hz_f).round() as usize).max(MIN_LOOP_FRAMES);
    let period_s = (m as f64) / hz_f;
    let cycle_translation_m = DVec3::new(0.0, 0.0, f64::from(speed) * period_s);

    let mut held: Held<GaitMemo> = Held::new();
    let mut frames = Vec::with_capacity(m + 1);
    for i in 0..=m {
        let s = (i as f64) / (m as f64);
        let phase_rad = if i == m {
            0.0_f32
        } else {
            ((s * (cycles as f64)).rem_euclid(1.0) * TAU) as f32
        };
        let pose = evaluate_gait_held(params, phase_rad, speed, 0.0, &mut held);
        let mut p51 = Pose51::from(&pose);
        if root_mode == CycleRootMode::Advancing {
            p51.root_pos += cycle_translation_m * s;
        }
        frames.push(p51);
    }

    finalize_cycle_frames(
        frames,
        period_s,
        hz_f,
        cycle_translation_m,
        root_mode,
        detail,
    )
}

fn build_stairs_cycle(
    params: &StairParams,
    cycles: u32,
    hz_f: f64,
    root_mode: CycleRootMode,
    detail: Detail,
) -> Result<Cycle, &'static str> {
    if cycles == 0 || cycles > 16 {
        return Err("invalid cycle count");
    }
    let tread = f64::from(sanitize_f32(params.tread_m, 0.31, 0.249, 0.463));
    let rise = f64::from(sanitize_f32(params.rise_m, 0.176, -0.232, 0.232));
    let speed = f64::from(sanitize_f32(params.speed_mps, 1.154, 0.688, 3.15));
    let skip = if params.skip >= 2 { 2.0_f64 } else { 1.0_f64 };

    let single_dz = 2.0 * skip * tread;
    let single_dy = 2.0 * skip * rise;
    let single_period_s = single_dz / speed;
    let m = ((cycles as f64) * single_period_s * hz_f).round() as usize;
    if m < MIN_LOOP_FRAMES {
        return Err("sample rate too low for requested stair cycle speed");
    }
    let period_s = (m as f64) / hz_f;
    let cycle_translation_m = DVec3::new(
        0.0,
        (cycles as f64) * single_dy,
        (cycles as f64) * single_dz,
    );

    let mut held: Held<StairMemo> = Held::new();
    let mut frames = Vec::with_capacity(m + 1);
    for i in 0..=m {
        let s = (i as f64) / (m as f64);
        let phase = if i == m {
            0.0_f32
        } else {
            (s * (cycles as f64)).rem_euclid(1.0) as f32
        };
        let sample = sample_stair_phase_held(params, phase, &mut held);
        let mut p51 = Pose51::from(&sample.pose);
        if root_mode == CycleRootMode::Advancing {
            p51.root_pos += cycle_translation_m * s;
        }
        frames.push(p51);
    }

    finalize_cycle_frames(
        frames,
        period_s,
        hz_f,
        cycle_translation_m,
        root_mode,
        detail,
    )
}

fn build_crouch_move_cycle(
    crouch_01: f32,
    cycles: u32,
    hz_f: f64,
    root_mode: CycleRootMode,
    detail: Detail,
) -> Result<Cycle, &'static str> {
    if cycles == 0 || cycles > 16 {
        return Err("invalid cycle count");
    }
    let crouch = sanitize_f32(crouch_01, 0.0, 0.0, 1.0);
    let single_period_s = 1.15_f64;
    let m = (((cycles as f64) * single_period_s * hz_f).round() as usize).max(MIN_LOOP_FRAMES);
    let period_s = (m as f64) / hz_f;
    let cycle_translation_m = DVec3::new(0.0, 0.0, (cycles as f64) * 0.56 * f64::from(crouch));

    let mut held: Held<CrouchMoveMemo> = Held::new();
    let mut frames = Vec::with_capacity(m + 1);
    for i in 0..=m {
        let s = (i as f64) / (m as f64);
        let phase = if i == m {
            0.0_f32
        } else {
            (s * (cycles as f64)).rem_euclid(1.0) as f32
        };
        let sample = sample_crouch_move_held(crouch, phase, &mut held);
        let mut p51 = Pose51::from(&sample.pose);
        if root_mode == CycleRootMode::Advancing {
            p51.root_pos += cycle_translation_m * s;
        }
        frames.push(p51);
    }

    finalize_cycle_frames(
        frames,
        period_s,
        hz_f,
        cycle_translation_m,
        root_mode,
        detail,
    )
}

fn build_ladder_cycle(
    params: &LadderParams,
    cycles: u32,
    hz_f: f64,
    root_mode: CycleRootMode,
    detail: Detail,
) -> Result<Cycle, &'static str> {
    if cycles == 0 || cycles > 16 {
        return Err("invalid cycle count");
    }
    let rung_spacing = f64::from(sanitize_f32(params.rung_spacing_m, 0.30, 0.20, 0.42));
    let speed_f32 = sanitize_f32(params.climb_speed_mps, 0.60, -1.50, 1.50);
    let is_static = speed_f32.abs() <= 1e-6;
    let single_period_s = if is_static {
        1.5
    } else {
        (2.0 * rung_spacing) / f64::from(speed_f32.abs())
    };
    let raw_m = (cycles as f64) * single_period_s * hz_f;
    if !raw_m.is_finite() || raw_m > (MAX_CYCLE_FRAMES as f64) {
        return Err("ladder climb speed too slow for cycle frame budget");
    }
    let m = raw_m.round() as usize;
    if m < MIN_LOOP_FRAMES {
        return Err("sample rate too low for requested ladder cycle speed");
    }
    let period_s = (m as f64) / hz_f;

    let mut held: Held<LadderMemo> = Held::new();
    let sample0 = sample_ladder_climb_held(params, 0.0, &mut held);
    let cycle_translation_m = sample0.full_cycle_delta_m.as_dvec3() * (cycles as f64);

    let mut frames = Vec::with_capacity(m + 1);
    for i in 0..=m {
        let s = (i as f64) / (m as f64);
        let phase = if i == m {
            0.0_f32
        } else {
            (s * (cycles as f64)).rem_euclid(1.0) as f32
        };
        let sample = sample_ladder_climb_held(params, phase, &mut held);
        let mut p51 = Pose51::from(&sample.pose);
        if detail.includes_digits() {
            apply_analytical_grip(&mut p51, Side::Left, sample.left_hand_contact);
            apply_analytical_grip(&mut p51, Side::Right, sample.right_hand_contact);
        }
        if root_mode == CycleRootMode::Advancing {
            p51.root_pos += cycle_translation_m * s;
        }
        frames.push(p51);
    }

    finalize_cycle_frames(
        frames,
        period_s,
        hz_f,
        cycle_translation_m,
        root_mode,
        detail,
    )
}

fn build_seated_idle_cycle(
    params: &SeatingParams,
    cycles: u32,
    hz_f: f64,
    root_mode: CycleRootMode,
    detail: Detail,
) -> Result<Cycle, &'static str> {
    if cycles == 0 || cycles > 16 {
        return Err("invalid cycle count");
    }
    let rate = f64::from(sanitize_f32(params.breath_rate_hz, 0.23, 0.0, 0.80));
    let single_period_s = if rate <= 1e-6 {
        2.0
    } else if rate < 0.05 {
        return Err("seated idle breath_rate_hz must be 0 or >= 0.05 Hz");
    } else {
        2.0 / rate
    };
    let m = (((cycles as f64) * single_period_s * hz_f).round() as usize).max(MIN_LOOP_FRAMES);
    let period_s = (m as f64) / hz_f;
    let cycle_translation_m = DVec3::ZERO;

    let mut held: Held<SeatingMemo> = Held::new();
    let mut frames = Vec::with_capacity(m + 1);
    for i in 0..=m {
        let s = (i as f64) / (m as f64);
        // Evaluate at exact analytical breath/sway period so s = 0 == 1 wraps with zero seam.
        let t_s = if i == m {
            0.0_f32
        } else {
            (s * (cycles as f64) * single_period_s) as f32
        };
        let sample = sample_seated_idle_held(params, t_s, &mut held);
        frames.push(Pose51::from(&sample.pose));
    }

    finalize_cycle_frames(
        frames,
        period_s,
        hz_f,
        cycle_translation_m,
        root_mode,
        detail,
    )
}

fn finalize_cycle_frames(
    mut frames: Vec<Pose51>,
    period_s: f64,
    hz: f64,
    cycle_translation_m: DVec3,
    root_mode: CycleRootMode,
    detail: Detail,
) -> Result<Cycle, &'static str> {
    let m = frames.len().saturating_sub(1);
    if m < MIN_LOOP_FRAMES {
        return Err("cycle too short");
    }

    // Normalize rotations and enforce quaternion hemisphere continuity across i = 0..=m.
    // Under Detail::Body, skip all 30 digit slots (leaving them at DQuat::IDENTITY).
    match detail {
        Detail::Full => {
            for rot in &mut frames[0].rotations {
                *rot = unit(*rot).ok_or("non-finite cycle pose")?;
            }
            for i in 1..=m {
                for j in 0..JOINTS {
                    let mut q = unit(frames[i].rotations[j]).ok_or("non-finite cycle pose")?;
                    if q.dot(frames[i - 1].rotations[j]) < 0.0 {
                        q = -q;
                    }
                    frames[i].rotations[j] = q;
                }
            }
        }
        Detail::Body => {
            for &j in &BODY_PACKED_INDICES {
                frames[0].rotations[j] =
                    unit(frames[0].rotations[j]).ok_or("non-finite cycle pose")?;
            }
            for i in 1..=m {
                for &j in &BODY_PACKED_INDICES {
                    let mut q = unit(frames[i].rotations[j]).ok_or("non-finite cycle pose")?;
                    if q.dot(frames[i - 1].rotations[j]) < 0.0 {
                        q = -q;
                    }
                    frames[i].rotations[j] = q;
                }
            }
        }
    }

    // Exact C^0 endpoint closure in the matching quaternion hemisphere.
    let mut end = frames[0];
    match detail {
        Detail::Full => {
            for j in 0..JOINTS {
                if end.rotations[j].dot(frames[m - 1].rotations[j]) < 0.0 {
                    end.rotations[j] = -end.rotations[j];
                }
            }
        }
        Detail::Body => {
            for &j in &BODY_PACKED_INDICES {
                if end.rotations[j].dot(frames[m - 1].rotations[j]) < 0.0 {
                    end.rotations[j] = -end.rotations[j];
                }
            }
        }
    }
    if root_mode == CycleRootMode::Advancing {
        end.root_pos = frames[0].root_pos + cycle_translation_m;
    }
    frames[m] = end;

    if frames
        .iter()
        .any(|p| p.forward_kinematics_with_detail(detail).is_none())
    {
        return Err("non-finite cycle output");
    }

    Ok(Cycle {
        frames,
        period_s,
        hz,
        cycle_translation_m,
        root_mode,
        detail,
    })
}

/// Converts a target monotonic phase value into a continuous frame index in `phi_arr`.
fn phase_to_frame_index(phi_arr: &[f64], target_phi: f64) -> f64 {
    let n = phi_arr.len();
    debug_assert!(n >= 2);
    let hi = phi_arr.partition_point(|&p| p < target_phi).clamp(1, n - 1);
    let lo = hi - 1;
    let span = (phi_arr[hi] - phi_arr[lo]).max(1e-12);
    let u = ((target_phi - phi_arr[lo]) / span).clamp(0.0, 1.0);
    (lo as f64) + u
}

/// Smooth Catmull-Rom cubic resampling of a sign-continuous `Pose51` sequence at fractional `idx`.
fn sample_pose51_catmull_rom(poses: &[Pose51], idx: f64, detail: Detail) -> Pose51 {
    let n = poses.len();
    let max_i = n - 1;
    let base = (idx.floor() as isize).clamp(0, (max_i as isize).saturating_sub(1)) as usize;
    let t = (idx - base as f64).clamp(0.0, 1.0);

    let i0 = base.saturating_sub(1);
    let i1 = base;
    let i2 = (base + 1).min(max_i);
    let i3 = (base + 2).min(max_i);

    let root_pos = catmull_rom_vec3(
        poses[i0].root_pos,
        poses[i1].root_pos,
        poses[i2].root_pos,
        poses[i3].root_pos,
        t,
    );

    let mut rotations = [DQuat::IDENTITY; JOINTS];
    match detail {
        Detail::Full => {
            for (j, slot) in rotations.iter_mut().enumerate() {
                *slot = catmull_rom_quat(
                    poses[i0].rotations[j],
                    poses[i1].rotations[j],
                    poses[i2].rotations[j],
                    poses[i3].rotations[j],
                    t,
                );
            }
        }
        Detail::Body => {
            for &j in &BODY_PACKED_INDICES {
                rotations[j] = catmull_rom_quat(
                    poses[i0].rotations[j],
                    poses[i1].rotations[j],
                    poses[i2].rotations[j],
                    poses[i3].rotations[j],
                    t,
                );
            }
        }
    }

    Pose51 {
        root_pos,
        rotations,
    }
}

#[inline]
fn catmull_rom_f64(p0: f64, p1: f64, p2: f64, p3: f64, t: f64) -> f64 {
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * ((2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
}

#[inline]
fn catmull_rom_vec3(p0: DVec3, p1: DVec3, p2: DVec3, p3: DVec3, t: f64) -> DVec3 {
    DVec3::new(
        catmull_rom_f64(p0.x, p1.x, p2.x, p3.x, t),
        catmull_rom_f64(p0.y, p1.y, p2.y, p3.y, t),
        catmull_rom_f64(p0.z, p1.z, p2.z, p3.z, t),
    )
}

#[inline]
fn catmull_rom_quat(q0: DQuat, q1: DQuat, q2: DQuat, q3: DQuat, t: f64) -> DQuat {
    // Align all 4 stencil quaternions sequentially onto a shared hemisphere.
    let q1 = if q1.dot(q0) < 0.0 { -q1 } else { q1 };
    let q2 = if q2.dot(q1) < 0.0 { -q2 } else { q2 };
    let q3 = if q3.dot(q2) < 0.0 { -q3 } else { q3 };
    let blended = DQuat::from_xyzw(
        catmull_rom_f64(q0.x, q1.x, q2.x, q3.x, t),
        catmull_rom_f64(q0.y, q1.y, q2.y, q3.y, t),
        catmull_rom_f64(q0.z, q1.z, q2.z, q3.z, t),
        catmull_rom_f64(q0.w, q1.w, q2.w, q3.w, t),
    );
    unit(blended).unwrap_or(q1)
}

#[inline]
fn blend_pose51(a: &Pose51, b: &Pose51, w: f64, detail: Detail) -> Pose51 {
    let root_pos = a.root_pos.lerp(b.root_pos, w);
    let mut rotations = [DQuat::IDENTITY; JOINTS];
    match detail {
        Detail::Full => {
            for (j, slot) in rotations.iter_mut().enumerate() {
                let qa = a.rotations[j];
                let qb = if qa.dot(b.rotations[j]) < 0.0 {
                    -b.rotations[j]
                } else {
                    b.rotations[j]
                };
                *slot = unit(qa.slerp(qb, w)).unwrap_or(DQuat::IDENTITY);
            }
        }
        Detail::Body => {
            for &j in &BODY_PACKED_INDICES {
                let qa = a.rotations[j];
                let qb = if qa.dot(b.rotations[j]) < 0.0 {
                    -b.rotations[j]
                } else {
                    b.rotations[j]
                };
                rotations[j] = unit(qa.slerp(qb, w)).unwrap_or(DQuat::IDENTITY);
            }
        }
    }
    Pose51 {
        root_pos,
        rotations,
    }
}

#[inline(always)]
fn sample_joint(qa_raw: DQuat, qb_raw: DQuat, alpha: f64, same_frame: bool) -> DQuat {
    let qa = unit(qa_raw).unwrap_or(DQuat::IDENTITY);
    if alpha <= 0.0 || same_frame {
        return qa;
    }
    let qb = unit(qb_raw).unwrap_or(DQuat::IDENTITY);
    if qa == qb {
        return qa;
    }
    let qb_aligned = if qa.dot(qb) < 0.0 { -qb } else { qb };
    unit(qa.slerp(qb_aligned, alpha)).unwrap_or(DQuat::IDENTITY)
}

#[inline]
fn sanitize_pose51(p: &Pose51, detail: Detail) -> Pose51 {
    let root_pos = if p.root_pos.is_finite() {
        p.root_pos
    } else {
        DVec3::new(0.0, 0.91, 0.0)
    };
    let mut rotations = [DQuat::IDENTITY; JOINTS];
    match detail {
        Detail::Full => {
            for (j, slot) in rotations.iter_mut().enumerate() {
                *slot = unit(p.rotations[j]).unwrap_or(DQuat::IDENTITY);
            }
        }
        Detail::Body => {
            for &j in &BODY_PACKED_INDICES {
                rotations[j] = unit(p.rotations[j]).unwrap_or(DQuat::IDENTITY);
            }
        }
    }
    Pose51 {
        root_pos,
        rotations,
    }
}
