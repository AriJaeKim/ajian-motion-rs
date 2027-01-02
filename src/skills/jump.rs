//! Zero-allocation analytical jump evaluator ported from Ajian Motion `v6.5.0`
//! `skills65/engine/jump12.py`.
//!
//! Matches upstream frame-quantized ballistic `timebase` flight timing and `flight_z`
//! horizontal progression `distance * (0.411 * smoother(z, 0, 1) + 0.589 * z)` with C1
//! Hermite pelvis trajectories, IK-grounded load/landing feet, and arm countermovement.

use core::f32::consts::PI;

use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::held::{DEFAULT_KEY_WORDS, Held, KeyPacker, SteadyKey};
use crate::rig::orient_yzx;
use crate::skills::kin::{
    ease, eval_hermite, mix, sanitize_f32, set_arm_chain, set_midline_chain, smooth_max,
    smooth_min, smoother, solve_leg_ik,
};
use crate::types::{DEFAULT_HIPS_Y_M, Pose};

/// Standard gravitational acceleration in m/s² matching `jump12.py` (`9.81`).
pub const GRAVITY_MPS2: f32 = 9.81;

/// Jump archetype matching `jump12.py::Jump.action`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum JumpKind {
    /// Standing two-foot vertical/advance spring jump (`action = "spring"`).
    Spring,
    /// Running stride jump with optional elevation drop (`action = "stride"`).
    Stride,
    /// Drop-off jump from elevated ledge (`action = "drop"`).
    Drop,
}

/// Configuration for analytical jump evaluation matching `jump12.py::Jump`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct JumpParams {
    /// Jump archetype (default: [`JumpKind::Spring`]).
    pub kind: JumpKind,
    /// Apex height above takeoff in metres (default: `0.192`, clamped to `[0.072, 0.419]`).
    pub height_m: f32,
    /// Landing elevation drop below takeoff in metres (default: `0.0`, clamped to `[0.0, 1.546]`).
    pub drop_m: f32,
    /// Approach speed in m/s for `Stride`/`Drop` (default: `3.71`, clamped to `[0.0, 5.65]`).
    pub speed_mps: f32,
    /// Forward horizontal advance during `Spring` jump in metres (default: `0.0`, clamped to `[-0.345, 0.345]`).
    pub advance_m: f32,
    /// Lead-in time before takeoff in seconds (default: `1.39`, clamped to `[0.775, 19.0]`).
    pub before_s: f32,
    /// Follow-through time after landing in seconds (default: `1.65`, clamped to `[0.91, 19.0]`).
    pub after_s: f32,
    /// Arm swing amplitude multiplier (default: `1.0`, clamped to `[0.71, 1.26]`).
    pub arm: f32,
    /// Countermovement energy multiplier (default: `1.0`, clamped to `[0.64, 1.32]`).
    pub energy: f32,
    /// Reference sampling rate in Hz used by `timebase` (default: `60`, clamped to `[24, 144]`).
    pub hz: u32,
}

impl Default for JumpParams {
    fn default() -> Self {
        Self {
            kind: JumpKind::Spring,
            height_m: 0.192,
            drop_m: 0.0,
            speed_mps: 3.71,
            advance_m: 0.0,
            before_s: 1.39,
            after_s: 1.65,
            arm: 1.0,
            energy: 1.0,
            hz: 60,
        }
    }
}

/// Output sample of [`sample_jump`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct JumpSample {
    /// Full 22-joint humanoid pose at `t_s`.
    pub pose: Pose,
    /// Frame-quantized ballistic flight duration in seconds (takeoff at `t_s = 0.0`, landing at `t_s = flight_duration_s`).
    pub flight_duration_s: f32,
    /// Clamped normalized flight progress `z = (t_s / flight_duration_s).clamp(0.0, 1.0)`.
    pub normalized_flight: f32,
    /// Horizontal flight progression from [`flight_z`] in metres.
    pub flight_z_m: f32,
    /// Smooth `[0, 1]` airborne indicator.
    pub airborne: f32,
    /// Pelvis world Y height in metres.
    pub hip_height_m: f32,
    /// Trunk forward pitch in radians.
    pub trunk_pitch_rad: f32,
}

/// Computes raw continuous ballistic flight duration in seconds before `timebase` quantization.
#[inline]
pub fn ballistic_flight_s(params: &JumpParams) -> f32 {
    match params.kind {
        JumpKind::Spring => {
            let h = sanitize_f32(params.height_m, 0.192, 0.072, 0.349);
            2.0 * (2.0 * h / GRAVITY_MPS2).sqrt()
        }
        JumpKind::Stride => {
            let h = sanitize_f32(params.height_m, 0.192, 0.077, 0.419);
            let drop = sanitize_f32(params.drop_m, 0.0, 0.0, 1.24);
            (2.0 * h / GRAVITY_MPS2).sqrt() + (2.0 * (h + drop) / GRAVITY_MPS2).sqrt()
        }
        JumpKind::Drop => {
            let drop = sanitize_f32(params.drop_m, 0.45, 0.18, 1.546);
            (2.0 * drop / GRAVITY_MPS2).sqrt()
        }
    }
}

/// Computes frame-quantized `timebase` flight duration (`round(ballistic * hz) / hz`)
/// matching `jump12.py::timebase`.
#[inline]
pub fn flight_duration_s(params: &JumpParams) -> f32 {
    let hz = params.hz.clamp(24, 144) as f32;
    let raw = ballistic_flight_s(params);
    let n = (raw * hz).round().max(1.0);
    n / hz
}

/// Alias for [`flight_duration_s`] returning the quantized `timebase` flight duration in seconds.
#[inline]
pub fn timebase_flight_s(params: &JumpParams) -> f32 {
    flight_duration_s(params)
}

/// Returns the quantized `(-before_s, flight_duration_s + after_s)` evaluation window bounds
/// matching `jump12.py::timebase`.
#[inline]
pub fn timebase_bounds_s(params: &JumpParams) -> (f32, f32) {
    let hz = params.hz.clamp(24, 144) as f32;
    let before = sanitize_f32(params.before_s, 1.39, 0.775, 19.0);
    let after = sanitize_f32(params.after_s, 1.65, 0.91, 19.0);
    let n0 = (before * hz).round().max(1.0);
    let n1 = (after * hz).round().max(1.0);
    (-n0 / hz, flight_duration_s(params) + n1 / hz)
}

/// Horizontal foot/pelvis flight progression matching `jump12.py::flight_z`:
/// `distance * (0.411 * smoother(z, 0.0, 1.0) + 0.589 * z)` where `z = (t / d).clamp(0.0, 1.0)`.
#[inline]
pub fn flight_z(t_s: f32, d_s: f32, distance_m: f32) -> f32 {
    if !t_s.is_finite() || !d_s.is_finite() || !distance_m.is_finite() || d_s <= 1e-6 {
        return 0.0;
    }
    let z = (t_s / d_s).clamp(0.0, 1.0);
    distance_m * (0.411 * smoother(z, 0.0, 1.0) + 0.589 * z)
}

impl SteadyKey<DEFAULT_KEY_WORDS> for JumpParams {
    fn steady_key(&self) -> [u32; DEFAULT_KEY_WORDS] {
        let mut p = KeyPacker::<DEFAULT_KEY_WORDS>::new();
        p.push_u32(match self.kind {
            JumpKind::Spring => 0,
            JumpKind::Stride => 1,
            JumpKind::Drop => 2,
        })
        .push_f32(self.height_m)
        .push_f32(self.drop_m)
        .push_f32(self.speed_mps)
        .push_f32(self.advance_m)
        .push_f32(self.before_s)
        .push_f32(self.after_s)
        .push_f32(self.arm)
        .push_f32(self.energy)
        .push_u32(self.hz);
        p.finish()
    }
}

/// Time-invariant jump schedule & Hermite knot tables cached in [`Held<JumpMemo>`].
#[derive(Debug, Clone, Copy)]
pub struct JumpMemo {
    kind: JumpKind,
    d: f32,
    t_min: f32,
    t_max: f32,
    arm_scale: f32,
    drop: f32,
    distance: f32,
    gain: f32,
    prep: f32,
    touch: f32,
    w_in_start: f32,
    w_out_end: f32,
    y_rest_end: f32,
    y_knots: [(f32, f32, f32); 9],
    z_knots: [(f32, f32, f32); 8],
    lean_knots: [(f32, f32, f32); 9],
    look_knots: [(f32, f32, f32); 7],
    up_knots: [(f32, f32, f32); 11],
}

impl JumpMemo {
    /// Precomputes time-invariant ballistic schedule and Hermite knot tables from `params`.
    pub fn new(params: &JumpParams) -> Self {
        let d = flight_duration_s(params);
        let (t_min, t_max) = timebase_bounds_s(params);
        let arm_scale = sanitize_f32(params.arm, 1.0, 0.71, 1.26);
        let energy = sanitize_f32(params.energy, 1.0, 0.64, 1.32);

        let (height, drop, distance) = match params.kind {
            JumpKind::Spring => {
                let h = sanitize_f32(params.height_m, 0.192, 0.072, 0.349);
                let adv = sanitize_f32(params.advance_m, 0.0, -0.345, 0.345);
                (h, 0.0, adv)
            }
            JumpKind::Stride => {
                let h = sanitize_f32(params.height_m, 0.192, 0.077, 0.419);
                let dr = sanitize_f32(params.drop_m, 0.0, 0.0, 1.24);
                let spd = sanitize_f32(params.speed_mps, 3.71, 2.05, 5.65);
                (h, dr, spd * d * 0.78)
            }
            JumpKind::Drop => {
                let dr = sanitize_f32(params.drop_m, 0.45, 0.18, 1.546);
                let spd = sanitize_f32(params.speed_mps, 3.71, 2.05, 5.65);
                (0.04, dr, spd * d * 0.62)
            }
        };

        let v = distance / d.max(1e-4);
        let gain = ((height - 0.075) / 0.265).clamp(0.0, 1.0);
        let urge = (energy * (0.77 + 0.462 * gain)).clamp(0.596, 1.455);
        let crouch = 0.159 + 0.108 * gain + 0.026 * v.abs().min(4.0);
        let catch = 0.134 + 0.077 * gain + 0.012 * v.abs().min(4.0) + 0.06 * drop.min(1.0);
        let prep = -0.174 - 0.027 * gain;
        let touch = d + 0.132 + 0.038 * gain;

        let w_in_start = (-0.693_f32).max(t_min);
        let w_out_end = (touch + 0.65).min(t_max);

        let y0 = 0.932 + 0.012 * gain;
        let y1 = 0.914 + 0.006 * gain - drop;
        let vy = 0.5 * GRAVITY_MPS2 * d + (y1 - y0) / d.max(1e-4);
        let v_end = vy - GRAVITY_MPS2 * d;
        let y_rest_end = DEFAULT_HIPS_Y_M - drop;

        let y_knots = [
            (-0.66, DEFAULT_HIPS_Y_M, 0.0),
            (-0.496, 0.912, 0.0),
            (prep, 0.896 - crouch, 0.0),
            (0.0, y0, vy),
            (d, y1, v_end),
            (touch, (0.896 - drop - catch).max(0.42 - drop), 0.0),
            (touch + 0.337, y_rest_end + 0.002, 0.0),
            (touch + 0.54, y_rest_end - 0.009, 0.0),
            (touch + 0.77, y_rest_end, 0.0),
        ];

        let z_knots = [
            (-0.637, 0.0, 0.0),
            (-0.411, -0.01, -0.143),
            (
                prep - 0.016,
                -0.118 * urge + 0.028 * v.clamp(-2.0, 2.0),
                0.0,
            ),
            (0.0, 0.020, v),
            (d, distance + 0.020, v),
            (
                touch,
                distance + 0.047 * v.clamp(-2.0, 2.0) - 0.082 * urge,
                0.0,
            ),
            (touch + 0.36, distance + 0.013, 0.0),
            (touch + 0.678, distance, 0.0),
        ];

        let lean_knots = [
            (-0.65, 0.02, 0.0),
            (prep - 0.039, 0.526 * urge, 0.0),
            (0.0, 0.067, 0.0),
            (0.36 * d, -0.047, 0.0),
            (0.841 * d, 0.037, 0.0),
            (touch + 0.014, 0.408 * urge, 0.0),
            (touch + 0.332, 0.041, 0.0),
            (touch + 0.519, -0.008, 0.0),
            (touch + 0.806, 0.022, 0.0),
        ];

        let look_knots = [
            (-0.65, 0.04, 0.0),
            (prep - 0.097, 0.143, 0.0),
            (-0.045, -0.098, 0.0),
            (0.32 * d, -0.171, 0.0),
            (0.85 * d, 0.09, 0.0),
            (touch, 0.208, 0.0),
            (touch + 0.41, 0.021, 0.0),
        ];

        let up_knots = [
            (-0.68, -0.08, 0.0),
            (-0.477, 0.095, 0.0),
            (prep - 0.033, -0.838 * urge, 0.0),
            (-0.104, -0.338, 0.0),
            (0.0, 0.616 + 0.41 * gain, 0.0),
            (d * 0.35, 1.338 + 0.499 * gain, 0.0),
            (d * 0.79, 1.051 + 0.262 * gain, 0.0),
            (touch + 0.054, -0.602 * urge, 0.0),
            (touch + 0.281, 0.086, 0.0),
            (touch + 0.477, -0.15, 0.0),
            (touch + 0.681, -0.071, 0.0),
        ];

        Self {
            kind: params.kind,
            d,
            t_min,
            t_max,
            arm_scale,
            drop,
            distance,
            gain,
            prep,
            touch,
            w_in_start,
            w_out_end,
            y_rest_end,
            y_knots,
            z_knots,
            lean_knots,
            look_knots,
            up_knots,
        }
    }
}

fn sample_jump_from_memo(memo: &JumpMemo, t_s: f32) -> JumpSample {
    let d = memo.d;
    let t = sanitize_f32(t_s, 0.0, memo.t_min, memo.t_max);
    let prep = memo.prep;
    let touch = memo.touch;

    // Activity weight envelope bounded within `[t_min, t_max]` matching `jump12.py::spring`.
    let weight =
        smoother(t, memo.w_in_start, -0.241) * (1.0 - smoother(t, touch + 0.174, memo.w_out_end));
    let f = t / d.max(1e-4);
    let z_norm = f.clamp(0.0, 1.0);
    let fz = flight_z(t, d, memo.distance);
    let airborne = smoother(t, -0.02, 0.04) * (1.0 - smoother(t, d - 0.04, d + 0.02));

    let y_raw = eval_hermite(t, &memo.y_knots)
        - 0.014 * (-((t + 0.46) / 0.204).powi(2)).exp()
        - 0.015 * (-((t - touch - 0.356) / 0.142).powi(2)).exp();
    let rest_y_blend = mix(DEFAULT_HIPS_Y_M, memo.y_rest_end, smoother(f, 0.0, 1.0));
    let hip_y = mix(rest_y_blend, y_raw, weight);

    let z_hermite = eval_hermite(t, &memo.z_knots);
    let smooth_z = memo.distance * smoother(f, 0.0, 1.0);
    let root_z = mix(smooth_z, z_hermite, weight);

    let trunk_pitch = eval_hermite(t, &memo.lean_knots) * weight;
    let hip_pitch = (trunk_pitch * 0.511 - 0.054 * weight).clamp(-0.35, 0.65);
    let head_pitch = eval_hermite(t, &memo.look_knots) * weight;

    let mut pose = Pose {
        root_pos: Vec3::new(0.0, hip_y, root_z),
        rotations: [glam::Quat::IDENTITY; crate::types::JointId::COUNT],
    };

    let q_hips = orient_yzx(hip_pitch, 0.0, 0.0);
    let q_upper_chest_w = orient_yzx(trunk_pitch, 0.0, 0.0);
    let q_head_w = orient_yzx(head_pitch, 0.0, 0.0);
    let (q_hips, q_upper_chest_w) = set_midline_chain(&mut pose, q_hips, q_upper_chest_w, q_head_w);

    // Legs solved with IK against ground plane during load/landing and smooth airborne tuck.
    let load_bump = (-((t - prep) / 0.14).powi(2)).exp();
    let land_bump = (-((t - touch) / 0.15).powi(2)).exp();
    let sin_air = (PI * z_norm).sin();
    let air_bell = sin_air * sin_air * airborne;
    let floor_y = mix(0.0, -memo.drop, smoother(f, 0.0, 1.0));
    let stride_split_z = match memo.kind {
        JumpKind::Spring => 0.0,
        JumpKind::Stride => 0.18 * air_bell,
        JumpKind::Drop => 0.10 * air_bell,
    };

    let excess_y = hip_y - (floor_y + DEFAULT_HIPS_Y_M - 0.02);
    let toe_off_lift = 0.5 * (excess_y + (excess_y * excess_y + 0.0016).sqrt()) * weight;
    let air_lift = (0.14 + 0.16 * memo.gain) * air_bell + toe_off_lift;

    for side in [-1.0_f32, 1.0_f32] {
        let ankle_x = side * (0.095 + 0.015 * weight);
        let ankle_z = mix(smooth_z, root_z, airborne) + side * stride_split_z;
        let foot_pitch = (0.36 * air_bell) * weight;
        let toe_pitch = (-0.25 * ease(t, -0.08, 0.02) * (1.0 - ease(t, 0.08, 0.20))) * weight;
        let pole_outward_x = 0.12 + 0.06 * load_bump + 0.06 * land_bump;

        solve_leg_ik(
            &mut pose,
            q_hips,
            side,
            (ankle_x, ankle_z),
            floor_y,
            air_lift,
            pole_outward_x,
            foot_pitch,
            side * 0.06 * weight,
            toe_pitch,
        );
    }

    // Arm countermovement (`jump12.py::spring` `lift` style).
    let raw_arm_up = eval_hermite(t, &memo.up_knots) * memo.arm_scale;
    let bounded_arm_up = smooth_min(smooth_max(raw_arm_up, -1.1, 0.12), 2.2, 0.12) * weight;
    let elbow_bend = (0.35 + 0.32 * load_bump + 0.35 * land_bump + 0.20 * air_bell) * weight;

    for side in [-1.0_f32, 1.0_f32] {
        let upper_pitch = -bounded_arm_up;
        let upper_roll = side * (0.14 + 0.14 * airborne);
        set_arm_chain(
            &mut pose,
            q_upper_chest_w,
            side,
            0.0,
            side * 0.06 * airborne,
            upper_pitch,
            -side * 0.08 * weight,
            upper_roll,
            -elbow_bend,
            -0.08 * weight,
        );
    }

    JumpSample {
        pose,
        flight_duration_s: d,
        normalized_flight: z_norm,
        flight_z_m: fz,
        airborne,
        hip_height_m: hip_y,
        trunk_pitch_rad: trunk_pitch,
    }
}

/// Evaluates an analytical, zero-allocation jump pose at time `t_s` seconds relative to takeoff.
///
/// - `t_s < 0.0`: countermovement crouch and arm draw-back with IK-grounded feet.
/// - `0.0 <= t_s <= flight_duration_s`: ballistic flight arc.
/// - `t_s > flight_duration_s`: landing compression and recovery to standing.
pub fn sample_jump(params: &JumpParams, t_s: f32) -> JumpSample {
    let memo = JumpMemo::new(params);
    sample_jump_from_memo(&memo, t_s)
}

/// Evaluates an analytical jump pose with zero-allocation [`Held<JumpMemo>`] memoization
/// across steady [`JumpParams`] windows.
///
/// Output is bit-for-bit identical to [`sample_jump`].
pub fn sample_jump_held(params: &JumpParams, t_s: f32, held: &mut Held<JumpMemo>) -> JumpSample {
    let memo = held.get_or_compute(params, JumpMemo::new);
    sample_jump_from_memo(memo, t_s)
}
