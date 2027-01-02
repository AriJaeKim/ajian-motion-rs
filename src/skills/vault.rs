//! Zero-allocation analytical obstacle vault evaluator ported from Ajian Motion `v6.5.0`
//! `skills65/engine/vault12.py`.
//!
//! Matches upstream style selection thresholds (`resolve_style`), frame-quantized clearance
//! duration and travel scheduling, C1 Hermite pelvis trajectories wired to `speed_mps` and
//! `exit_speed_mps`, and single/double/seat hand contact windows.

use core::f32::consts::PI;

use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::held::{DEFAULT_KEY_WORDS, Held, KeyPacker, SteadyKey};
use crate::rig::{DEFAULT_ANKLE_HEIGHT_M, orient_yzx};
use crate::skills::kin::{
    ease, eval_hermite, mirror_pose_x, mix, sanitize_f32, set_arm_chain, set_midline_chain,
    smoother, solve_leg_ik,
};
use crate::types::{DEFAULT_HIPS_Y_M, Pose};

/// Reference 60 Hz frame rate for `vault12.py::timebase` duration quantization.
const VAULT_TIMEBASE_HZ: f32 = 60.0;

/// Vault traversal style matching `vault12.py::Vault.style`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VaultStyle {
    /// Automatically choose style from obstacle height, depth, and approach speed.
    Auto,
    /// Single-hand speed vault.
    Single,
    /// Two-hand kong/double-plant vault.
    Double,
    /// Safety/seat pass vault.
    Seat,
}

/// Configuration for analytical obstacle vaulting matching `vault12.py::Vault`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VaultParams {
    /// Obstacle top height in metres (default: `0.866`, clamped to `[0.657, 1.078]`).
    pub height_m: f32,
    /// Obstacle depth along travel axis in metres (default: `0.162`, clamped to `[0.068, 0.394]`).
    pub depth_m: f32,
    /// Requested vault style (default: [`VaultStyle::Auto`]).
    pub style: VaultStyle,
    /// Approach speed in m/s (default: `3.725`, clamped to `[2.0, 5.447]`).
    pub speed_mps: f32,
    /// Optional departure speed in m/s (`0.0` reuses `speed_mps`; otherwise clamped to `[1.946, 5.337]`).
    pub exit_speed_mps: f32,
    /// Mirror traversal laterally when `true` (default: `false`).
    pub left: bool,
    /// Hand-exchange seat pass over deeper obstacles (default: `false`).
    pub exchange: bool,
    /// Arm reach multiplier (default: `1.0`, clamped to `[0.762, 1.26]`).
    pub arm: f32,
    /// Vault energy multiplier (default: `1.0`, clamped to `[0.76, 1.24]`).
    pub energy: f32,
}

impl Default for VaultParams {
    fn default() -> Self {
        Self {
            height_m: 0.866,
            depth_m: 0.162,
            style: VaultStyle::Auto,
            speed_mps: 3.725,
            exit_speed_mps: 0.0,
            left: false,
            exchange: false,
            arm: 1.0,
            energy: 1.0,
        }
    }
}

/// Output sample of [`sample_vault`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VaultSample {
    /// Full 22-joint humanoid pose at normalized phase `u`.
    pub pose: Pose,
    /// Resolved concrete vault style (never [`VaultStyle::Auto`]).
    pub style: VaultStyle,
    /// Frame-quantized vault clearance duration in seconds.
    pub duration_s: f32,
    /// Scheduled forward clearance travel distance in metres.
    pub travel_m: f32,
    /// Obstacle center Z location along travel axis in metres.
    pub obstacle_z_m: f32,
    /// Left hand obstacle contact weight in `[0, 1]`.
    pub left_hand_contact: f32,
    /// Right hand obstacle contact weight in `[0, 1]`.
    pub right_hand_contact: f32,
    /// Scheduled pelvis apex height above ground in metres.
    pub apex_height_m: f32,
}

/// Resolves [`VaultStyle::Auto`] (or hand-exchange override) using `vault12.py::schedule`
/// thresholds:
/// - `exchange == true` -> [`VaultStyle::Seat`]
/// - `height_m > 0.903 && speed_mps < 3.18` -> [`VaultStyle::Seat`]
/// - `speed_mps > 3.67 && depth_m < 0.27` -> [`VaultStyle::Single`]
/// - otherwise -> [`VaultStyle::Double`]
#[inline]
pub fn resolve_style(params: &VaultParams) -> VaultStyle {
    if params.exchange {
        return VaultStyle::Seat;
    }
    match params.style {
        VaultStyle::Auto => {
            let h = sanitize_f32(params.height_m, 0.866, 0.657, 1.078);
            let v = sanitize_f32(params.speed_mps, 3.725, 2.0, 5.447);
            let d = sanitize_f32(params.depth_m, 0.162, 0.068, 0.394);
            if h > 0.903 && v < 3.18 {
                VaultStyle::Seat
            } else if v > 3.67 && d < 0.27 {
                VaultStyle::Single
            } else {
                VaultStyle::Double
            }
        }
        concrete => concrete,
    }
}

impl SteadyKey<DEFAULT_KEY_WORDS> for VaultParams {
    fn steady_key(&self) -> [u32; DEFAULT_KEY_WORDS] {
        let mut p = KeyPacker::<DEFAULT_KEY_WORDS>::new();
        p.push_f32(self.height_m)
            .push_f32(self.depth_m)
            .push_u32(match self.style {
                VaultStyle::Auto => 0,
                VaultStyle::Single => 1,
                VaultStyle::Double => 2,
                VaultStyle::Seat => 3,
            })
            .push_f32(self.speed_mps)
            .push_f32(self.exit_speed_mps)
            .push_bool(self.left)
            .push_bool(self.exchange)
            .push_f32(self.arm)
            .push_f32(self.energy);
        p.finish()
    }
}

/// Phase-invariant vault schedule & Hermite knot tables cached in [`Held<VaultMemo>`].
#[derive(Debug, Clone, Copy)]
pub struct VaultMemo {
    style: VaultStyle,
    idx: usize,
    h: f32,
    left: bool,
    exchange: bool,
    arm_scale: f32,
    duration_s: f32,
    travel_m: f32,
    obstacle_z_m: f32,
    apex_height_m: f32,
    pre: f32,
    catch: f32,
    obs_half: f32,
    y_knots: [(f32, f32, f32); 9],
    z_knots: [(f32, f32, f32); 4],
    x_knots: [(f32, f32, f32); 7],
    r_open: f32,
    r_close: f32,
    hip_dip_double: f32,
    hip_dip_single: f32,
}

impl VaultMemo {
    /// Precomputes phase-invariant vault schedule and Hermite knot tables from `params`.
    pub fn new(params: &VaultParams) -> Self {
        let style = resolve_style(params);
        let idx = match style {
            VaultStyle::Single => 0usize,
            VaultStyle::Double => 1usize,
            VaultStyle::Seat | VaultStyle::Auto => 2usize,
        };

        let h = sanitize_f32(params.height_m, 0.866, 0.657, 1.078);
        let b = sanitize_f32(params.depth_m, 0.162, 0.068, 0.394);
        let v = sanitize_f32(params.speed_mps, 3.725, 2.0, 5.447);
        let exit_v = if params.exit_speed_mps.is_finite() && params.exit_speed_mps > 0.0 {
            sanitize_f32(params.exit_speed_mps, v, 1.946, 5.337)
        } else {
            v
        };
        let energy = sanitize_f32(params.energy, 1.0, 0.76, 1.24);
        let arm_scale = sanitize_f32(params.arm, 1.0, 0.762, 1.26);

        let ref_clip = [0.64_f32, 0.71, 0.70][idx];
        let drop = h - 1.0;
        let drive = ((v - 2.15) / 2.85).clamp(0.0, 1.0);
        let (lo, mut hi) = [(0.585_f32, 0.722), (0.605, 0.831), (0.592, 0.815)][idx];
        let style_dt = if idx == 0 {
            -0.031
        } else if idx == 2 {
            0.055
        } else {
            0.02
        };
        let mut time =
            0.40 * ref_clip + 0.60 * (0.74 - 0.125 * drive) + 0.242 * drop + 0.126 * (b - 0.156)
                - 0.073 * (energy - 1.0)
                + style_dt;
        if params.exchange {
            time += 0.063;
            hi = 0.881;
        }
        let duration_s =
            (time.clamp(lo, hi) * VAULT_TIMEBASE_HZ).round().max(1.0) / VAULT_TIMEBASE_HZ;

        let (normal, fast) = [(0.741_f32, 0.844), (0.578, 0.663), (0.568, 0.694)][idx];
        let mut travel_m = duration_s * (v * mix(normal, fast, drive)).clamp(1.566, 3.954);
        let min_travel = [1.365_f32, 1.123, 1.072][idx];
        let max_travel = [2.534_f32, 1.778, 1.858][idx];
        travel_m = (travel_m + 0.63 * (b - 0.156)).clamp(min_travel, max_travel);

        let mut divider = [0.554_f32, 0.428, 0.414][idx];
        if params.exchange {
            divider = 0.523;
            let take_span = 1.746 + 1.152 * (b - 0.237) + 0.128 * ease(h, 0.821, 1.048);
            travel_m = (travel_m * 1.021).clamp(take_span, 2.09);
        }
        let obstacle_z_m = divider * travel_m;

        let threshold = ((h - 0.666) / 0.378).clamp(0.0, 1.0);
        let mut apex_height_m = (h + [0.36_f32, 0.36, 0.36][idx] + 0.025 * (energy - 1.0))
            .max([1.14_f32, 1.15, 1.08][idx]);
        if params.exchange {
            apex_height_m = (h + 0.36 + 0.025 * (energy - 1.0)).max(1.08);
        }

        let y0 = [0.879_f32, 0.862, 0.889][idx] + 0.017 * threshold;
        let y1 = [0.839_f32, 0.818, 0.816][idx];
        let peak = duration_s * [0.543_f32, 0.494, 0.503][idx];
        let late_y = 0.707 - 0.031 * threshold;
        let pre = -0.097 - 0.019 * threshold;
        let catch = duration_s + 0.114 + 0.034 * threshold;
        let v0 = (apex_height_m - y0) / peak.max(0.05) * 1.67;
        let v1 = -((apex_height_m - y1) / (duration_s - peak).max(0.05) * 1.74).max(1.274);

        let y_knots = [
            (-0.346, 0.87, 0.0),
            (-0.213, 0.843, -0.456),
            (pre, 0.764 - 0.027 * threshold, 0.0),
            (0.0, y0, v0),
            (peak, apex_height_m, 0.0),
            (duration_s, y1, v1),
            (catch, late_y, 0.0),
            (catch + 0.207, 0.833, 0.416),
            (catch + 0.34, 0.856, 0.0),
        ];

        let half_d = 0.5 * duration_s;
        let z_knots = [
            (-half_d, -half_d * v, v),
            (0.0, 0.0, v),
            (duration_s, travel_m, exit_v),
            (duration_s + half_d, travel_m + half_d * exit_v, exit_v),
        ];

        let take_sign = if idx == 2 { -1.0_f32 } else { 1.0_f32 };
        let x_knots = [
            (-0.349, 0.0, 0.0),
            (pre, 0.024 * take_sign, 0.0),
            (0.0, 0.022 * take_sign, 0.0),
            (peak, -0.029, 0.0),
            (duration_s, 0.019, 0.0),
            (catch, 0.032, 0.0),
            (catch + 0.273, 0.0, 0.0),
        ];

        let (r_open, r_close) = if params.exchange {
            (0.211_f32, 0.548_f32)
        } else {
            [(0.237_f32, 0.649), (0.086, 0.675), (0.164, 0.642)][idx]
        };

        Self {
            style,
            idx,
            h,
            left: params.left,
            exchange: params.exchange,
            arm_scale,
            duration_s,
            travel_m,
            obstacle_z_m,
            apex_height_m,
            pre,
            catch,
            obs_half: 0.5 * b + 0.16,
            y_knots,
            z_knots,
            x_knots,
            r_open,
            r_close,
            hip_dip_double: 0.103 * (1.0 - ease(h, 0.68, 0.912)),
            hip_dip_single: 0.037 * (1.0 - ease(h, 0.68, 0.898)),
        }
    }
}

fn sample_vault_from_memo(memo: &VaultMemo, u: f32) -> VaultSample {
    let idx = memo.idx;
    let h = memo.h;
    let duration_s = memo.duration_s;
    let obstacle_z_m = memo.obstacle_z_m;
    let pre = memo.pre;
    let catch = memo.catch;
    let u_clamped = sanitize_f32(u, 0.0, -0.5, 1.5);

    let t = u_clamped * duration_s;
    let y_env =
        smoother(t, -0.306, pre - 0.017) * (1.0 - smoother(t, catch + 0.012, catch + 0.241));
    let mut hip_y = mix(DEFAULT_HIPS_Y_M, eval_hermite(t, &memo.y_knots), y_env);
    if idx == 1 {
        hip_y -= memo.hip_dip_double * (-((t - 0.067) / 0.156).powi(2)).exp();
    } else if idx == 0 {
        hip_y -= memo.hip_dip_single * (-((t - 0.302) / 0.139).powi(2)).exp();
    }
    if memo.exchange {
        hip_y -= 0.041 * (-((u_clamped - 0.64) / 0.19).powi(2)).exp();
    }

    let root_z = eval_hermite(t, &memo.z_knots);

    let x_env = smoother(t, -0.291, pre) * (1.0 - smoother(t, catch + 0.021, catch + 0.236));
    let hip_x = eval_hermite(t, &memo.x_knots) * x_env;

    let right_hand_contact = smoother(u_clamped, memo.r_open - 0.233, memo.r_open + 0.019)
        * (1.0 - smoother(u_clamped, memo.r_close - 0.029, memo.r_close + 0.236));

    let left_hand_contact = if memo.exchange {
        smoother(u_clamped, 0.552 - 0.233, 0.552 + 0.019)
            * (1.0 - smoother(u_clamped, 0.726 - 0.029, 0.726 + 0.236))
    } else if idx == 1 {
        smoother(u_clamped, 0.039 - 0.233, 0.039 + 0.019)
            * (1.0 - smoother(u_clamped, 0.243 - 0.029, 0.243 + 0.236))
    } else {
        0.0
    };

    let u01 = u_clamped.clamp(0.0, 1.0);
    let vault_env = smoother(u_clamped, -0.35, 0.05) * (1.0 - smoother(u_clamped, 0.92, 1.35));
    let obs_half = memo.obs_half;
    let body_dz = root_z - obstacle_z_m;
    let body_obs_dist = (body_dz * body_dz + 1.0e-3).sqrt();
    let body_over_obs =
        vault_env * (1.0 - smoother(body_obs_dist, obs_half + 0.10, obs_half + 0.75));
    let hip_deficit = (h + 0.26) - hip_y;
    hip_y += body_over_obs * 0.5 * (hip_deficit + (hip_deficit * hip_deficit + 0.0025).sqrt());
    let sin_u = (PI * u01).sin();
    let clear_bell = sin_u * sin_u * vault_env;
    let trunk_pitch = match idx {
        0 => 0.42 * clear_bell + 0.16 * vault_env,
        1 => 0.64 * clear_bell + 0.20 * vault_env,
        _ => 0.34 * clear_bell + 0.14 * vault_env,
    };
    let trunk_roll = match idx {
        0 => -0.30 * clear_bell,
        1 => 0.0,
        _ => -0.44 * clear_bell,
    };
    let trunk_yaw = match idx {
        0 => 0.26 * clear_bell,
        1 => 0.0,
        _ => 0.42 * clear_bell,
    };

    let mut pose = Pose {
        root_pos: Vec3::new(hip_x, hip_y, root_z),
        rotations: [glam::Quat::IDENTITY; crate::types::JointId::COUNT],
    };

    let q_hips = orient_yzx(trunk_pitch * 0.65, trunk_yaw * 0.55, trunk_roll * 0.65);
    let q_upper_chest_w = orient_yzx(trunk_pitch, trunk_yaw, trunk_roll);
    let q_head_w = orient_yzx(0.10 * vault_env, -trunk_yaw * 0.3, -trunk_roll * 0.5);
    let (q_hips, q_upper_chest_w) = set_midline_chain(&mut pose, q_hips, q_upper_chest_w, q_head_w);

    let obs_u_env = ease(u_clamped, -0.35, 0.25) * (1.0 - ease(u_clamped, 0.75, 1.35));
    for side in [-1.0_f32, 1.0_f32] {
        let lead_phase = if side < 0.0 {
            smoother(u_clamped, 0.101, 0.46) * (1.0 - smoother(u_clamped, 0.646, 1.023))
        } else {
            smoother(u_clamped, 0.391, 0.639) * (1.0 - smoother(u_clamped, 0.817, 1.032))
        };
        let tuck = mix(clear_bell, lead_phase, if idx == 1 { 0.25 } else { 0.65 });
        let raw_z = root_z - 0.05 * tuck + side * 0.04 * (1.0 - clear_bell) * vault_env;
        let dz_obs = raw_z - obstacle_z_m;
        let dist_obs_z = (dz_obs * dz_obs + 1.0e-3).sqrt();
        let over_obs = vault_env * (1.0 - smoother(dist_obs_z, obs_half, obs_half + 0.65));
        let tuck_env = 1.0 - (1.0 - obs_u_env) * (1.0 - over_obs);

        let hip_to_ankle_y = mix(DEFAULT_HIPS_Y_M - DEFAULT_ANKLE_HEIGHT_M, 0.14, tuck_env);
        let raw_lift = (hip_y - hip_to_ankle_y) - DEFAULT_ANKLE_HEIGHT_M;
        let lift_m = vault_env * (0.5 * (raw_lift + (raw_lift * raw_lift + 0.0004).sqrt()));

        let ankle_x = hip_x + side * (0.095 + 0.10 * tuck + 0.14 * tuck_env);
        let ankle_z = raw_z - 0.16 * tuck_env;
        let pole_outward_x = 0.14 + 0.28 * tuck * if idx == 1 { 0.7 } else { 1.0 };
        let foot_pitch = 0.10 * clear_bell * (1.0 - 0.8 * tuck_env);

        solve_leg_ik(
            &mut pose,
            q_hips,
            side,
            (ankle_x, ankle_z),
            0.0,
            lift_m,
            pole_outward_x,
            foot_pitch,
            trunk_yaw * 0.35 + side * 0.06,
            0.0,
        );
    }

    for (side, contact) in [(-1.0_f32, left_hand_contact), (1.0_f32, right_hand_contact)] {
        let reach_pitch = -mix(0.25 * clear_bell, 0.92 * memo.arm_scale, contact) * vault_env;
        let reach_roll = side * mix(0.26 * clear_bell + 0.10, 0.18, contact);
        let elbow_flex = -mix(0.65 * clear_bell + 0.18, 0.24, contact) * vault_env;
        let wrist_pitch = mix(-0.08, 0.52, contact) * vault_env;

        set_arm_chain(
            &mut pose,
            q_upper_chest_w,
            side,
            0.0,
            side * 0.08 * contact,
            reach_pitch,
            -side * 0.10 * contact,
            reach_roll,
            elbow_flex,
            wrist_pitch,
        );
    }

    let (final_pose, out_l, out_r) = if memo.left {
        (mirror_pose_x(&pose), right_hand_contact, left_hand_contact)
    } else {
        (pose, left_hand_contact, right_hand_contact)
    };

    VaultSample {
        pose: final_pose,
        style: memo.style,
        duration_s,
        travel_m: memo.travel_m,
        obstacle_z_m,
        left_hand_contact: out_l,
        right_hand_contact: out_r,
        apex_height_m: memo.apex_height_m,
    }
}

/// Evaluates an analytical, zero-allocation obstacle vault pose at normalized phase `u`.
///
/// `u = 0.0` corresponds to vault launch and `u = 1.0` to landing; extended pre/post phases
/// in `[-0.5, 1.5]` smoothly continue along matched entry/exit velocities.
pub fn sample_vault(params: &VaultParams, u: f32) -> VaultSample {
    let memo = VaultMemo::new(params);
    sample_vault_from_memo(&memo, u)
}

/// Evaluates an obstacle vault pose with zero-allocation [`Held<VaultMemo>`] memoization
/// across steady [`VaultParams`] windows.
///
/// Output is bit-for-bit identical to [`sample_vault`].
pub fn sample_vault_held(params: &VaultParams, u: f32, held: &mut Held<VaultMemo>) -> VaultSample {
    let memo = held.get_or_compute(params, VaultMemo::new);
    sample_vault_from_memo(memo, u)
}
