//! Zero-allocation procedural bipedal gait evaluator and stateful walk-stop
//! follow-through controller ported from Ajian Motion's MIT `movement/locomotion.py`
//! and `movement/coordinated_run.py`.
//!
//! Coordinate frame: metres, `+Y` up, `+Z` forward, `+X` actor right (`-1` left, `+1` right).

use core::f32::consts::{PI, TAU};

use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};

use crate::held::{DEFAULT_KEY_WORDS, Held, KeyPacker, SteadyKey};
use crate::rig::{RestRig, orient_yzx, safe_normalize_quat};
use crate::types::{JointId, Pose};

const DEG: f32 = PI / 180.0;
const GRAVITY_MPS2: f32 = 9.81;

/// Configuration parameters for procedural walking, running, turning, and
/// critically damped walk-stop upper-body follow-through.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GaitParams {
    /// Speed (m/s) where walk-to-run transition begins (default: `1.9`).
    pub run_start_speed_mps: f32,
    /// Speed (m/s) where walk-to-run transition reaches full run (default: `2.9`).
    pub run_full_speed_mps: f32,
    /// Upper clamp for forward speed in metres/second (default: `5.0`).
    pub max_speed_mps: f32,
    /// Speed (m/s) at which stride amplitude reaches full walking weight (default: `0.95`).
    pub full_walk_speed_mps: f32,
    /// Global stride amplitude multiplier (default: `1.0`).
    pub stride_scale: f32,
    /// Global arm swing multiplier (default: `1.0`).
    pub arm_swing_scale: f32,
    /// Natural angular frequency `omega` (rad/s) for critically damped walk-stop settling (default: `9.0`).
    pub settle_omega_rad_s: f32,
    /// Upper-body forward pitch coupling gain for longitudinal speed changes (default: `0.065`).
    pub settle_pitch_gain: f32,
    /// Upper-body lateral roll coupling gain for turn/centripetal changes (default: `0.050`).
    pub settle_roll_gain: f32,
    /// Maximum follow-through pitch magnitude in radians (default: `0.28`).
    pub settle_max_pitch_rad: f32,
    /// Maximum follow-through roll magnitude in radians (default: `0.18`).
    pub settle_max_roll_rad: f32,
}

impl Default for GaitParams {
    fn default() -> Self {
        Self {
            run_start_speed_mps: 1.9,
            run_full_speed_mps: 2.9,
            max_speed_mps: 5.0,
            full_walk_speed_mps: 0.95,
            stride_scale: 1.0,
            arm_swing_scale: 1.0,
            settle_omega_rad_s: 9.0,
            settle_pitch_gain: 0.065,
            settle_roll_gain: 0.050,
            settle_max_pitch_rad: 0.28,
            settle_max_roll_rad: 0.18,
        }
    }
}

impl GaitParams {
    /// Returns the smooth `[0, 1]` walk-to-run blend factor at `speed_mps`.
    #[inline]
    pub fn run_blend(&self, speed_mps: f32) -> f32 {
        if !speed_mps.is_finite() {
            return 0.0;
        }
        smoothstep5(self.run_start_speed_mps, self.run_full_speed_mps, speed_mps)
    }

    /// Returns the smooth `[0, 1]` locomotion activity ramp (exact `0.0` at `speed_mps <= 0.0`).
    #[inline]
    pub fn activity(&self, speed_mps: f32) -> f32 {
        if !speed_mps.is_finite() || speed_mps <= 1e-5 {
            return 0.0;
        }
        let full = self.full_walk_speed_mps.max(0.1);
        smoothstep5(0.0, full, speed_mps)
    }

    /// Returns step cadence in steps/second, ported from Ajian `movement/locomotion.py::cadence`.
    #[inline]
    pub fn cadence_hz(&self, speed_mps: f32) -> f32 {
        let s = if speed_mps.is_finite() {
            speed_mps.clamp(0.0, self.max_speed_mps.max(0.5))
        } else {
            0.0
        };
        let walk_slope = if s <= 1.2 { 0.606 } else { 1.041 };
        let walk_cadence = (1.89 + walk_slope * (s - 1.2)).clamp(1.46, 2.21);
        let run_cadence = (2.72 + 0.36 * (s - 2.21)).clamp(2.43, 3.60);
        lerp(walk_cadence, run_cadence, self.run_blend(s))
    }
}

/// Persistent gait clock and critically damped upper-body walk-stop follow-through state.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GaitState {
    /// Current stride phase in radians (`[0, 2*PI)`, one full left+right stride cycle).
    pub phase_rad: f32,
    /// Previous step forward speed (m/s) used to detect deceleration/acceleration impulses.
    pub prev_speed_mps: f32,
    /// Previous step yaw turn rate (rad/s).
    pub prev_turn_rad_s: f32,
    /// Current critically damped upper-body pitch follow-through angle (radians, `+` = forward).
    pub settle_pitch_rad: f32,
    /// Time derivative of `settle_pitch_rad` (rad/s).
    pub settle_pitch_vel: f32,
    /// Current critically damped upper-body roll follow-through angle (radians).
    pub settle_roll_rad: f32,
    /// Time derivative of `settle_roll_rad` (rad/s).
    pub settle_roll_vel: f32,
}

impl Default for GaitState {
    fn default() -> Self {
        Self {
            phase_rad: 0.0,
            prev_speed_mps: 0.0,
            prev_turn_rad_s: 0.0,
            settle_pitch_rad: 0.0,
            settle_pitch_vel: 0.0,
            settle_roll_rad: 0.0,
            settle_roll_vel: 0.0,
        }
    }
}

impl GaitState {
    /// Resets phase and all follow-through oscillators back to zero rest state.
    #[inline]
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Returns `true` when both pitch and roll follow-through displacements and velocities
    /// are below `eps`.
    #[inline]
    pub fn is_settled(&self, eps: f32) -> bool {
        let e = eps.max(0.0);
        self.settle_pitch_rad.abs() <= e
            && self.settle_pitch_vel.abs() <= e
            && self.settle_roll_rad.abs() <= e
            && self.settle_roll_vel.abs() <= e
    }

    /// Advances gait phase and critically damped walk-stop upper-body follow-through by `dt_s`
    /// seconds and returns the resulting [`Pose`].
    ///
    /// Uses exact closed-form integration for the critically damped spring-damper
    /// (`zeta = 1.0`), guaranteeing unconditional stability and non-oscillatory decay
    /// to zero for any positive `dt_s` (with at most one zero crossing when initial
    /// displacement and velocity have opposing signs).
    pub fn step(
        &mut self,
        params: &GaitParams,
        dt_s: f32,
        speed_mps: f32,
        turn_rad_s: f32,
    ) -> Pose {
        let dt = if dt_s.is_finite() && dt_s > 0.0 {
            dt_s
        } else {
            0.0
        };
        let speed = if speed_mps.is_finite() {
            speed_mps.clamp(0.0, params.max_speed_mps.max(0.5))
        } else {
            0.0
        };
        let turn = if turn_rad_s.is_finite() {
            turn_rad_s.clamp(-6.0, 6.0)
        } else {
            0.0
        };

        let omega = if params.settle_omega_rad_s.is_finite() && params.settle_omega_rad_s > 0.1 {
            params.settle_omega_rad_s
        } else {
            9.0
        };

        // Inject inertial impulse when speed or lateral centripetal acceleration changes.
        let dv = speed - self.prev_speed_mps;
        let lat_accel_now = speed * turn;
        let lat_accel_prev = self.prev_speed_mps * self.prev_turn_rad_s;
        let d_lat = lat_accel_now - lat_accel_prev;

        if dv.abs() > 1e-6 {
            // Braking (dv < 0) pitches upper body forward (+X) via momentum.
            let max_v = params.settle_max_pitch_rad.abs() * omega * 2.5;
            let impulse = (-dv * params.settle_pitch_gain * omega).clamp(-max_v, max_v);
            self.settle_pitch_vel = (self.settle_pitch_vel + impulse).clamp(-max_v, max_v);
        }
        if d_lat.abs() > 1e-6 {
            let max_v = params.settle_max_roll_rad.abs() * omega * 2.5;
            let impulse = (-d_lat * params.settle_roll_gain * omega).clamp(-max_v, max_v);
            self.settle_roll_vel = (self.settle_roll_vel + impulse).clamp(-max_v, max_v);
        }

        // Exact closed-form critically damped update (zeta = 1).
        if dt > 0.0 {
            let (p_next, pv_next) =
                step_critically_damped(self.settle_pitch_rad, self.settle_pitch_vel, omega, dt);
            let max_p = params.settle_max_pitch_rad.abs();
            self.settle_pitch_rad = p_next.clamp(-max_p, max_p);
            self.settle_pitch_vel = pv_next;

            let (r_next, rv_next) =
                step_critically_damped(self.settle_roll_rad, self.settle_roll_vel, omega, dt);
            let max_r = params.settle_max_roll_rad.abs();
            self.settle_roll_rad = r_next.clamp(-max_r, max_r);
            self.settle_roll_vel = rv_next;

            // Advance stride clock (one full 2*PI cycle = two steps).
            if speed > 1e-5 {
                let phase_rate = PI * params.cadence_hz(speed);
                self.phase_rad = (self.phase_rad + phase_rate * dt).rem_euclid(TAU);
            }
        }

        self.prev_speed_mps = speed;
        self.prev_turn_rad_s = turn;

        let mut pose = evaluate_gait(params, self.phase_rad, speed, turn);
        self.apply_settle(&mut pose);
        pose
    }

    /// Applies the current upper-body follow-through settling angles onto `pose`.
    pub fn apply_settle(&self, pose: &mut Pose) {
        let p = self.settle_pitch_rad;
        let r = self.settle_roll_rad;
        if p.abs() <= 1e-7 && r.abs() <= 1e-7 {
            return;
        }

        // Distribute follow-through progressively up the kinematic chain (spine -> chest -> head)
        // with gentle inertial arm trail.
        let spine_q = orient_yzx(p * 0.35, 0.0, r * 0.35);
        let chest_q = orient_yzx(p * 0.35, 0.0, r * 0.35);
        let uchest_q = orient_yzx(p * 0.20, 0.0, r * 0.20);
        // Head counter-stabilizes slightly so gaze stays near horizon.
        let neck_q = orient_yzx(-p * 0.25, 0.0, -r * 0.20);
        let head_q = orient_yzx(-p * 0.25, 0.0, -r * 0.20);
        // Arms trail slightly forward on sudden stop.
        let arm_trail = orient_yzx(-p * 0.55, 0.0, 0.0);

        for (joint, delta) in [
            (JointId::Spine, spine_q),
            (JointId::Chest, chest_q),
            (JointId::UpperChest, uchest_q),
            (JointId::Neck, neck_q),
            (JointId::Head, head_q),
            (JointId::LeftUpperArm, arm_trail),
            (JointId::RightUpperArm, arm_trail),
        ] {
            let combined = safe_normalize_quat(pose.rot(joint) * delta);
            pose.set_rot(joint, combined);
        }

        // Subtle CoM forward-shift drop during strong follow-through.
        pose.root_pos.z += p * 0.06;
        pose.root_pos.y -= p.abs() * 0.025;
    }
}

/// Steady-window key combining [`GaitParams`] with steady forward speed and turn rate
/// for [`evaluate_gait_held`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaitSteadyInput {
    pub params: GaitParams,
    pub speed_mps: f32,
    pub turn_rad_s: f32,
}

impl SteadyKey<DEFAULT_KEY_WORDS> for GaitParams {
    fn steady_key(&self) -> [u32; DEFAULT_KEY_WORDS] {
        let mut p = KeyPacker::<DEFAULT_KEY_WORDS>::new();
        p.push_f32(self.run_start_speed_mps)
            .push_f32(self.run_full_speed_mps)
            .push_f32(self.max_speed_mps)
            .push_f32(self.full_walk_speed_mps)
            .push_f32(self.stride_scale)
            .push_f32(self.arm_swing_scale)
            .push_f32(self.settle_omega_rad_s)
            .push_f32(self.settle_pitch_gain)
            .push_f32(self.settle_roll_gain)
            .push_f32(self.settle_max_pitch_rad)
            .push_f32(self.settle_max_roll_rad);
        p.finish()
    }
}

impl SteadyKey<DEFAULT_KEY_WORDS> for GaitSteadyInput {
    fn steady_key(&self) -> [u32; DEFAULT_KEY_WORDS] {
        let mut p = KeyPacker::<DEFAULT_KEY_WORDS>::new();
        p.push_f32(self.params.run_start_speed_mps)
            .push_f32(self.params.run_full_speed_mps)
            .push_f32(self.params.max_speed_mps)
            .push_f32(self.params.full_walk_speed_mps)
            .push_f32(self.params.stride_scale)
            .push_f32(self.params.arm_swing_scale)
            .push_f32(self.params.settle_omega_rad_s)
            .push_f32(self.params.settle_pitch_gain)
            .push_f32(self.params.settle_roll_gain)
            .push_f32(self.params.settle_max_pitch_rad)
            .push_f32(self.params.settle_max_roll_rad)
            .push_f32(self.speed_mps)
            .push_f32(self.turn_rad_s);
        p.finish()
    }
}

/// Phase-invariant gait parameters cached in [`Held<GaitMemo>`] across steady-speed windows.
#[derive(Debug, Clone, Copy)]
pub struct GaitMemo {
    is_rest: bool,
    act: f32,
    run: f32,
    stride_scale: f32,
    speed_gain: f32,
    turn: f32,
    stance: f32,
    air: f32,
    turn_bank: f32,
    turn_head_yaw: f32,
    turn_chest_yaw: f32,
    leg_scale: f32,
    arm_amp: f32,
    root_y_scale: f32,
    walk_drop_step_bias: f32,
    run_drop_step_bias: f32,
    run_spring_coeff: f32,
    run_flight_coeff: f32,
}

impl GaitMemo {
    /// Precomputes phase-invariant gait terms for `(params, speed_mps, turn_rad_s)`.
    #[inline]
    pub fn new(params: &GaitParams, speed_mps: f32, turn_rad_s: f32) -> Self {
        let speed = if speed_mps.is_finite() {
            speed_mps.clamp(0.0, params.max_speed_mps.max(0.5))
        } else {
            0.0
        };
        let turn = if turn_rad_s.is_finite() {
            turn_rad_s.clamp(-6.0, 6.0)
        } else {
            0.0
        };
        let act = params.activity(speed);
        let is_rest = act <= 1e-6 && turn.abs() <= 1e-6;
        if is_rest {
            return Self {
                is_rest: true,
                act: 0.0,
                run: 0.0,
                stride_scale: 0.0,
                speed_gain: 0.0,
                turn: 0.0,
                stance: 0.604,
                air: 0.396,
                turn_bank: 0.0,
                turn_head_yaw: 0.0,
                turn_chest_yaw: 0.0,
                leg_scale: 0.0,
                arm_amp: 0.0,
                root_y_scale: 0.0,
                walk_drop_step_bias: 0.0,
                run_drop_step_bias: 0.0,
                run_spring_coeff: 0.0,
                run_flight_coeff: 0.0,
            };
        }

        let run = params.run_blend(speed);
        let stride_scale = params.stride_scale.clamp(0.0, 2.0);
        let arm_scale = params.arm_swing_scale.clamp(0.0, 2.0);
        let speed_gain = act * stride_scale * (0.65 + 0.35 * (speed / 1.2).clamp(0.0, 1.8));
        let rate = params.cadence_hz(speed);
        let step_len = if rate > 1e-3 { speed / rate } else { 0.0 };

        let stance = (0.604 - 0.073 * (speed - 3.42)).clamp(0.46, 0.72);
        let air = (1.0 - stance).max(0.15);
        let half_air = air / (2.0 * rate.max(1.5));
        let turn_bank = (speed * turn * 0.055).clamp(-0.22, 0.22);
        let turn_head_yaw = (turn * 0.14).clamp(-0.35, 0.35);
        let turn_chest_yaw = (turn * 0.07).clamp(-0.20, 0.20);
        let leg_scale = speed_gain.min(1.5);
        let arm_amp = (act * arm_scale * lerp(0.75 + 0.35 * step_len, 1.0, run)).clamp(0.0, 1.8);

        Self {
            is_rest: false,
            act,
            run,
            stride_scale,
            speed_gain,
            turn,
            stance,
            air,
            turn_bank,
            turn_head_yaw,
            turn_chest_yaw,
            leg_scale,
            arm_amp,
            root_y_scale: act * stride_scale.min(1.3),
            walk_drop_step_bias: -0.0364 - 0.055 * (step_len - 0.635).max(0.0),
            run_drop_step_bias: -0.055 - 0.045 * (step_len - 0.90).clamp(-0.2, 0.4),
            run_spring_coeff: -GRAVITY_MPS2 * half_air * stance / (rate.max(1.5) * PI),
            run_flight_coeff: 0.5 * GRAVITY_MPS2 * half_air * half_air,
        }
    }
}

fn evaluate_gait_from_memo(memo: &GaitMemo, phase_rad: f32) -> Pose {
    if memo.is_rest {
        return Pose::default();
    }

    let phi = if phase_rad.is_finite() {
        phase_rad.rem_euclid(TAU)
    } else {
        0.0
    };

    let act = memo.act;
    let run = memo.run;
    let stride_scale = memo.stride_scale;
    let speed_gain = memo.speed_gain;
    let turn = memo.turn;

    let mut pose = Pose::default();

    // -------------------------------------------------------------------------
    // 1. Root pelvis translation: lateral sway, stance drop, run flight bounce, surge.
    // -------------------------------------------------------------------------
    let p2 = 2.0 * phi;
    let p4 = 4.0 * phi;

    // Lateral hip sway (odd harmonic -> negates cleanly at phi + PI).
    let sway_walk = 0.024 * (phi - 0.136).sin();
    let sway_run = 0.0147 * (phi + 0.406).sin();
    let root_x = lerp(sway_walk, sway_run, run) * act * stride_scale;

    // Vertical pelvis trajectory (even harmonic / half-cycle periodic -> symmetric at phi + PI).
    let walk_drop =
        memo.walk_drop_step_bias - 0.01705 * (p2 - 0.25).cos() + 0.0008 * (p4 - 1.04).sin();

    // Ajian `coordinated_run.py` C1-matched flight parabola + support compression.
    let u_step = (phi / PI).rem_euclid(1.0);
    let run_bounce = if u_step <= memo.stance {
        let s = (u_step / memo.stance).clamp(0.0, 1.0);
        let spring = (PI * s).sin();
        memo.run_spring_coeff * spring - 0.0083 * spring * spring
    } else {
        let ua = ((u_step - memo.stance) / memo.air).clamp(0.0, 1.0);
        let k = ua - 0.5;
        memo.run_flight_coeff * (1.0 - 4.0 * k * k)
    };
    let run_drop = memo.run_drop_step_bias + run_bounce;
    let root_y = lerp(walk_drop, run_drop, run) * memo.root_y_scale;

    // Forward-back surge (double-frequency per stride).
    let surge_walk = -0.0032 * (p2 - 0.25).sin();
    let surge_run = -0.0062 * (p2 - 0.46).sin();
    let root_z = lerp(surge_walk, surge_run, run) * act * stride_scale;

    // Absolute hip world position in metres (+Y up, rest hip height = RestRig::DEFAULT_HIPS_Y_M).
    pose.root_pos = Vec3::new(root_x, RestRig::DEFAULT_HIPS_Y_M + root_y, root_z);

    // -------------------------------------------------------------------------
    // 2. Pelvis & trunk counter-rotation (computed in world space, converted to local).
    // -------------------------------------------------------------------------
    let turn_bank = memo.turn_bank;
    let turn_head_yaw = memo.turn_head_yaw;
    let turn_chest_yaw = memo.turn_chest_yaw;

    let hip_pitch = lerp(
        2.47 + 0.90 * (p2 - 0.78).sin(),
        7.40 + 0.96 * (p2 - 0.69).sin(),
        run,
    ) * DEG
        * act;
    let hip_yaw = lerp(
        -7.47 * (phi - 0.047).cos(),
        -8.96 * (phi - 0.052).cos(),
        run,
    ) * DEG
        * speed_gain.min(1.4);
    let hip_roll =
        lerp(3.05 * (phi + 0.31).sin(), 3.54 * (phi + 0.48).sin(), run) * DEG * speed_gain.min(1.4)
            - turn_bank * 0.55;

    let chest_pitch = lerp(
        2.41 + 0.56 * (p2 - 0.69).sin(),
        7.80 + 0.91 * (p2 - 0.69).sin(),
        run,
    ) * DEG
        * act;
    let chest_yaw = lerp(4.85 * (phi - 0.317).cos(), 10.50 * (phi - 0.30).cos(), run)
        * DEG
        * speed_gain.min(1.4)
        + turn_chest_yaw;
    let chest_roll = lerp(
        -1.825 * (phi + 0.102).sin(),
        -2.91 * (phi + 0.31).sin(),
        run,
    ) * DEG
        * speed_gain.min(1.4)
        - turn_bank * 0.45;

    let head_pitch = lerp(
        1.20 + 0.57 * (p2 - 1.44).sin(),
        2.34 + 0.72 * (p2 - 0.76).sin(),
        run,
    ) * DEG
        * act;
    let head_yaw =
        lerp(1.24 * (phi - 0.86).cos(), 1.38 * (phi - 0.81).cos(), run) * DEG * act + turn_head_yaw;
    let head_roll = lerp(-0.89 * (phi - 0.49).sin(), -1.19 * (phi - 0.24).sin(), run) * DEG * act
        - turn_bank * 0.15;

    let q_hips = orient_yzx(hip_pitch, hip_yaw, hip_roll);
    let q_upper_chest_w = orient_yzx(chest_pitch, chest_yaw, chest_roll);
    let q_spine_w = q_hips.slerp(q_upper_chest_w, 0.38);
    let q_chest_w = q_hips.slerp(q_upper_chest_w, 0.72);
    let q_head_w = orient_yzx(head_pitch, head_yaw, head_roll);
    let q_neck_w = q_upper_chest_w.slerp(q_head_w, 0.46);

    pose.set_rot(JointId::Hips, q_hips);
    pose.set_rot(JointId::Spine, q_hips.conjugate() * q_spine_w);
    pose.set_rot(JointId::Chest, q_spine_w.conjugate() * q_chest_w);
    pose.set_rot(JointId::UpperChest, q_chest_w.conjugate() * q_upper_chest_w);
    pose.set_rot(JointId::Neck, q_upper_chest_w.conjugate() * q_neck_w);
    pose.set_rot(JointId::Head, q_neck_w.conjugate() * q_head_w);

    // -------------------------------------------------------------------------
    // 3. Legs: hip swing, biomechanical knee lift, Ajian foot roll & toe rocker.
    // -------------------------------------------------------------------------
    let leg_scale = memo.leg_scale;
    for &(side, upper, lower, foot, toe) in &[
        (
            -1.0_f32,
            JointId::LeftUpperLeg,
            JointId::LeftLowerLeg,
            JointId::LeftFoot,
            JointId::LeftToe,
        ),
        (
            1.0_f32,
            JointId::RightUpperLeg,
            JointId::RightLowerLeg,
            JointId::RightFoot,
            JointId::RightToe,
        ),
    ] {
        // Right leg starts at heel-strike at phi = 0; left leg is offset by PI (half stride).
        let leg_phi = if side > 0.0 {
            phi
        } else {
            (phi + PI).rem_euclid(TAU)
        };
        let u = leg_phi / TAU;

        // Hip flexion (negative X rotates leg forward +Z; positive X rotates leg backward -Z).
        let thigh_walk = eval_periodic_hermite(&WALK_THIGH_PITCH_DEG, u);
        let thigh_run = eval_periodic_hermite(&RUN_THIGH_PITCH_DEG, u);
        let thigh_world_pitch = lerp(thigh_walk, thigh_run, run) * DEG * leg_scale;

        // Subtle external foot-out yaw and swing flare (matches `locomotion.py::path`).
        let swing_flare = span5(u, 0.55, 0.734, 0.825, 0.974);
        let foot_out_yaw = side * lerp(5.27, 3.9, run) * DEG * act
            + side * 1.45 * DEG * swing_flare * act
            + turn * 0.08 * act;
        let hip_abduction = -side * (1.8 + 2.2 * swing_flare) * DEG * act;

        // Knee flexion (positive X bends shank anatomically backward -Z).
        let knee_walk = eval_periodic_hermite(&WALK_KNEE_FLEX_DEG, u).max(0.0);
        let knee_run = eval_periodic_hermite(&RUN_KNEE_FLEX_DEG, u).max(0.0);
        let knee_flex = lerp(knee_walk, knee_run, run) * DEG * leg_scale;

        // Foot world pitch & toe dorsiflexion ported from `locomotion.py::footart`.
        let foot_walk = eval_periodic_hermite(&WALK_FOOT_PITCH_DEG, u);
        let foot_run = eval_periodic_hermite(&RUN_FOOT_PITCH_DEG, u);
        let foot_world_pitch = lerp(foot_walk, foot_run, run) * DEG * leg_scale;

        let toe_walk = eval_periodic_hermite(&WALK_TOE_BEND_DEG, u);
        let toe_run = eval_periodic_hermite(&RUN_TOE_BEND_DEG, u);
        // Negative X pitches toes upward relative to plantarflexed foot during push-off.
        let toe_local_pitch = -lerp(toe_walk, toe_run, run).max(0.0) * DEG * leg_scale;

        let q_upper_w = orient_yzx(thigh_world_pitch, foot_out_yaw * 0.45, hip_abduction);
        let q_upper_local = q_hips.conjugate() * q_upper_w;

        let q_lower_local = Quat::from_rotation_x(knee_flex);
        let q_lower_w = safe_normalize_quat(q_upper_w * q_lower_local);

        let q_foot_w = orient_yzx(foot_world_pitch, foot_out_yaw, 0.0);
        let q_foot_local = q_lower_w.conjugate() * q_foot_w;
        let q_toe_local = Quat::from_rotation_x(toe_local_pitch);

        pose.set_rot(upper, q_upper_local);
        pose.set_rot(lower, q_lower_local);
        pose.set_rot(foot, q_foot_local);
        pose.set_rot(toe, q_toe_local);
    }

    // -------------------------------------------------------------------------
    // 4. Arms: contralateral shoulder protraction, humerus swing, lagged elbow & wrist.
    // -------------------------------------------------------------------------
    let arm_amp = memo.arm_amp;
    for &(side, shoulder, upper, lower, hand) in &[
        (
            -1.0_f32,
            JointId::LeftShoulder,
            JointId::LeftUpperArm,
            JointId::LeftLowerArm,
            JointId::LeftHand,
        ),
        (
            1.0_f32,
            JointId::RightShoulder,
            JointId::RightUpperArm,
            JointId::RightLowerArm,
            JointId::RightHand,
        ),
    ] {
        // Matches `locomotion.py::movearms`: u = phi for right (+1), phi + PI for left (-1).
        let u = if side > 0.0 {
            phi
        } else {
            (phi + PI).rem_euclid(TAU)
        };

        // Clavicle protraction & lift.
        let reach = -lerp(4.24, 6.70, run) * (u - 0.246).cos() * DEG * arm_amp;
        let rise = (0.81 * (u + 0.47).sin() + 0.38 * (2.0 * u - 0.44).cos()) * DEG * arm_amp;
        let q_shoulder_local = orient_yzx(0.0, -side * reach, side * rise);
        let q_shoulder_w = safe_normalize_quat(q_upper_chest_w * q_shoulder_local);

        // Upper-arm swing (`+X` swings backward, `-X` swings forward; contralateral to same-side leg).
        let ua_walk = 3.97 + 14.64 * (u - 0.304).cos() + 0.75 * (2.0 * u - 0.20).sin();
        let ua_run = 13.70 + 30.70 * (u - 0.250).cos() + 1.15 * (2.0 * u - 0.80).sin();
        let ua_pitch = lerp(ua_walk, ua_run, run) * DEG * arm_amp;

        // Lateral hip clearance (roll arm gently away from thigh during pass-by).
        let lat_walk = 4.5 + 1.61 * (u - 0.12).cos() + 1.10 * (2.0 * u + 0.51).sin();
        let lat_run = 8.5 + 4.15 * (u - 0.172).cos() + 1.42 * (2.0 * u - 0.51).sin();
        let ua_roll = side * lerp(lat_walk, lat_run, run) * DEG * act;
        let inward_walk = 3.92 - 6.40 * (u - 0.372).cos();
        let inward_run = 7.60 - 13.10 * (u - 0.310).cos();
        let ua_yaw = -side * lerp(inward_walk, inward_run, run) * DEG * act;

        let q_upper_w = orient_yzx(ua_pitch, chest_yaw * 0.4 + ua_yaw, ua_roll);
        let q_upper_local = q_shoulder_w.conjugate() * q_upper_w;

        // Elbow flexion (negative X bends forearm forward +Z; phase-lagged behind humerus).
        let ba_walk = (15.0 - 6.23 * (u - 0.02).cos() + 0.79 * (2.0 * u + 0.28).cos()).max(3.0);
        let ba_run = (84.0 - 6.62 * (u - 0.173).cos() + 3.31 * (2.0 * u - 0.42).sin()).max(45.0);
        let elbow_flex = -lerp(ba_walk, ba_run, run) * DEG * act;
        let q_lower_local = orient_yzx(elbow_flex, -side * lerp(5.0, 14.0, run) * DEG * act, 0.0);

        // Wrist follow-through (lags forearm by ~0.20 rad).
        let wrist_pitch = (-3.5 + 4.5 * (u - 0.695).cos()) * DEG * arm_amp;
        let wrist_roll = -side * 3.0 * DEG * act;
        let q_hand_local = orient_yzx(wrist_pitch, 0.0, wrist_roll);

        pose.set_rot(shoulder, q_shoulder_local);
        pose.set_rot(upper, q_upper_local);
        pose.set_rot(lower, q_lower_local);
        pose.set_rot(hand, q_hand_local);
    }

    pose
}

/// Evaluates a zero-allocation procedural humanoid gait [`Pose`] at stride phase `phase_rad`
/// (`0..2*PI`), forward speed `speed_mps`, and yaw turn rate `turn_rad_s`.
///
/// Guarantees:
/// - **Exact zero-speed rest:** returns [`Pose::default`] when `speed_mps <= 0.0` and
///   `turn_rad_s == 0.0`.
/// - **Exact `2*PI` periodicity** and **$C^1$ continuity** across all phases and speeds.
/// - **Exact bilateral symmetry** when `turn_rad_s == 0.0`: advancing `phase_rad` by `PI`
///   mirrors left/right limbs and negates midline lateral sway, yaw, and roll.
pub fn evaluate_gait(params: &GaitParams, phase_rad: f32, speed_mps: f32, turn_rad_s: f32) -> Pose {
    let memo = GaitMemo::new(params, speed_mps, turn_rad_s);
    evaluate_gait_from_memo(&memo, phase_rad)
}

/// Evaluates a procedural gait [`Pose`] with zero-allocation [`Held<GaitMemo>`] memoization
/// across steady `(params, speed_mps, turn_rad_s)` windows.
///
/// Output is bit-for-bit identical to [`evaluate_gait`].
pub fn evaluate_gait_held(
    params: &GaitParams,
    phase_rad: f32,
    speed_mps: f32,
    turn_rad_s: f32,
    held: &mut Held<GaitMemo>,
) -> Pose {
    let key = GaitSteadyInput {
        params: *params,
        speed_mps,
        turn_rad_s,
    };
    let memo = held.get_or_compute(&key, |k| {
        GaitMemo::new(&k.params, k.speed_mps, k.turn_rad_s)
    });
    evaluate_gait_from_memo(memo, phase_rad)
}

/// Exact closed-form step for a critically damped (`zeta = 1`) harmonic oscillator.
#[inline]
fn step_critically_damped(x: f32, v: f32, omega: f32, dt: f32) -> (f32, f32) {
    let decay = (-omega * dt).exp();
    let b = v + omega * x;
    let next_x = decay * (x + b * dt);
    let next_v = decay * (v - omega * b * dt);
    (next_x, next_v)
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Quintic smoothstep matching Ajian `movement/compose.py::step`.
#[inline]
fn smoothstep5(edge0: f32, edge1: f32, x: f32) -> f32 {
    if (edge1 - edge0).abs() <= 1e-6 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let u = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
}

#[inline]
fn span5(u: f32, a: f32, b: f32, c: f32, d: f32) -> f32 {
    smoothstep5(a, b, u) - smoothstep5(c, d, u)
}

/// Zero-allocation periodic Catmull-Rom / PCHIP-style monotonic cubic Hermite evaluator
/// over a sorted keyframe slice `[(u_0, y_0), ..., (u_{n-1}, y_{n-1})]` with `u_0 = 0.0`,
/// `u_{n-1} = 1.0`, and `y_0 == y_{n-1}`.
fn eval_periodic_hermite(keys: &[(f32, f32)], u_raw: f32) -> f32 {
    let n = keys.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return keys[0].1;
    }

    let u = u_raw.rem_euclid(1.0);
    let last = n - 1;

    // Locate segment [i, i + 1] containing u.
    let mut i = 0;
    while i + 1 < last && u >= keys[i + 1].0 {
        i += 1;
    }

    let (x0, y0) = keys[i];
    let (x1, y1) = keys[i + 1];
    let h = (x1 - x0).max(1e-6);
    let t = ((u - x0) / h).clamp(0.0, 1.0);

    // Periodic neighbor indices for exact C1 slope continuity across u = 0 == 1.
    let prev_i = if i == 0 { last - 1 } else { i - 1 };
    let next_i = if i + 1 == last { 1 } else { i + 2 };

    let h_prev = if i == 0 {
        1.0 - keys[prev_i].0
    } else {
        x0 - keys[prev_i].0
    }
    .max(1e-6);
    let h_next = if i + 1 == last {
        keys[next_i].0
    } else {
        keys[next_i].0 - x1
    }
    .max(1e-6);

    let d_prev = (y0 - keys[prev_i].1) / h_prev;
    let d_cur = (y1 - y0) / h;
    let d_next = (keys[next_i].1 - y1) / h_next;

    let m0 = pchip_slope(d_prev, d_cur, h_prev, h);
    let m1 = pchip_slope(d_cur, d_next, h, h_next);

    let t2 = t * t;
    let t3 = t2 * t;
    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    let h10 = t3 - 2.0 * t2 + t;
    let h01 = -2.0 * t3 + 3.0 * t2;
    let h11 = t3 - t2;

    h00 * y0 + h10 * h * m0 + h01 * y1 + h11 * h * m1
}

/// Fritsch-Carlson weighted harmonic mean tangent (matches `scipy.interpolate.PchipInterpolator`).
#[inline]
fn pchip_slope(d0: f32, d1: f32, h0: f32, h1: f32) -> f32 {
    if d0 * d1 <= 0.0 {
        0.0
    } else {
        let w1 = 2.0 * h1 + h0;
        let w2 = h1 + 2.0 * h0;
        (w1 + w2) / (w1 / d0 + w2 / d1)
    }
}

// =============================================================================
// Ajian Motion MIT periodic stride keyframe tables (u in [0, 1], angles in deg)
// =============================================================================

/// Walking thigh world pitch (`-` = forward flexion, `+` = backward extension).
const WALK_THIGH_PITCH_DEG: [(f32, f32); 9] = [
    (0.00, -22.0),
    (0.12, -16.0),
    (0.28, -2.0),
    (0.45, 11.5),
    (0.56, 14.0),
    (0.70, -6.0),
    (0.84, -24.5),
    (0.94, -24.0),
    (1.00, -22.0),
];

/// Running thigh world pitch (`-` = forward flexion, `+` = backward extension).
const RUN_THIGH_PITCH_DEG: [(f32, f32); 9] = [
    (0.00, -34.0),
    (0.10, -22.0),
    (0.24, 2.0),
    (0.36, 22.0),
    (0.46, 25.0),
    (0.64, -12.0),
    (0.80, -44.0),
    (0.92, -39.0),
    (1.00, -34.0),
];

/// Walking knee flexion angle (`>= 0`, double-peaked loading + swing clearance).
const WALK_KNEE_FLEX_DEG: [(f32, f32); 9] = [
    (0.00, 6.0),
    (0.13, 14.5),
    (0.34, 4.5),
    (0.50, 18.0),
    (0.62, 46.0),
    (0.73, 58.0),
    (0.86, 32.0),
    (0.95, 9.0),
    (1.00, 6.0),
];

/// Running knee flexion angle (`>= 0`, deeper stance absorption + high swing fold).
const RUN_KNEE_FLEX_DEG: [(f32, f32); 9] = [
    (0.00, 16.0),
    (0.14, 34.0),
    (0.30, 18.0),
    (0.42, 42.0),
    (0.58, 92.0),
    (0.68, 96.0),
    (0.82, 54.0),
    (0.93, 20.0),
    (1.00, 16.0),
];

/// Walking foot world pitch ported directly from `movement/locomotion.py::footart`.
const WALK_FOOT_PITCH_DEG: [(f32, f32); 17] = [
    (0.000, -14.4),
    (0.036, -7.0),
    (0.102, 0.0),
    (0.337, 0.0),
    (0.396, 2.0),
    (0.450, 8.82),
    (0.486, 19.47),
    (0.510, 29.63),
    (0.540, 45.0),
    (0.569, 54.0),
    (0.625, 59.0),
    (0.680, 50.0),
    (0.731, 32.0),
    (0.796, 10.0),
    (0.856, -1.3),
    (0.937, -13.0),
    (1.000, -14.4),
];

/// Running foot world pitch ported directly from `movement/locomotion.py::footart`.
const RUN_FOOT_PITCH_DEG: [(f32, f32); 16] = [
    (0.000, -7.6),
    (0.055, -0.5),
    (0.142, 0.0),
    (0.191, 2.7),
    (0.250, 11.0),
    (0.301, 24.0),
    (0.335, 42.0),
    (0.382, 58.0),
    (0.480, 71.0),
    (0.535, 74.0),
    (0.640, 63.0),
    (0.720, 38.0),
    (0.815, 2.0),
    (0.911, -14.0),
    (0.967, -12.0),
    (1.000, -7.6),
];

/// Walking toe dorsiflexion magnitude (`a - ab` from `locomotion.py::footart`, push-off rocker).
const WALK_TOE_BEND_DEG: [(f32, f32); 9] = [
    (0.00, 0.0),
    (0.38, 0.0),
    (0.48, 16.0),
    (0.54, 29.0),
    (0.60, 22.0),
    (0.66, 4.0),
    (0.74, 0.0),
    (0.90, 0.0),
    (1.00, 0.0),
];

/// Running toe dorsiflexion magnitude during push-off.
const RUN_TOE_BEND_DEG: [(f32, f32); 9] = [
    (0.00, 0.0),
    (0.18, 0.0),
    (0.28, 22.0),
    (0.35, 36.0),
    (0.42, 18.0),
    (0.50, 2.0),
    (0.60, 0.0),
    (0.85, 0.0),
    (1.00, 0.0),
];

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors a quaternion across the sagittal plane (`X -> -X`): preserves X/W, negates Y/Z.
    fn mirror_quat_x(q: Quat) -> Quat {
        Quat::from_xyzw(q.x, -q.y, -q.z, q.w)
    }

    /// Numerically well-conditioned geodesic angle between two unit quaternions (handles
    /// double-cover `q == -q` and avoids `acos(1 - eps)` f32 cancellation).
    fn quat_angle_diff(a: Quat, b: Quat) -> f32 {
        let d = (a - b).length().min((a + b).length());
        2.0 * (0.5 * d).min(1.0).asin()
    }

    #[test]
    fn zero_speed_and_zero_turn_produces_exact_rest_pose() {
        let params = GaitParams::default();
        for phase in [0.0, 0.7, PI, 4.5, TAU - 0.01] {
            let pose = evaluate_gait(&params, phase, 0.0, 0.0);
            assert_eq!(pose.root_pos, Pose::default().root_pos);
            for j in JointId::ALL {
                assert_eq!(pose.rot(j), Quat::IDENTITY);
            }
        }
    }

    #[test]
    fn gait_is_strictly_periodic_and_continuous_across_wrap() {
        let params = GaitParams::default();
        for speed in [1.2_f32, 2.4, 3.5] {
            let p0 = evaluate_gait(&params, 0.0, speed, 0.0);
            let p_tau = evaluate_gait(&params, TAU, speed, 0.0);
            let p_near = evaluate_gait(&params, TAU - 1e-4, speed, 0.0);
            assert!(
                (p0.root_pos - p_tau.root_pos).length() < 1e-5,
                "root_pos periodicity failed at speed {}",
                speed
            );
            assert!(
                (p0.root_pos - p_near.root_pos).length() < 1e-3,
                "root_pos seam continuity failed at speed {}",
                speed
            );
            for j in JointId::ALL {
                let err_exact = quat_angle_diff(p0.rot(j), p_tau.rot(j));
                assert!(
                    err_exact < 1e-5,
                    "joint {:?} periodicity failed at speed {} (err={})",
                    j,
                    speed,
                    err_exact
                );
                let err_near = quat_angle_diff(p0.rot(j), p_near.rot(j));
                assert!(
                    err_near < 1e-2,
                    "joint {:?} seam continuity failed at speed {} (err={})",
                    j,
                    speed,
                    err_near
                );
            }

            // Dense step continuity check across entire 2*PI cycle (including seam).
            let steps = 128;
            let mut prev = evaluate_gait(&params, 0.0, speed, 0.0);
            for k in 1..=steps {
                let phi = TAU * (k as f32) / (steps as f32);
                let cur = evaluate_gait(&params, phi, speed, 0.0);
                assert!(cur.root_pos.is_finite());
                assert!(
                    (cur.root_pos - prev.root_pos).length() < 0.015,
                    "root jump at speed {}, step {}",
                    speed,
                    k
                );
                for j in JointId::ALL {
                    let ang = quat_angle_diff(cur.rot(j), prev.rot(j));
                    assert!(
                        ang.is_finite() && ang < 0.25,
                        "joint {:?} jump ({} rad) at speed {}, step {}",
                        j,
                        ang,
                        speed,
                        k
                    );
                }
                prev = cur;
            }
        }
    }

    #[test]
    fn gait_has_exact_half_cycle_bilateral_symmetry() {
        let params = GaitParams::default();
        let limb_pairs = [
            (JointId::LeftShoulder, JointId::RightShoulder),
            (JointId::LeftUpperArm, JointId::RightUpperArm),
            (JointId::LeftLowerArm, JointId::RightLowerArm),
            (JointId::LeftHand, JointId::RightHand),
            (JointId::LeftUpperLeg, JointId::RightUpperLeg),
            (JointId::LeftLowerLeg, JointId::RightLowerLeg),
            (JointId::LeftFoot, JointId::RightFoot),
            (JointId::LeftToe, JointId::RightToe),
        ];
        let midline = [
            JointId::Hips,
            JointId::Spine,
            JointId::Chest,
            JointId::UpperChest,
            JointId::Neck,
            JointId::Head,
        ];

        for speed in [1.25_f32, 3.2] {
            for &phi in &[0.0_f32, 0.45, 1.3, 2.2] {
                let a = evaluate_gait(&params, phi, speed, 0.0);
                let b = evaluate_gait(&params, phi + PI, speed, 0.0);

                // Root: lateral sway negates, vertical bounce and forward surge match.
                assert!((a.root_pos.x + b.root_pos.x).abs() < 1e-5);
                assert!((a.root_pos.y - b.root_pos.y).abs() < 1e-5);
                assert!((a.root_pos.z - b.root_pos.z).abs() < 1e-5);

                // Midline joints mirror across X.
                for j in midline {
                    let expected = mirror_quat_x(a.rot(j));
                    let err = quat_angle_diff(b.rot(j), expected);
                    assert!(
                        err < 1e-4,
                        "midline symmetry failed for {:?} at speed {}, phi {} (err={})",
                        j,
                        speed,
                        phi,
                        err
                    );
                }

                // Left/right limbs swap and mirror across X.
                for (l, r) in limb_pairs {
                    let expected_r = mirror_quat_x(a.rot(l));
                    let expected_l = mirror_quat_x(a.rot(r));
                    let err_r = quat_angle_diff(b.rot(r), expected_r);
                    let err_l = quat_angle_diff(b.rot(l), expected_l);
                    assert!(
                        err_r < 1e-4,
                        "limb symmetry failed {:?}->{:?} at speed {} (err={})",
                        l,
                        r,
                        speed,
                        err_r
                    );
                    assert!(
                        err_l < 1e-4,
                        "limb symmetry failed {:?}->{:?} at speed {} (err={})",
                        r,
                        l,
                        speed,
                        err_l
                    );
                }
            }
        }
    }

    #[test]
    fn walk_stop_follow_through_pitches_forward_then_critically_damps_to_zero() {
        let params = GaitParams::default();
        let mut state = GaitState::default();
        let dt = 1.0 / 60.0;

        // Walk steadily for 1.5 s so startup transient settles completely.
        for _ in 0..90 {
            let _ = state.step(&params, dt, 1.4, 0.0);
        }
        assert!(
            state.settle_pitch_rad.abs() < 1e-3,
            "steady walk should have settled pitch, got {}",
            state.settle_pitch_rad
        );

        // Abrupt stop: command speed = 0.0.
        let mut peak_pitch = 0.0_f32;
        let mut min_pitch_after_stop = 0.0_f32;
        for _ in 0..120 {
            let _ = state.step(&params, dt, 0.0, 0.0);
            peak_pitch = peak_pitch.max(state.settle_pitch_rad);
            min_pitch_after_stop = min_pitch_after_stop.min(state.settle_pitch_rad);
        }

        // Must exhibit visible forward follow-through (> 0.015 rad) with zero negative overshoot.
        assert!(
            peak_pitch > 0.015,
            "expected forward walk-stop follow-through, peak was {}",
            peak_pitch
        );
        assert!(
            min_pitch_after_stop >= -1e-5,
            "critically damped settle should not overshoot negative, min was {}",
            min_pitch_after_stop
        );

        // After 2.0 s at rest, follow-through must decay to zero.
        assert!(
            state.is_settled(1e-4),
            "expected settled state after 2s, got pitch={}, vel={}",
            state.settle_pitch_rad,
            state.settle_pitch_vel
        );

        let final_pose = state.step(&params, dt, 0.0, 0.0);
        assert!((final_pose.root_pos - Pose::default().root_pos).length() < 1e-4);
        for j in JointId::ALL {
            assert!(final_pose.rot(j).angle_between(Quat::IDENTITY) < 1e-4);
        }
    }

    #[test]
    fn non_finite_inputs_produce_finite_pose() {
        let params = GaitParams::default();
        let pose = evaluate_gait(&params, f32::NAN, f32::INFINITY, f32::NEG_INFINITY);
        assert!(pose.root_pos.is_finite());
        for j in JointId::ALL {
            assert!(pose.rot(j).is_finite());
        }
    }
}
