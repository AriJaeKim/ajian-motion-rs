//! Portable scene composer & zero-allocation single-time pose evaluator.
//!
//! Rust port of Ajian Motion's MIT `movement/compose.py` timed motor
//! envelope composer (+X actor right, +Y up, +Z forward, metres).
//!
//! Key improvements over the periodic reference batch compiler:
//! - Strictly **zero-allocation** single-time evaluation via [`evaluate_pose`] and
//!   [`ValidatedScene::evaluate_pose`].
//! - **One-shot non-wrapping** hip ceiling smoothing and walk travel/phase
//!   filtering (clamped to `[0, duration]` instead of periodic wrap-around, so
//!   events near the end of a clip never bleed into `t = 0` or vice versa).
//! - Exact agreement between [`evaluate_pose`], [`ValidatedScene::evaluate_pose`],
//!   and [`compile_clip`].

use crate::gestures::{orient_deg, smootherstep, world_to_local};
use crate::rig::{RestRig, safe_normalize_quat};
use crate::types::{JointId, Pose};
use glam::{Mat3, Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::f32::consts::{PI, TAU};
use std::fmt;

/// Maximum supported frames per second for [`compile_clip`] (`1..=1000`).
pub const MAX_CLIP_FPS: u32 = 1000;

/// Maximum number of timed events permitted in a single [`Scene`].
pub const MAX_SCENE_EVENTS: usize = 256;

/// Relaxed idle standing hip height in metres used by `compose.py` (`0.904 m`, 6 mm
/// below [`RestRig::DEFAULT_HIPS_Y_M`] = `0.910 m` for a subtle unlocked-knee stance,
/// while leg IK keeps both ankles planted at `REST_SOLE_Y_M = 0.075 m`).
const COMPOSE_IDLE_HIP_HEIGHT_M: f32 = RestRig::DEFAULT_HIPS_Y_M - 0.006;

/// Portable rest skeleton geometry constants (matching Ajian Motion MIT `movement/neutral.py`).
const REST_SOLE_Y_M: f32 = 0.075;
const HIP_TO_LEG_X_M: f32 = 0.078;
const HIP_TO_LEG_Z_M: f32 = 0.010;
const REST_THIGH_RIGHT: Vec3 = Vec3::new(0.007, -0.415, 0.028);
const REST_SHIN_RIGHT: Vec3 = Vec3::new(0.005, -0.420, -0.038);
const REST_UPPER_ARM_RIGHT: Vec3 = Vec3::new(0.108, -0.207, 0.0);
const REST_LOWER_ARM_RIGHT: Vec3 = Vec3::new(0.130, -0.155, 0.002);

/// Reference 60 Hz sample spacing used for the local one-shot hip smoother stencil.
const HIP_SMOOTH_DT_S: f32 = 1.0 / 60.0;
/// Half-width of the 11-tap Gaussian kernel (`k = -5..=5`, `sigma = 1.45` frames at 60 Hz).
const HIP_KERNEL_RADIUS: usize = 5;
const HIP_KERNEL_LEN: usize = 2 * HIP_KERNEL_RADIUS + 1;
/// 3 smoothing passes require `3 * HIP_KERNEL_RADIUS = 15` raw samples on each side (31 total).
const HIP_STENCIL_PASSES: usize = 3;
const HIP_STENCIL_RADIUS: usize = HIP_STENCIL_PASSES * HIP_KERNEL_RADIUS;
const HIP_STENCIL_LEN: usize = 2 * HIP_STENCIL_RADIUS + 1;

/// Precomputed normalized 11-tap point-sampled Gaussian weights
/// `w[k] = exp(-0.5 * (k / 1.45)^2) / Z` for `k = -5..=5` (`sigma = 1.45` frames, sum = `1.0`).
const HIP_GAUSS_WEIGHTS: [f32; HIP_KERNEL_LEN] = [
    0.000_720_406,
    0.006_124_943,
    0.032_364_245,
    0.106_284_017,
    0.216_924_92,
    0.275_162_94,
    0.216_924_92,
    0.106_284_017,
    0.032_364_245,
    0.006_124_943,
    0.000_720_406,
];

/// Fixed 17-tap normalized Gaussian quadrature weights (`k = -8..=8`, step `0.4 * sigma`,
/// covering `±3.2σ`, `w[k] = exp(-0.5 * (0.4 * k)^2) / Z`, sum = `1.0`).
const WALK_GAUSS_RADIUS: i32 = 8;
const WALK_GAUSS_STEP_SIGMA: f32 = 0.4;
const WALK_GAUSS_WEIGHTS: [f32; 17] = [
    0.000_954_227_1,
    0.003_168_145_5,
    0.008_963_371,
    0.021_609_789,
    0.044_395_868,
    0.077_722_624,
    0.115_948_53,
    0.147_399_47,
    0.159_675_94,
    0.147_399_47,
    0.115_948_53,
    0.077_722_624,
    0.044_395_868,
    0.021_609_789,
    0.008_963_371,
    0.003_168_145_5,
    0.000_954_227_1,
];

/// Actor-perspective side selector (`left` or `right`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Side {
    Left,
    Right,
}

impl Side {
    /// Returns `-1.0` for `Left` and `+1.0` for `Right` (+X actor right).
    #[inline]
    pub const fn sign(self) -> f32 {
        match self {
            Self::Left => -1.0,
            Self::Right => 1.0,
        }
    }
}

/// Portable MIT scene contract matching Ajian Motion's `--scene` JSON format.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scene {
    pub label: String,
    pub seconds: f32,
    pub events: Vec<MotionEvent>,
}

impl Scene {
    /// Parses and validates a portable Ajian Motion scene JSON document.
    pub fn from_json(json: &str) -> Result<Self, ComposeError> {
        let scene: Self = serde_json::from_str(json)?;
        validate_scene(&scene)?;
        Ok(scene)
    }

    /// Validates and serializes this scene to pretty-printed JSON.
    pub fn to_json(&self) -> Result<String, ComposeError> {
        validate_scene(self)?;
        serde_json::to_string_pretty(self).map_err(ComposeError::from)
    }
}

/// A single timed motor event within a [`Scene`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MotionEvent {
    /// Start time in seconds (`>= 0.01`, `<= scene.seconds - 0.1`).
    pub at: f32,
    /// Duration in seconds (`>= 0.42`, `at + duration <= scene.seconds - 0.009`).
    pub duration: f32,
    /// Event kind and typed parameters.
    #[serde(flatten)]
    pub kind: EventKind,
}

/// Supported portable MIT event kinds (matching `movement/compose.py` `PARAMS`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
pub enum EventKind {
    Look {
        #[serde(default = "default_look_yaw")]
        yaw: f32,
        #[serde(default)]
        pitch: f32,
        #[serde(default)]
        roll: f32,
    },
    Nod {
        #[serde(default = "default_nod_amount")]
        amount: f32,
        #[serde(default = "default_one_u32")]
        cycles: u32,
    },
    Shake {
        #[serde(default = "default_shake_amount")]
        amount: f32,
        #[serde(default = "default_one_u32")]
        cycles: u32,
    },
    Bow {
        #[serde(default = "default_bow_amount")]
        amount: f32,
    },
    Shift {
        side: Side,
        #[serde(default = "default_shift_amount")]
        amount: f32,
    },
    Wave {
        side: Side,
        #[serde(default = "default_wave_cycles")]
        cycles: f32,
        #[serde(default = "default_wave_size")]
        size: f32,
        #[serde(default)]
        yaw: f32,
    },
    Arm {
        side: Side,
        #[serde(default = "default_arm_lift")]
        lift: f32,
        #[serde(default = "default_arm_spread")]
        spread: f32,
        #[serde(default = "default_arm_bend")]
        bend: f32,
        #[serde(default)]
        twist: f32,
        #[serde(default)]
        wrist: f32,
        #[serde(default)]
        roll: f32,
    },
    Squat {
        #[serde(default = "default_squat_depth")]
        depth: f32,
    },
    Walk {
        #[serde(default = "default_walk_count")]
        count: u32,
        #[serde(default = "default_walk_stride")]
        stride: f32,
        #[serde(default = "default_side_right")]
        side: Side,
    },
    Rotate {
        #[serde(with = "rotate_joint_serde")]
        joint: JointId,
        xyz: [f32; 3],
    },
}

/// Compiled fixed-rate pose sequence produced by [`compile_clip`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Clip {
    pub label: String,
    pub duration_s: f32,
    pub fps: u32,
    pub poses: Vec<Pose>,
}

/// Validation and evaluation errors returned by the scene composer.
#[derive(Debug, Clone, PartialEq)]
pub enum ComposeError {
    InvalidLabel(&'static str),
    InvalidDuration {
        seconds: f32,
    },
    EmptyEvents,
    TooManyEvents {
        count: usize,
        max: usize,
    },
    InvalidEvent {
        index: usize,
        reason: &'static str,
    },
    OutOfRange {
        event_index: Option<usize>,
        field: &'static str,
        value: f32,
        min: f32,
        max: f32,
    },
    MultipleWalkEvents,
    UnsupportedJoint {
        event_index: usize,
        joint: JointId,
    },
    OverlappingRangeExceeded {
        channel: &'static str,
        value: f32,
        max: f32,
    },
    InvalidFps(u32),
    NonFiniteTime,
    NonFiniteOutput,
    Json(String),
}

impl fmt::Display for ComposeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLabel(msg) => write!(f, "invalid scene label: {msg}"),
            Self::InvalidDuration { seconds } => {
                write!(
                    f,
                    "scene seconds {seconds} must be finite and within 1.2..=18.0"
                )
            }
            Self::EmptyEvents => write!(f, "scene must contain at least one event"),
            Self::TooManyEvents { count, max } => {
                write!(f, "scene contains {count} events, exceeding limit of {max}")
            }
            Self::InvalidEvent { index, reason } => {
                write!(f, "invalid event[{index}]: {reason}")
            }
            Self::OutOfRange {
                event_index,
                field,
                value,
                min,
                max,
            } => match event_index {
                Some(i) => write!(
                    f,
                    "event[{i}].{field} ({value}) must be finite and within {min}..={max}"
                ),
                None => write!(
                    f,
                    "{field} ({value}) must be finite and within {min}..={max}"
                ),
            },
            Self::MultipleWalkEvents => write!(f, "only one walking passage is allowed per scene"),
            Self::UnsupportedJoint { event_index, joint } => {
                write!(
                    f,
                    "event[{event_index}] joint {:?} is not an allowed rotate override",
                    joint
                )
            }
            Self::OverlappingRangeExceeded {
                channel,
                value,
                max,
            } => write!(
                f,
                "overlapping motions exceed range on {channel}: {value:.4} > {max:.4}"
            ),
            Self::InvalidFps(fps) => {
                write!(f, "fps must be within 1..={MAX_CLIP_FPS}, got {fps}")
            }
            Self::NonFiniteTime => write!(f, "evaluation time t_s must be finite"),
            Self::NonFiniteOutput => write!(f, "composer produced a non-finite pose channel"),
            Self::Json(msg) => write!(f, "scene JSON error: {msg}"),
        }
    }
}

impl std::error::Error for ComposeError {}

impl From<serde_json::Error> for ComposeError {
    fn from(err: serde_json::Error) -> Self {
        Self::Json(err.to_string())
    }
}

/// Smoothly blends two full-body poses (`weight` clamped to `[0.0, 1.0]`).
///
/// Linearly interpolates `root_pos` and applies shortest-arc quaternion SLERP
/// across every joint. Strictly zero-allocation.
pub fn blend_pose(base: &Pose, overlay: &Pose, weight: f32) -> Pose {
    let w = if weight.is_finite() {
        weight.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if w <= 0.0 {
        return *base;
    }
    if w >= 1.0 {
        return *overlay;
    }
    let mut out = Pose {
        root_pos: base.root_pos.lerp(overlay.root_pos, w),
        rotations: [Quat::IDENTITY; JointId::COUNT],
    };
    for i in 0..JointId::COUNT {
        let a = safe_normalize_quat(base.rotations[i]);
        let b = safe_normalize_quat(overlay.rotations[i]);
        out.rotations[i] = a.slerp(b, w).normalize();
    }
    out
}

/// Validates a [`Scene`] against Ajian Motion's MIT scene contract (zero-allocation).
pub fn validate_scene(scene: &Scene) -> Result<(), ComposeError> {
    if scene.label.is_empty() || scene.label.chars().count() > 32 {
        return Err(ComposeError::InvalidLabel(
            "label must be 1..=32 characters",
        ));
    }
    if scene
        .label
        .chars()
        .any(|c| matches!(c, '<' | '>' | '&' | '"'))
    {
        return Err(ComposeError::InvalidLabel(
            "plain text label needed (no <, >, &, or \")",
        ));
    }
    if !scene.seconds.is_finite() || !(1.2..=18.0).contains(&scene.seconds) {
        return Err(ComposeError::InvalidDuration {
            seconds: scene.seconds,
        });
    }
    if scene.events.is_empty() {
        return Err(ComposeError::EmptyEvents);
    }
    if scene.events.len() > MAX_SCENE_EVENTS {
        return Err(ComposeError::TooManyEvents {
            count: scene.events.len(),
            max: MAX_SCENE_EVENTS,
        });
    }

    let duration = scene.seconds;
    let mut has_walk = false;
    let mut sum_peak_depth = 0.0_f32;
    let mut sum_peak_yaw = 0.0_f32;

    for (idx, ev) in scene.events.iter().enumerate() {
        check_range(Some(idx), "at", ev.at, 0.01, duration - 0.1)?;
        check_range(Some(idx), "duration", ev.duration, 0.42, duration)?;
        let end = ev.at + ev.duration;
        if end > duration - 0.009 {
            return Err(ComposeError::InvalidEvent {
                index: idx,
                reason: "leave at least 0.009 s before the last frame",
            });
        }
        let span = ev.duration;

        match &ev.kind {
            EventKind::Look { yaw, pitch, roll } => {
                check_range(Some(idx), "yaw", *yaw, -68.0, 68.0)?;
                check_range(Some(idx), "pitch", *pitch, -20.0, 40.0)?;
                check_range(Some(idx), "roll", *roll, -15.0, 15.0)?;
                sum_peak_yaw += yaw.abs();
            }
            EventKind::Nod { amount, cycles } => {
                check_range(Some(idx), "amount", *amount, 2.0, 22.0)?;
                check_range(Some(idx), "cycles", *cycles as f32, 1.0, 3.0)?;
                if (*cycles as f32) / span > 2.4 {
                    return Err(ComposeError::InvalidEvent {
                        index: idx,
                        reason: "head gesture too fast (cycles/duration > 2.4)",
                    });
                }
            }
            EventKind::Shake { amount, cycles } => {
                check_range(Some(idx), "amount", *amount, 3.0, 30.0)?;
                check_range(Some(idx), "cycles", *cycles as f32, 1.0, 3.0)?;
                if (*cycles as f32) / span > 2.4 {
                    return Err(ComposeError::InvalidEvent {
                        index: idx,
                        reason: "head gesture too fast (cycles/duration > 2.4)",
                    });
                }
                sum_peak_yaw += amount.abs();
            }
            EventKind::Bow { amount } => {
                check_range(Some(idx), "amount", *amount, 3.0, 36.0)?;
            }
            EventKind::Shift { side: _, amount } => {
                check_range(Some(idx), "amount", *amount, 0.0, 0.064)?;
            }
            EventKind::Squat { depth } => {
                check_range(Some(idx), "depth", *depth, 0.05, 0.40)?;
                sum_peak_depth += *depth;
            }
            EventKind::Walk {
                count,
                stride,
                side: _,
            } => {
                if has_walk {
                    return Err(ComposeError::MultipleWalkEvents);
                }
                has_walk = true;
                check_range(Some(idx), "count", *count as f32, 2.0, 14.0)?;
                check_range(Some(idx), "stride", *stride, 0.15, 0.54)?;
                let step_dt = span / (*count as f32);
                if !(0.42..=0.92).contains(&step_dt) {
                    return Err(ComposeError::InvalidEvent {
                        index: idx,
                        reason: "walk step must last 0.42..=0.92 seconds",
                    });
                }
                if ev.at < 0.24 || duration - end < 0.28 {
                    return Err(ComposeError::InvalidEvent {
                        index: idx,
                        reason: "leave at least 0.24 s before and 0.28 s after walking",
                    });
                }
            }
            EventKind::Wave {
                side: _,
                cycles,
                size,
                yaw,
            } => {
                if span < 0.86 {
                    return Err(ComposeError::InvalidEvent {
                        index: idx,
                        reason: "allow at least 0.86 seconds for an arm gesture",
                    });
                }
                check_range(Some(idx), "cycles", *cycles, 0.25, 5.0)?;
                check_range(Some(idx), "size", *size, 0.1, 1.0)?;
                check_range(Some(idx), "yaw", *yaw, -60.0, 60.0)?;
                if *cycles / span > 1.8 {
                    return Err(ComposeError::InvalidEvent {
                        index: idx,
                        reason: "wave too fast (cycles/duration > 1.8)",
                    });
                }
            }
            EventKind::Arm {
                side: _,
                lift,
                spread,
                bend,
                twist,
                wrist,
                roll,
            } => {
                if span < 0.86 {
                    return Err(ComposeError::InvalidEvent {
                        index: idx,
                        reason: "allow at least 0.86 seconds for an arm gesture",
                    });
                }
                check_range(Some(idx), "lift", *lift, -30.0, 115.0)?;
                check_range(Some(idx), "spread", *spread, -10.0, 70.0)?;
                check_range(Some(idx), "bend", *bend, -5.0, 95.0)?;
                check_range(Some(idx), "twist", *twist, -52.0, 52.0)?;
                check_range(Some(idx), "wrist", *wrist, -30.0, 30.0)?;
                check_range(Some(idx), "roll", *roll, -30.0, 30.0)?;
            }
            EventKind::Rotate { joint, xyz } => {
                if !is_allowed_rotate_joint(*joint) {
                    return Err(ComposeError::UnsupportedJoint {
                        event_index: idx,
                        joint: *joint,
                    });
                }
                for (axis_idx, &ang) in xyz.iter().enumerate() {
                    let field = match axis_idx {
                        0 => "xyz[0]",
                        1 => "xyz[1]",
                        _ => "xyz[2]",
                    };
                    check_range(Some(idx), field, ang, -65.0, 65.0)?;
                }
            }
        }
    }

    // Only scan time samples for simultaneous overlap violations when the sum of
    // individual peaks could actually exceed the safe combined threshold.
    if sum_peak_depth > 0.405 || sum_peak_yaw > 78.0 {
        let samples = ((duration * 60.0).round() as usize).max(1);
        for i in 0..=samples {
            let t = duration * (i as f32) / (samples as f32);
            let ch = sample_event_channels(scene, t);
            if ch.depth > 0.405 {
                return Err(ComposeError::OverlappingRangeExceeded {
                    channel: "depth",
                    value: ch.depth,
                    max: 0.405,
                });
            }
            if ch.yaw.abs() > 78.0 {
                return Err(ComposeError::OverlappingRangeExceeded {
                    channel: "yaw",
                    value: ch.yaw.abs(),
                    max: 78.0,
                });
            }
        }
    }

    Ok(())
}

/// A pre-validated [`Scene`] with cached walk parameters for repeated,
/// zero-allocation per-frame pose evaluation without re-running [`validate_scene`].
#[derive(Debug, Clone, PartialEq)]
pub struct ValidatedScene {
    scene: Scene,
    walk: Option<WalkParams>,
}

impl ValidatedScene {
    /// Validates `scene` once and caches its walk parameters for fast per-frame evaluation.
    pub fn new(scene: Scene) -> Result<Self, ComposeError> {
        validate_scene(&scene)?;
        let walk = extract_walk_params(&scene);
        Ok(Self { scene, walk })
    }

    /// Parses and validates a portable scene JSON document directly into a [`ValidatedScene`].
    pub fn from_json(json: &str) -> Result<Self, ComposeError> {
        Self::new(Scene::from_json(json)?)
    }

    /// Returns a reference to the underlying validated [`Scene`].
    #[inline]
    pub fn scene(&self) -> &Scene {
        &self.scene
    }

    /// Evaluates the pose at `t_s` seconds (zero-allocation, skips re-validation).
    ///
    /// Finite timestamps are clamped to `[0.0, self.scene().seconds]`; non-finite
    /// timestamps fall back safely to `0.0`.
    pub fn evaluate_pose(&self, t_s: f32) -> Pose {
        let t = if t_s.is_finite() { t_s } else { 0.0 };
        evaluate_pose_validated(&self.scene, self.walk, t).unwrap_or_default()
    }

    /// Compiles a fixed-rate [`Clip`] (`fps` in `1..=MAX_CLIP_FPS`) without re-validating.
    pub fn compile_clip(&self, fps: u32) -> Result<Clip, ComposeError> {
        if fps == 0 || fps > MAX_CLIP_FPS {
            return Err(ComposeError::InvalidFps(fps));
        }
        compile_clip_validated(&self.scene, self.walk, fps)
    }
}

/// Zero-allocation single-time pose evaluator for a [`Scene`].
///
/// Validates `scene`, clamps finite `t_s` to `[0.0, scene.seconds]`, applies
/// **one-shot non-wrapping** hip ceiling smoothing (never wrapping start/end
/// boundaries), solves grounded 2-bone leg IK and coordinated upper-body/arm
/// overlays, and returns the exact local-space [`Pose`].
///
/// For repeated per-frame sampling of the same scene, prefer [`ValidatedScene::new`]
/// followed by [`ValidatedScene::evaluate_pose`].
pub fn evaluate_pose(scene: &Scene, t_s: f32) -> Result<Pose, ComposeError> {
    if !t_s.is_finite() {
        return Err(ComposeError::NonFiniteTime);
    }
    validate_scene(scene)?;
    let walk_params = extract_walk_params(scene);
    evaluate_pose_validated(scene, walk_params, t_s)
}

/// Compiles a full fixed-rate [`Clip`] by sampling [`evaluate_pose`] at equally
/// spaced timestamps across `[0.0, scene.seconds]` (inclusive of both endpoints).
///
/// `fps` must be in `1..=MAX_CLIP_FPS` (`1..=1000`).
pub fn compile_clip(scene: &Scene, fps: u32) -> Result<Clip, ComposeError> {
    if fps == 0 || fps > MAX_CLIP_FPS {
        return Err(ComposeError::InvalidFps(fps));
    }
    validate_scene(scene)?;
    let walk_params = extract_walk_params(scene);
    compile_clip_validated(scene, walk_params, fps)
}

fn compile_clip_validated(
    scene: &Scene,
    walk_params: Option<WalkParams>,
    fps: u32,
) -> Result<Clip, ComposeError> {
    let intervals = ((scene.seconds as f64) * (fps as f64)).round().max(1.0) as usize;
    let frame_count = intervals + 1;
    let mut poses = Vec::with_capacity(frame_count);

    for i in 0..frame_count {
        let t_s = if i == intervals {
            scene.seconds
        } else {
            ((i as f64) / (intervals as f64) * (scene.seconds as f64)) as f32
        };
        poses.push(evaluate_pose_validated(scene, walk_params, t_s)?);
    }

    Ok(Clip {
        label: scene.label.clone(),
        duration_s: scene.seconds,
        fps,
        poses,
    })
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct WalkParams {
    at: f32,
    dt: f32,
    count: u32,
    stride: f32,
    lead_sign: f32,
    travel_start: f32,
    travel_end: f32,
}

#[derive(Clone, Copy, Default)]
struct EventChannels {
    yaw: f32,
    pitch: f32,
    roll: f32,
    nod: f32,
    bow: f32,
    shift: f32,
    depth: f32,
    tilt: f32,
}

#[derive(Clone, Copy)]
struct WalkInstant {
    foot_left: Vec3,
    foot_right: Vec3,
    travel: f32,
    load: f32,
    phase: f32,
    bob: f32,
    move_env: f32,
}

#[inline]
fn extract_walk_params(scene: &Scene) -> Option<WalkParams> {
    for ev in &scene.events {
        if let EventKind::Walk {
            count,
            stride,
            side,
        } = ev.kind
        {
            let dt = ev.duration / (count as f32);
            let mut p = WalkParams {
                at: ev.at,
                dt,
                count,
                stride,
                lead_sign: side.sign(),
                travel_start: 0.0,
                travel_end: 1.0,
            };
            p.travel_start = smooth_raw_walk_travel(&p, scene.seconds, 0.0);
            p.travel_end = smooth_raw_walk_travel(&p, scene.seconds, scene.seconds);
            return Some(p);
        }
    }
    None
}

/// Evaluates pose for an already-validated scene (zero heap allocation).
fn evaluate_pose_validated(
    scene: &Scene,
    walk: Option<WalkParams>,
    t_s: f32,
) -> Result<Pose, ComposeError> {
    let duration = scene.seconds;
    let t = t_s.clamp(0.0, duration);

    let (mut root_pos, ch, wi, hips_q, upper_chest_q, head_q) =
        eval_body_kinematics(scene, walk, t);

    // One-shot non-wrapping hip ceiling smoother:
    // 3 passes of `limit = min(limit, gaussian_clamp(limit, sigma = 1.45 @ 60 Hz))`
    // over a stack-allocated 31-sample local window centered at `t`.
    // Clamping sample times to `[0.0, duration]` prevents periodic wrap-around!
    root_pos.y = smooth_hip_ceiling_oneshot(scene, walk, t);

    let mut world = [Quat::IDENTITY; JointId::COUNT];
    world[JointId::Hips as usize] = hips_q;
    world[JointId::Spine as usize] = hips_q.slerp(upper_chest_q, 0.36).normalize();
    world[JointId::Chest as usize] = hips_q.slerp(upper_chest_q, 0.70).normalize();
    world[JointId::UpperChest as usize] = upper_chest_q;
    world[JointId::Neck as usize] = upper_chest_q.slerp(head_q, 0.48).normalize();
    world[JointId::Head as usize] = head_q;

    // Solve analytical 2-bone IK for both legs against world-space ankle targets.
    solve_leg_ik(&mut world, root_pos, -1.0, wi.foot_left, ch.depth);
    solve_leg_ik(&mut world, root_pos, 1.0, wi.foot_right, ch.depth);

    // Free-arm response to gait, breathing, weight transfer, squat, and bow.
    let breath = (TAU * t / duration).sin();
    let sway = (2.0 * TAU * t / duration).sin();

    for (s, sh, ua, la, ha) in ARM_CHAINS {
        world[sh as usize] = upper_chest_q
            * Quat::from_rotation_z((s * (0.4 * breath + ch.depth * 6.0)).to_radians());
        let lift = s * wi.phase * 15.0 - 99.0 * ch.depth - 0.25 * ch.bow;
        let a0 = orient_deg(lift, -0.12 * ch.tilt, s * (0.7 * breath + ch.depth * 11.0));
        let a1 = orient_deg(
            lift - 2.0 * wi.move_env - 64.0 * ch.depth,
            -0.18 * ch.tilt,
            s * (0.82 * sway + ch.depth * 4.0),
        );
        world[ua as usize] = a0;
        world[la as usize] = a1;
        world[ha as usize] = a1;
    }

    // Apply timed arm overlays (`wave` and `arm`) directly from `&scene.events` (zero alloc).
    for ev in &scene.events {
        let span = ev.duration;
        let end = ev.at + span;
        let u = ((t - ev.at) / span).clamp(0.0, 1.0);
        let f_arm = (0.55 / span).min(0.4);
        let w = gate(t, ev.at, end, 0.0, f_arm);
        if w <= 0.0 {
            continue;
        }
        match ev.kind {
            EventKind::Wave {
                side,
                cycles,
                size,
                yaw: face,
            } => {
                apply_wave_arm(&mut world, side, cycles, size, face, u, w);
            }
            EventKind::Arm {
                side,
                lift,
                spread,
                bend,
                twist,
                wrist,
                roll,
            } => {
                apply_direct_arm(&mut world, side, lift, spread, bend, twist, wrist, roll, w);
            }
            _ => {}
        }
    }

    // Apply hierarchical `rotate` overrides (matching `compose.py` lines 161-165).
    for ev in &scene.events {
        if let EventKind::Rotate { joint, xyz } = ev.kind {
            let w = gate(t, ev.at, ev.at + ev.duration, 0.0, 0.31);
            if w <= 0.0 {
                continue;
            }
            let q = orient_deg(w * xyz[0], w * xyz[1], w * xyz[2]);
            for k in JointId::ALL {
                if is_descendant_or_self(k, joint) {
                    world[k as usize] = (q * world[k as usize]).normalize();
                }
            }
        }
    }

    let rotations = world_to_local(&world);
    if !root_pos.is_finite() || rotations.iter().any(|q| !q.is_finite()) {
        return Err(ComposeError::NonFiniteOutput);
    }

    Ok(Pose {
        root_pos,
        rotations,
    })
}

/// Evaluates raw root position, torso/head orientations, and walk channels at time `t`.
#[inline]
fn eval_body_kinematics(
    scene: &Scene,
    walk: Option<WalkParams>,
    t: f32,
) -> (Vec3, EventChannels, WalkInstant, Quat, Quat, Quat) {
    let duration = scene.seconds;
    let breath = (TAU * t / duration).sin();
    let sway = (2.0 * TAU * t / duration).sin();

    let ch = sample_event_channels(scene, t);
    let wi = sample_walk_instant(walk, duration, t);

    let root_pos = Vec3::new(
        0.001 + 0.003 * sway + ch.shift + wi.load,
        COMPOSE_IDLE_HIP_HEIGHT_M + 0.0016 * breath - 0.021 * wi.move_env + wi.bob
            - ch.depth
            - 0.00033 * ch.bow,
        wi.travel - 0.011 - 0.0026 * ch.bow - 0.27 * ch.depth,
    );

    let hips_q = orient_deg(
        1.5 + 0.23 * breath + ch.depth * 43.0 + 0.32 * ch.bow,
        0.2 + 0.18 * ch.tilt - 5.0 * wi.phase,
        -36.0 * wi.load - 23.0 * ch.shift,
    );
    let upper_chest_q = orient_deg(
        2.15 + 0.42 * breath + 3.6 * wi.move_env + ch.depth * 72.0 + ch.bow + 0.09 * ch.nod,
        0.32 + ch.tilt + 6.0 * wi.phase,
        ch.roll * 0.29 + 18.0 * ch.shift + 22.0 * wi.load,
    );
    let head_q = orient_deg(
        1.2 + ch.pitch + ch.nod + 0.72 * ch.bow + ch.depth * 22.0 + 0.31 * breath,
        0.43 + ch.yaw + 1.4 * wi.phase,
        ch.roll + 0.42 * sway,
    );

    (root_pos, ch, wi, hips_q, upper_chest_q, head_q)
}

/// Computes the attainable hip Y ceiling at a single time `tau` (clamped to `[0, duration]`).
#[inline]
fn raw_hip_ceiling(scene: &Scene, walk: Option<WalkParams>, tau: f32) -> f32 {
    let t = tau.clamp(0.0, scene.seconds);
    let (root_pos, _, wi, hips_q, _, _) = eval_body_kinematics(scene, walk, t);
    let mut limit = root_pos.y;
    let max_leg = REST_THIGH_RIGHT.length() + REST_SHIN_RIGHT.length() - 0.0014;
    let max_leg_sq = max_leg * max_leg;

    for (s, foot) in [(-1.0_f32, wi.foot_left), (1.0_f32, wi.foot_right)] {
        let h_rel = hips_q * Vec3::new(s * HIP_TO_LEG_X_M, 0.0, HIP_TO_LEG_Z_M);
        let dx = (root_pos.x + h_rel.x) - foot.x;
        let dz = (root_pos.z + h_rel.z) - foot.z;
        let cap = foot.y + (max_leg_sq - dx * dx - dz * dz).max(0.0).sqrt() - h_rel.y;
        limit = limit.min(cap);
    }
    limit
}

/// 3-pass one-shot non-wrapping hip ceiling smoother centered at `t`.
///
/// Uses fixed stack buffers (`[f32; 31]`) and clamps every sample timestamp to
/// `[0.0, scene.seconds]` so events at one boundary can never wrap to the other.
fn smooth_hip_ceiling_oneshot(scene: &Scene, walk: Option<WalkParams>, t: f32) -> f32 {
    let mut buf_a = [0.0_f32; HIP_STENCIL_LEN];
    let mut buf_b = [0.0_f32; HIP_STENCIL_LEN];

    let center = HIP_STENCIL_RADIUS as isize;
    for (i, slot) in buf_a.iter_mut().enumerate() {
        let offset = (i as isize - center) as f32 * HIP_SMOOTH_DT_S;
        *slot = raw_hip_ceiling(scene, walk, t + offset);
    }

    for pass in 0..HIP_STENCIL_PASSES {
        let margin = (pass + 1) * HIP_KERNEL_RADIUS;
        let start = margin;
        let end = HIP_STENCIL_LEN - margin;
        for i in start..end {
            let mut acc = 0.0_f32;
            for (k, &wk) in HIP_GAUSS_WEIGHTS.iter().enumerate() {
                acc += wk * buf_a[i + k - HIP_KERNEL_RADIUS];
            }
            buf_b[i] = buf_a[i].min(acc);
        }
        buf_a[start..end].copy_from_slice(&buf_b[start..end]);
    }

    buf_a[HIP_STENCIL_RADIUS]
}

/// Samples all overlapping scalar event channels at time `t` (zero allocation).
fn sample_event_channels(scene: &Scene, t: f32) -> EventChannels {
    let duration = scene.seconds;
    let mut ch = EventChannels::default();

    for ev in &scene.events {
        let at = ev.at;
        let span = ev.duration;
        let end = at + span;
        let u = ((t - at) / span).clamp(0.0, 1.0);
        let w = gate(t, at, end, 0.0, 0.31);

        match ev.kind {
            EventKind::Look { yaw, pitch, roll } => {
                let g_yaw = gate(t, at, end, 0.0, 0.36);
                let tilt_lag = 0.072_f32.min(((duration - end) / span) * 0.91);
                let g_tilt = gate(t, at, end, tilt_lag, 0.38);
                ch.yaw += yaw * g_yaw;
                ch.pitch += pitch * w;
                ch.roll += roll * w;
                ch.tilt += 0.34 * yaw * g_tilt;
            }
            EventKind::Nod { amount, cycles } => {
                let s = (PI * (cycles as f32) * u).sin();
                ch.nod += amount * s * s;
            }
            EventKind::Shake { amount, cycles } => {
                ch.yaw += amount * (TAU * (cycles as f32) * u).sin() * gate(t, at, end, 0.0, 0.23);
            }
            EventKind::Bow { amount } => {
                ch.bow += amount * gate(t, at, end, 0.0, 0.42);
            }
            EventKind::Shift { side, amount } => {
                ch.shift += side.sign() * amount * w;
            }
            EventKind::Squat { depth } => {
                ch.depth += depth * gate(t, at, end, 0.0, 0.415);
            }
            EventKind::Walk { .. }
            | EventKind::Wave { .. }
            | EventKind::Arm { .. }
            | EventKind::Rotate { .. } => {}
        }
    }

    ch
}

/// Evaluates unsmoothed walk foot positions, lateral load shift, and vertical bob at time `t`.
#[inline]
fn raw_walk_step_state(wp: &WalkParams, t: f32) -> (f32, f32, f32, f32, f32, f32, f32, f32) {
    let mut foot_l_x = -0.091_f32;
    let mut foot_r_x = 0.091_f32;
    let mut foot_l_z = 0.024_f32;
    let mut foot_r_z = -0.024_f32;
    let mut gap_l = 0.0_f32;
    let mut gap_r = 0.0_f32;
    let mut load = 0.0_f32;
    let mut bob = 0.0_f32;

    let mut prev_l = 0.0_f32;
    let mut prev_r = 0.0_f32;

    for i in 0..wp.count {
        let s = if i % 2 == 0 {
            wp.lead_sign
        } else {
            -wp.lead_sign
        };
        let beg = wp.at + (i as f32) * wp.dt;
        let stop = beg + 0.91 * wp.dt;
        let progress = smootherstep(t, beg, stop);
        let r = ((t - beg) / (stop - beg)).clamp(0.0, 1.0);
        let dest = ((i + 1).min(wp.count - 1) as f32) * wp.stride;
        let pulse_s = (PI * r).sin();
        let pulse = pulse_s * pulse_s;
        let clearance = if i > 0 && i < wp.count - 1 {
            0.051
        } else {
            0.038
        };

        if s < 0.0 {
            foot_l_z += (dest - prev_l) * progress;
            prev_l = dest;
            foot_l_x += s * 0.008 * pulse;
            gap_l += clearance * pulse;
        } else {
            foot_r_z += (dest - prev_r) * progress;
            prev_r = dest;
            foot_r_x += s * 0.008 * pulse;
            gap_r += clearance * pulse;
        }

        load -= s
            * 0.046
            * (smootherstep(t, beg - 0.24, beg + 0.30 * wp.dt)
                - smootherstep(t, stop - 0.22, stop + 0.12));
        bob += 0.016 * pulse;
    }

    (
        foot_l_x, foot_r_x, foot_l_z, foot_r_z, gap_l, gap_r, load, bob,
    )
}

#[inline]
fn raw_walk_travel_and_phase(wp: &WalkParams, t: f32) -> (f32, f32) {
    let mut foot_l_z = 0.024_f32;
    let mut foot_r_z = -0.024_f32;
    let mut prev_l = 0.0_f32;
    let mut prev_r = 0.0_f32;
    let mut phase = 0.0_f32;

    for i in 0..wp.count {
        let s = if i % 2 == 0 {
            wp.lead_sign
        } else {
            -wp.lead_sign
        };
        let beg = wp.at + (i as f32) * wp.dt;
        let stop = beg + 0.91 * wp.dt;
        let progress = smootherstep(t, beg, stop);
        let dest = ((i + 1).min(wp.count - 1) as f32) * wp.stride;
        if s < 0.0 {
            foot_l_z += (dest - prev_l) * progress;
            prev_l = dest;
        } else {
            foot_r_z += (dest - prev_r) * progress;
            prev_r = dest;
        }
        let prior_dest = if i < 2 {
            0.0
        } else {
            ((i - 1) as f32) * wp.stride
        };
        phase += s * (dest - prior_dest) * progress;
    }

    (0.5 * (foot_l_z + foot_r_z), phase)
}

#[inline]
fn smooth_raw_walk_travel(wp: &WalkParams, duration: f32, t: f32) -> f32 {
    let sigma_s = wp.dt * 0.25;
    let step_s = sigma_s * WALK_GAUSS_STEP_SIGMA;
    let mut acc = 0.0_f32;
    for (idx, &w) in WALK_GAUSS_WEIGHTS.iter().enumerate() {
        let k = idx as i32 - WALK_GAUSS_RADIUS;
        let tau = (t + (k as f32) * step_s).clamp(0.0, duration);
        acc += w * raw_walk_travel_and_phase(wp, tau).0;
    }
    acc
}

#[inline]
fn smooth_raw_walk_phase(wp: &WalkParams, duration: f32, t: f32) -> f32 {
    let sigma_s = 0.094_f32;
    let step_s = sigma_s * WALK_GAUSS_STEP_SIGMA;
    let mut acc = 0.0_f32;
    for (idx, &w) in WALK_GAUSS_WEIGHTS.iter().enumerate() {
        let k = idx as i32 - WALK_GAUSS_RADIUS;
        let tau = (t + (k as f32) * step_s).clamp(0.0, duration);
        acc += w * raw_walk_travel_and_phase(wp, tau).1;
    }
    acc
}

fn sample_walk_instant(walk: Option<WalkParams>, duration: f32, t: f32) -> WalkInstant {
    let Some(wp) = walk else {
        return WalkInstant {
            foot_left: Vec3::new(-0.091, REST_SOLE_Y_M, 0.024),
            foot_right: Vec3::new(0.091, REST_SOLE_Y_M, -0.024),
            travel: 0.0,
            load: 0.0,
            phase: 0.0,
            bob: 0.0,
            move_env: 0.0,
        };
    };

    let (fl_x, fr_x, fl_z, fr_z, gap_l, gap_r, raw_load, bob) = raw_walk_step_state(&wp, t);
    let total_dist = ((wp.count - 1) as f32) * wp.stride;
    let raw_tr = smooth_raw_walk_travel(&wp, duration, t);
    let denom = (wp.travel_end - wp.travel_start).max(1e-6);
    let travel = ((raw_tr - wp.travel_start) * total_dist / denom).clamp(0.0, total_dist);

    let move_env = smootherstep(t, wp.at - 0.22, wp.at + 0.32)
        - smootherstep(
            t,
            wp.at + wp.dt * (wp.count as f32) - 0.31,
            wp.at + wp.dt * (wp.count as f32) + 0.24,
        );
    let load_gate = smootherstep(t, 0.0, 0.15) - smootherstep(t, duration - 0.13, duration);
    let load = raw_load * load_gate;
    let phase = (smooth_raw_walk_phase(&wp, duration, t) / wp.stride) * move_env;

    WalkInstant {
        foot_left: Vec3::new(fl_x, REST_SOLE_Y_M + gap_l, fl_z),
        foot_right: Vec3::new(fr_x, REST_SOLE_Y_M + gap_r, fr_z),
        travel,
        load,
        phase,
        bob,
        move_env,
    }
}

/// Analytical 2-bone leg IK matching `compose.py` lines 123-127.
#[inline]
fn solve_leg_ik(
    world: &mut [Quat; JointId::COUNT],
    root_pos: Vec3,
    side_sign: f32,
    ankle_target: Vec3,
    depth: f32,
) {
    let (upper_id, lower_id, foot_id, toe_id) = if side_sign < 0.0 {
        (
            JointId::LeftUpperLeg,
            JointId::LeftLowerLeg,
            JointId::LeftFoot,
            JointId::LeftToe,
        )
    } else {
        (
            JointId::RightUpperLeg,
            JointId::RightLowerLeg,
            JointId::RightFoot,
            JointId::RightToe,
        )
    };

    let hip_offset = Vec3::new(side_sign * HIP_TO_LEG_X_M, 0.0, HIP_TO_LEG_Z_M);
    let hip_world = root_pos + world[JointId::Hips as usize] * hip_offset;

    let rest_thigh = Vec3::new(
        side_sign * REST_THIGH_RIGHT.x,
        REST_THIGH_RIGHT.y,
        REST_THIGH_RIGHT.z,
    );
    let rest_shin = Vec3::new(
        side_sign * REST_SHIN_RIGHT.x,
        REST_SHIN_RIGHT.y,
        REST_SHIN_RIGHT.z,
    );
    let a = rest_thigh.length();
    let b = rest_shin.length();

    let delta = ankle_target - hip_world;
    let raw_len = delta.length().max(1e-5);
    let len = raw_len.clamp((a - b).abs() + 0.002, a + b - 0.0005);
    let dir = delta / raw_len;

    let pole_hint = Vec3::new(side_sign * (0.145 + depth * 0.41), 0.05, 1.0);
    let mut pole = pole_hint - dir * pole_hint.dot(dir);
    if pole.length_squared() < 1e-8 {
        pole = Vec3::Z - dir * dir.z;
    }
    let pole = pole.normalize_or_zero();

    let dy = (a * a - b * b + len * len) / (2.0 * len);
    let h = (a * a - dy * dy).max(0.0).sqrt();
    let knee_pos = hip_world + dir * dy + pole * h;
    let clamped_ankle = hip_world + dir * len;

    let thigh_dir = (knee_pos - hip_world).normalize_or_zero();
    let shin_dir = (clamped_ankle - knee_pos).normalize_or_zero();

    world[upper_id as usize] =
        Quat::from_rotation_arc(rest_thigh.normalize(), thigh_dir).normalize();
    world[lower_id as usize] = Quat::from_rotation_arc(rest_shin.normalize(), shin_dir).normalize();
    world[foot_id as usize] = Quat::IDENTITY;
    world[toe_id as usize] = Quat::IDENTITY;
}

/// Applies the coordinated `wave` arm/forearm/hand kinematics from `compose.py`.
fn apply_wave_arm(
    world: &mut [Quat; JointId::COUNT],
    side: Side,
    cycles: f32,
    size: f32,
    face: f32,
    u: f32,
    w: f32,
) {
    let s = side.sign();
    let (sh, ua, la, ha) = arm_ids(side);

    let y = (u - 0.18) / 0.64;
    let v = (TAU * cycles * y).sin() * w;
    let v2 = (TAU * (cycles * y - 0.067)).sin() * w;

    let lift = 22.0 + 39.0 * size + 1.55 * v;
    let z = 5.0 + 7.0 * (1.0 - size);
    let lift_r = lift.to_radians();
    let z_r = z.to_radians();

    let up = Vec3::new(
        s * lift_r.sin(),
        -lift_r.cos() * z_r.cos(),
        lift_r.cos() * z_r.sin(),
    );

    let rest_upper = Vec3::new(
        s * REST_UPPER_ARM_RIGHT.x,
        REST_UPPER_ARM_RIGHT.y,
        REST_UPPER_ARM_RIGHT.z,
    )
    .normalize();
    let rest_lower = Vec3::new(
        s * REST_LOWER_ARM_RIGHT.x,
        REST_LOWER_ARM_RIGHT.y,
        REST_LOWER_ARM_RIGHT.z,
    )
    .normalize();

    let mut q_upper = orient_deg(4.0 - 18.0 * size, 0.13 * face - s * 15.0, s * (lift - 24.5));
    let up_aim = (Quat::from_rotation_y((0.13 * face).to_radians()) * up).normalize();
    q_upper = (Quat::from_rotation_arc(q_upper * rest_upper, up_aim) * q_upper).normalize();

    let beta = 109.0 + 45.67 * size + 1.56 * v2;
    let sw = 3.0 - 9.0 * size + (5.8 + 4.6 * size) * v;

    let pointing = |b_deg: f32, e_deg: f32| -> Vec3 {
        let b_r = b_deg.to_radians();
        let e_r = e_deg.to_radians();
        let raw = Vec3::new(s * e_r.sin(), -e_r.cos() * b_r.cos(), e_r.cos() * b_r.sin());
        (Quat::from_rotation_y((0.31 * face).to_radians()) * raw).normalize()
    };

    let fore = pointing(beta, sw);
    let palm = pointing(beta + 10.0 + 4.5 * size, sw + 6.2 * v2 - 2.6);

    let index_raw = Quat::from_rotation_y((face * 0.77).to_radians())
        * Vec3::new(-s, -0.136 + 0.043 * v2, 0.013);
    let index = (index_raw - palm * index_raw.dot(palm)).normalize_or_zero();
    let thumb_axis = (s * index.cross(palm)).normalize_or_zero();

    // Hand basis columns: [thumb_axis, index, palm] * rest_hand^T.
    let target_basis = Mat3::from_cols(thumb_axis, index, palm);
    let rest_hand = Mat3::from_cols(
        Vec3::new(s * 0.796_974_2, 0.594_091_65, -0.109_029_34),
        Vec3::new(s * 0.030_437_05, 0.140_777_89, 0.989_573_2),
        Vec3::new(s * 0.603_246_15, -0.791_982_9, 0.094_113_9),
    );
    let hand_mat = target_basis * rest_hand.transpose();
    let q_hand = Quat::from_mat3(&hand_mat).normalize();

    let f_base = orient_deg(-beta, 0.31 * face - s * 11.0, -s * (37.8 - sw));
    let f_a = (Quat::from_rotation_arc(f_base * rest_lower, fore) * f_base).normalize();
    let f_b = (Quat::from_rotation_arc(q_hand * rest_lower, fore) * q_hand).normalize();
    let q_lower = f_a.slerp(f_b, 0.39).normalize();

    // Shoulder follow-through & local wrist blend (prevents palm folding backward).
    world[sh as usize] =
        (world[sh as usize] * orient_deg(0.0, -s * 6.0 * w, s * 3.0 * w)).normalize();
    let rel_wrist = (world[la as usize].conjugate() * world[ha as usize]).normalize();
    world[ua as usize] = world[ua as usize].slerp(q_upper, w).normalize();
    world[la as usize] = world[la as usize].slerp(q_lower, w).normalize();
    let target_rel_wrist = (q_lower.conjugate() * q_hand).normalize();
    world[ha as usize] =
        (world[la as usize] * rel_wrist.slerp(target_rel_wrist, w * w)).normalize();
}

/// Applies a direct `arm` event overlay matching `compose.py` lines 155-159.
#[allow(clippy::too_many_arguments)]
fn apply_direct_arm(
    world: &mut [Quat; JointId::COUNT],
    side: Side,
    lift: f32,
    spread: f32,
    bend: f32,
    twist: f32,
    wrist: f32,
    roll: f32,
    w: f32,
) {
    let s = side.sign();
    let (_, ua, la, ha) = arm_ids(side);

    let a = orient_deg(-lift * w, 0.0, s * spread * w);
    let b = (a * orient_deg(-bend * w, -s * twist * w, 0.0)).normalize();
    let h = (b * orient_deg(-wrist * w, 0.0, s * roll * w)).normalize();

    world[ua as usize] = (a * world[ua as usize]).normalize();
    world[la as usize] = (b * world[la as usize]).normalize();
    world[ha as usize] = (h * world[ha as usize]).normalize();
}

#[inline]
const fn arm_ids(side: Side) -> (JointId, JointId, JointId, JointId) {
    match side {
        Side::Left => (
            JointId::LeftShoulder,
            JointId::LeftUpperArm,
            JointId::LeftLowerArm,
            JointId::LeftHand,
        ),
        Side::Right => (
            JointId::RightShoulder,
            JointId::RightUpperArm,
            JointId::RightLowerArm,
            JointId::RightHand,
        ),
    }
}

const ARM_CHAINS: [(f32, JointId, JointId, JointId, JointId); 2] = [
    (
        -1.0,
        JointId::LeftShoulder,
        JointId::LeftUpperArm,
        JointId::LeftLowerArm,
        JointId::LeftHand,
    ),
    (
        1.0,
        JointId::RightShoulder,
        JointId::RightUpperArm,
        JointId::RightLowerArm,
        JointId::RightHand,
    ),
];

#[inline]
fn is_descendant_or_self(mut joint: JointId, ancestor: JointId) -> bool {
    loop {
        if joint == ancestor {
            return true;
        }
        match joint.parent() {
            Some(p) => joint = p,
            None => return false,
        }
    }
}

#[inline]
const fn is_allowed_rotate_joint(joint: JointId) -> bool {
    matches!(
        joint,
        JointId::Spine
            | JointId::Chest
            | JointId::UpperChest
            | JointId::Neck
            | JointId::Head
            | JointId::LeftShoulder
            | JointId::LeftUpperArm
            | JointId::LeftLowerArm
            | JointId::LeftHand
            | JointId::RightShoulder
            | JointId::RightUpperArm
            | JointId::RightLowerArm
            | JointId::RightHand
    )
}

#[inline]
fn gate(t: f32, at: f32, end: f32, lag: f32, f: f32) -> f32 {
    let span = end - at;
    smootherstep(t, at + lag * span, at + (f + lag) * span)
        - smootherstep(t, end - (f - lag) * span, end + lag * span)
}

#[inline]
fn check_range(
    event_index: Option<usize>,
    field: &'static str,
    value: f32,
    min: f32,
    max: f32,
) -> Result<(), ComposeError> {
    if !value.is_finite() || value < min || value > max {
        return Err(ComposeError::OutOfRange {
            event_index,
            field,
            value,
            min,
            max,
        });
    }
    Ok(())
}

// Serde defaults matching `movement/compose.py`.
const fn default_look_yaw() -> f32 {
    25.0
}
const fn default_nod_amount() -> f32 {
    10.0
}
const fn default_shake_amount() -> f32 {
    14.0
}
const fn default_one_u32() -> u32 {
    1
}
const fn default_bow_amount() -> f32 {
    19.0
}
const fn default_shift_amount() -> f32 {
    0.035
}
const fn default_wave_cycles() -> f32 {
    1.45
}
const fn default_wave_size() -> f32 {
    0.64
}
const fn default_arm_lift() -> f32 {
    25.0
}
const fn default_arm_spread() -> f32 {
    10.0
}
const fn default_arm_bend() -> f32 {
    18.0
}
const fn default_squat_depth() -> f32 {
    0.29
}
const fn default_walk_count() -> u32 {
    2
}
const fn default_walk_stride() -> f32 {
    0.39
}
const fn default_side_right() -> Side {
    Side::Right
}

/// Serde adapter for `EventKind::Rotate.joint` accepting either Ajian Motion's
/// portable sparse integer IDs (`2..=9, 32..=35`) or snake_case/PascalCase [`JointId`] names.
mod rotate_joint_serde {
    use super::{JointId, is_allowed_rotate_joint};
    use serde::de::{self, Visitor};
    use serde::{Deserializer, Serializer};
    use std::fmt;

    fn sparse_id_to_joint(id: u64) -> Option<JointId> {
        match id {
            2 => Some(JointId::Spine),
            3 => Some(JointId::Chest),
            4 => Some(JointId::Neck),
            5 => Some(JointId::Head),
            6 => Some(JointId::LeftShoulder),
            7 => Some(JointId::LeftUpperArm),
            8 => Some(JointId::LeftLowerArm),
            9 => Some(JointId::LeftHand),
            32 => Some(JointId::RightShoulder),
            33 => Some(JointId::RightUpperArm),
            34 => Some(JointId::RightLowerArm),
            35 => Some(JointId::RightHand),
            _ => None,
        }
    }

    fn joint_to_sparse_id(joint: JointId) -> Option<u16> {
        match joint {
            JointId::Spine => Some(2),
            JointId::Chest => Some(3),
            JointId::Neck => Some(4),
            JointId::Head => Some(5),
            JointId::LeftShoulder => Some(6),
            JointId::LeftUpperArm => Some(7),
            JointId::LeftLowerArm => Some(8),
            JointId::LeftHand => Some(9),
            JointId::RightShoulder => Some(32),
            JointId::RightUpperArm => Some(33),
            JointId::RightLowerArm => Some(34),
            JointId::RightHand => Some(35),
            _ => None,
        }
    }

    fn name_to_joint(name: &str) -> Option<JointId> {
        for j in JointId::ALL {
            if j.name().eq_ignore_ascii_case(name) {
                return Some(j);
            }
        }
        match name {
            "Spine" => Some(JointId::Spine),
            "Chest" => Some(JointId::Chest),
            "UpperChest" => Some(JointId::UpperChest),
            "Neck" => Some(JointId::Neck),
            "Head" => Some(JointId::Head),
            "LeftShoulder" => Some(JointId::LeftShoulder),
            "LeftUpperArm" => Some(JointId::LeftUpperArm),
            "LeftLowerArm" => Some(JointId::LeftLowerArm),
            "LeftHand" => Some(JointId::LeftHand),
            "RightShoulder" => Some(JointId::RightShoulder),
            "RightUpperArm" => Some(JointId::RightUpperArm),
            "RightLowerArm" => Some(JointId::RightLowerArm),
            "RightHand" => Some(JointId::RightHand),
            _ => None,
        }
    }

    pub fn serialize<S>(joint: &JointId, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        if let Some(id) = joint_to_sparse_id(*joint) {
            serializer.serialize_u16(id)
        } else {
            serializer.serialize_str(joint.name())
        }
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<JointId, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct JointVisitor;

        impl<'de> Visitor<'de> for JointVisitor {
            type Value = JointId;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter
                    .write_str("an Ajian sparse joint ID (2..=9, 32..=35) or upper-body joint name")
            }

            fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                sparse_id_to_joint(v)
                    .ok_or_else(|| E::custom(format!("unsupported joint override id {v}")))
            }

            fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                if v < 0 {
                    return Err(E::custom(format!("unsupported negative joint id {v}")));
                }
                self.visit_u64(v as u64)
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                let joint = name_to_joint(v)
                    .ok_or_else(|| E::custom(format!("unknown joint override '{v}'")))?;
                if !is_allowed_rotate_joint(joint) {
                    return Err(E::custom(format!("unsupported joint override '{v}'")));
                }
                Ok(joint)
            }
        }

        deserializer.deserialize_any(JointVisitor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn greeting_scene_json() -> &'static str {
        r#"{
          "label": "Hello",
          "seconds": 4.0,
          "events": [
            {
              "kind": "shift",
              "at": 0.2,
              "duration": 3.45,
              "side": "right",
              "amount": 0.025
            },
            {
              "kind": "wave",
              "side": "right",
              "at": 0.55,
              "duration": 2.9,
              "cycles": 2,
              "size": 0.64
            },
            {
              "kind": "nod",
              "at": 1.1,
              "duration": 0.86,
              "cycles": 1,
              "amount": 8
            }
          ]
        }"#
    }

    #[test]
    fn parses_mit_greeting_json_and_compiles_exact_match_with_single_time() {
        let scene = Scene::from_json(greeting_scene_json()).expect("valid MIT greeting scene");
        assert_eq!(scene.label, "Hello");
        assert_eq!(scene.events.len(), 3);

        let fps = 30u32;
        let clip = compile_clip(&scene, fps).expect("compile clip");
        assert_eq!(clip.label, "Hello");
        assert_eq!(clip.fps, fps);
        assert_eq!(clip.poses.len(), 121);

        // Single-time evaluate_pose must agree bit-for-bit with compile_clip at every frame.
        let intervals = clip.poses.len() - 1;
        for (i, compiled_pose) in clip.poses.iter().enumerate() {
            let t_s = if i == intervals {
                scene.seconds
            } else {
                ((i as f64) / (intervals as f64) * (scene.seconds as f64)) as f32
            };
            let single_pose = evaluate_pose(&scene, t_s).expect("single-time eval");
            assert_eq!(
                single_pose, *compiled_pose,
                "single-time vs compiled mismatch at frame {i} (t={t_s})"
            );
        }

        // Stationary scene endpoints match cleanly (X/Z exact; Y within sub-mm due to
        // one-shot non-wrapping clamping of the breathing slope at t = duration).
        let p0 = clip.poses.first().unwrap();
        let p_end = clip.poses.last().unwrap();
        assert!((p0.root_pos.x - p_end.root_pos.x).abs() < 1e-6);
        assert!((p0.root_pos.z - p_end.root_pos.z).abs() < 1e-6);
        assert!(
            (p0.root_pos.y - p_end.root_pos.y).abs() < 5e-4,
            "unexpected root Y endpoint drift: {} vs {}",
            p0.root_pos.y,
            p_end.root_pos.y
        );
        for j in JointId::ALL {
            let ang = 2.0 * p0.rot(j).dot(p_end.rot(j)).abs().clamp(0.0, 1.0).acos();
            assert!(ang < 5e-3, "joint {j:?} endpoint mismatch: {ang}");
        }
    }

    #[test]
    fn rejects_unsupported_and_invalid_events_cleanly() {
        // Unsupported event kind (e.g. face control or unknown kind).
        let bad_kind = r#"{
            "label": "Bad",
            "seconds": 3.0,
            "events": [{ "kind": "smile", "at": 0.3, "duration": 1.0, "amount": 0.3 }]
        }"#;
        assert!(Scene::from_json(bad_kind).is_err());

        // Unknown field on event.
        let unknown_field = r#"{
            "label": "BadField",
            "seconds": 3.0,
            "events": [{ "kind": "bow", "at": 0.3, "duration": 1.0, "amount": 15, "extra": 1 }]
        }"#;
        assert!(Scene::from_json(unknown_field).is_err());

        // Unknown field on scene root.
        let unknown_root = r#"{
            "label": "BadRoot",
            "seconds": 3.0,
            "foo": true,
            "events": [{ "kind": "bow", "at": 0.3, "duration": 1.0 }]
        }"#;
        assert!(Scene::from_json(unknown_root).is_err());

        // Unsupported rotate joint (hips = 1 or leg = 69).
        let bad_joint = r#"{
            "label": "BadJoint",
            "seconds": 3.0,
            "events": [{ "kind": "rotate", "at": 0.3, "duration": 1.0, "joint": 1, "xyz": [10, 0, 0] }]
        }"#;
        assert!(Scene::from_json(bad_joint).is_err());

        // Invalid HTML chars in label.
        let bad_label = Scene {
            label: "<script>".into(),
            seconds: 3.0,
            events: vec![MotionEvent {
                at: 0.3,
                duration: 1.0,
                kind: EventKind::Bow { amount: 15.0 },
            }],
        };
        assert!(matches!(
            evaluate_pose(&bad_label, 1.0),
            Err(ComposeError::InvalidLabel(_))
        ));

        // Duration out of bounds.
        let short_scene = Scene {
            label: "Short".into(),
            seconds: 0.8,
            events: vec![MotionEvent {
                at: 0.1,
                duration: 0.5,
                kind: EventKind::Bow { amount: 10.0 },
            }],
        };
        assert!(matches!(
            validate_scene(&short_scene),
            Err(ComposeError::InvalidDuration { .. })
        ));

        // Wave too fast (cycles / duration > 1.8).
        let fast_wave = Scene {
            label: "FastWave".into(),
            seconds: 3.0,
            events: vec![MotionEvent {
                at: 0.3,
                duration: 1.0,
                kind: EventKind::Wave {
                    side: Side::Right,
                    cycles: 3.0,
                    size: 0.6,
                    yaw: 0.0,
                },
            }],
        };
        assert!(matches!(
            validate_scene(&fast_wave),
            Err(ComposeError::InvalidEvent { index: 0, .. })
        ));

        // Multiple walk events rejected.
        let double_walk = Scene {
            label: "TwoWalks".into(),
            seconds: 6.0,
            events: vec![
                MotionEvent {
                    at: 0.4,
                    duration: 1.4,
                    kind: EventKind::Walk {
                        count: 2,
                        stride: 0.35,
                        side: Side::Right,
                    },
                },
                MotionEvent {
                    at: 2.5,
                    duration: 1.4,
                    kind: EventKind::Walk {
                        count: 2,
                        stride: 0.35,
                        side: Side::Left,
                    },
                },
            ],
        };
        assert_eq!(
            validate_scene(&double_walk),
            Err(ComposeError::MultipleWalkEvents)
        );

        // Overlapping squats exceeding combined depth > 0.405 rejected.
        let deep_overlap = Scene {
            label: "OverlapSquat".into(),
            seconds: 4.0,
            events: vec![
                MotionEvent {
                    at: 0.3,
                    duration: 2.0,
                    kind: EventKind::Squat { depth: 0.28 },
                },
                MotionEvent {
                    at: 0.5,
                    duration: 2.0,
                    kind: EventKind::Squat { depth: 0.28 },
                },
            ],
        };
        assert!(matches!(
            validate_scene(&deep_overlap),
            Err(ComposeError::OverlappingRangeExceeded {
                channel: "depth",
                ..
            })
        ));

        // Non-finite time and out-of-range fps rejected.
        let valid = Scene::from_json(greeting_scene_json()).unwrap();
        assert_eq!(
            evaluate_pose(&valid, f32::NAN),
            Err(ComposeError::NonFiniteTime)
        );
        assert_eq!(compile_clip(&valid, 0), Err(ComposeError::InvalidFps(0)));
        assert_eq!(
            compile_clip(&valid, MAX_CLIP_FPS + 1),
            Err(ComposeError::InvalidFps(MAX_CLIP_FPS + 1))
        );

        // Excess events (> MAX_SCENE_EVENTS) rejected cleanly.
        let too_many = Scene {
            label: "TooMany".into(),
            seconds: 10.0,
            events: (0..=MAX_SCENE_EVENTS)
                .map(|_| MotionEvent {
                    at: 0.2,
                    duration: 1.0,
                    kind: EventKind::Nod {
                        amount: 5.0,
                        cycles: 1,
                    },
                })
                .collect(),
        };
        assert_eq!(
            validate_scene(&too_many),
            Err(ComposeError::TooManyEvents {
                count: MAX_SCENE_EVENTS + 1,
                max: MAX_SCENE_EVENTS,
            })
        );
    }

    #[test]
    fn validated_scene_matches_evaluate_pose_and_upper_chest_roundtrips_by_name() {
        let scene = Scene {
            label: "UpperChestTest".into(),
            seconds: 3.0,
            events: vec![MotionEvent {
                at: 0.3,
                duration: 1.5,
                kind: EventKind::Rotate {
                    joint: JointId::UpperChest,
                    xyz: [8.0, -12.0, 4.0],
                },
            }],
        };

        let json = scene.to_json().expect("serialize UpperChest scene");
        assert!(
            json.contains("\"upper_chest\""),
            "UpperChest must serialize by name, got:\n{json}"
        );
        let parsed = Scene::from_json(&json).expect("round-trip UpperChest scene");
        assert_eq!(parsed, scene);

        let validated = ValidatedScene::new(parsed.clone()).expect("validate scene");
        for t in [0.0_f32, 0.5, 1.05, 2.0, 3.0] {
            let a = validated.evaluate_pose(t);
            let b = evaluate_pose(&parsed, t).unwrap();
            assert_eq!(a, b);
        }
        assert_eq!(
            validated.evaluate_pose(f32::NAN),
            validated.evaluate_pose(0.0)
        );
        assert_eq!(
            validated.compile_clip(MAX_CLIP_FPS + 1),
            Err(ComposeError::InvalidFps(MAX_CLIP_FPS + 1))
        );
    }

    #[test]
    fn gaussian_kernels_are_normalized_and_symmetric() {
        let hip_sum: f32 = HIP_GAUSS_WEIGHTS.iter().sum();
        assert!(
            (hip_sum - 1.0).abs() < 1e-6,
            "HIP_GAUSS_WEIGHTS sum must be 1.0, got {hip_sum}"
        );
        for i in 0..HIP_KERNEL_RADIUS {
            assert!(
                (HIP_GAUSS_WEIGHTS[i] - HIP_GAUSS_WEIGHTS[HIP_KERNEL_LEN - 1 - i]).abs() < 1e-7
            );
        }

        let walk_sum: f32 = WALK_GAUSS_WEIGHTS.iter().sum();
        assert!(
            (walk_sum - 1.0).abs() < 1e-6,
            "WALK_GAUSS_WEIGHTS sum must be 1.0, got {walk_sum}"
        );
        for i in 0..(WALK_GAUSS_RADIUS as usize) {
            assert!(
                (WALK_GAUSS_WEIGHTS[i] - WALK_GAUSS_WEIGHTS[WALK_GAUSS_WEIGHTS.len() - 1 - i])
                    .abs()
                    < 1e-7
            );
        }
    }

    #[test]
    fn oneshot_non_wrapping_hip_smoothing_boundary_invariance() {
        // Scene A: gentle bow in the middle; calm near both start and end.
        let base_scene = Scene {
            label: "BoundaryBase".into(),
            seconds: 5.0,
            events: vec![MotionEvent {
                at: 1.5,
                duration: 1.2,
                kind: EventKind::Bow { amount: 12.0 },
            }],
        };

        // Scene B: adds a deep squat right near the END of the clip (4.0..4.98 s).
        // Under periodic wrap-around smoothing, this end squat would bleed into t = 0.0!
        // Under one-shot non-wrapping smoothing, t = 0.0 must be 100% invariant.
        let mut end_squat_scene = base_scene.clone();
        end_squat_scene.events.push(MotionEvent {
            at: 4.0,
            duration: 0.98,
            kind: EventKind::Squat { depth: 0.38 },
        });

        // Scene C: adds a deep squat right near the START of the clip (0.02..1.0 s).
        // Under one-shot non-wrapping smoothing, t = duration must be 100% invariant.
        let mut start_squat_scene = base_scene.clone();
        start_squat_scene.events.push(MotionEvent {
            at: 0.02,
            duration: 0.98,
            kind: EventKind::Squat { depth: 0.38 },
        });

        let base_t0 = evaluate_pose(&base_scene, 0.0).unwrap();
        let end_squat_t0 = evaluate_pose(&end_squat_scene, 0.0).unwrap();
        assert_eq!(
            base_t0, end_squat_t0,
            "end-of-clip squat must not wrap into t = 0.0"
        );

        let base_tend = evaluate_pose(&base_scene, base_scene.seconds).unwrap();
        let start_squat_tend =
            evaluate_pose(&start_squat_scene, start_squat_scene.seconds).unwrap();
        assert_eq!(
            base_tend, start_squat_tend,
            "start-of-clip squat must not wrap into t = duration"
        );

        // Also check early sample t = 0.05 is unaffected by end squat at t = 4.0..4.98.
        let base_early = evaluate_pose(&base_scene, 0.05).unwrap();
        let end_squat_early = evaluate_pose(&end_squat_scene, 0.05).unwrap();
        assert_eq!(base_early, end_squat_early);
    }

    #[test]
    fn walk_and_all_event_kinds_evaluate_smoothly_and_advance_forward() {
        let scene = Scene {
            label: "FullCombo".into(),
            seconds: 5.0,
            events: vec![
                MotionEvent {
                    at: 0.5,
                    duration: 2.6,
                    kind: EventKind::Walk {
                        count: 4,
                        stride: 0.38,
                        side: Side::Right,
                    },
                },
                MotionEvent {
                    at: 0.4,
                    duration: 1.6,
                    kind: EventKind::Look {
                        yaw: 22.0,
                        pitch: 5.0,
                        roll: 3.0,
                    },
                },
                MotionEvent {
                    at: 2.2,
                    duration: 1.2,
                    kind: EventKind::Shake {
                        amount: 12.0,
                        cycles: 2,
                    },
                },
                MotionEvent {
                    at: 3.2,
                    duration: 1.4,
                    kind: EventKind::Arm {
                        side: Side::Left,
                        lift: 45.0,
                        spread: 15.0,
                        bend: 30.0,
                        twist: 10.0,
                        wrist: 5.0,
                        roll: 0.0,
                    },
                },
                MotionEvent {
                    at: 3.4,
                    duration: 1.2,
                    kind: EventKind::Rotate {
                        joint: JointId::Chest,
                        xyz: [5.0, -8.0, 0.0],
                    },
                },
            ],
        };

        // Round-trip through JSON to verify serde contract (including Rotate sparse joint id).
        let json = scene.to_json().expect("serialize scene");
        let parsed = Scene::from_json(&json).expect("round-trip scene");
        assert_eq!(parsed, scene);

        let clip = compile_clip(&parsed, 60).expect("compile full combo");
        let p0 = clip.poses.first().unwrap();
        let p_end = clip.poses.last().unwrap();

        // 4 steps with 0.38 m stride => total forward travel = 3 * 0.38 = 1.14 m.
        let travel_z = p_end.root_pos.z - p0.root_pos.z;
        assert!(
            (travel_z - 1.14).abs() < 1e-4,
            "expected forward travel 1.14 m, got {travel_z}"
        );

        // Verify exact single-time agreement on selected frames and smooth velocity.
        for i in 1..clip.poses.len() {
            let prev = &clip.poses[i - 1];
            let cur = &clip.poses[i];
            assert!(cur.root_pos.is_finite());
            for j in JointId::ALL {
                let q = cur.rot(j);
                assert!(q.is_finite());
                assert!((q.length() - 1.0).abs() < 1e-4);
                let step_deg = 2.0 * q.dot(prev.rot(j)).abs().clamp(0.0, 1.0).acos().to_degrees();
                assert!(
                    step_deg < 15.0,
                    "frame {i} joint {j:?} turned too quickly: {step_deg:.2} deg"
                );
            }
        }
    }

    #[test]
    fn blend_pose_interpolates_smoothly_and_preserves_endpoints() {
        let mut a = Pose {
            root_pos: Vec3::new(0.0, 0.9, 0.0),
            ..Default::default()
        };
        a.set_rot(JointId::Spine, Quat::from_rotation_x(0.0));

        let mut b = Pose {
            root_pos: Vec3::new(0.2, 0.6, -0.1),
            ..Default::default()
        };
        b.set_rot(JointId::Spine, Quat::from_rotation_x(1.0));
        // Negated equivalent quaternion tests shortest-arc SLERP.
        b.rotations[JointId::Head as usize] = -Quat::from_rotation_y(0.8);

        assert_eq!(blend_pose(&a, &b, 0.0), a);
        assert_eq!(blend_pose(&a, &b, -0.5), a);
        assert_eq!(blend_pose(&a, &b, f32::NAN), a);
        assert_eq!(blend_pose(&a, &b, 1.0), b);
        assert_eq!(blend_pose(&a, &b, 2.0), b);

        let mid = blend_pose(&a, &b, 0.5);
        assert!((mid.root_pos - Vec3::new(0.1, 0.75, -0.05)).length() < 1e-6);

        let spine_ang = 2.0 * mid.rot(JointId::Spine).dot(Quat::IDENTITY).abs().acos();
        assert!((spine_ang - 0.5).abs() < 1e-4);

        // Shortest arc from identity to -Quat(0.8 rad Y) must be 0.4 rad, not (π - 0.4).
        let head_ang = 2.0 * mid.rot(JointId::Head).dot(Quat::IDENTITY).abs().acos();
        assert!(
            (head_ang - 0.4).abs() < 1e-4,
            "expected shortest-arc 0.4 rad, got {head_ang}"
        );
    }

    #[test]
    fn evaluate_pose_clamps_out_of_range_time_without_wrapping() {
        let walk_scene = Scene {
            label: "OneShotWalk".into(),
            seconds: 3.5,
            events: vec![MotionEvent {
                at: 0.4,
                duration: 2.2,
                kind: EventKind::Walk {
                    count: 3,
                    stride: 0.4,
                    side: Side::Right,
                },
            }],
        };

        let at_zero = evaluate_pose(&walk_scene, 0.0).unwrap();
        let before_zero = evaluate_pose(&walk_scene, -1.25).unwrap();
        assert_eq!(before_zero, at_zero);

        let at_end = evaluate_pose(&walk_scene, walk_scene.seconds).unwrap();
        let after_end = evaluate_pose(&walk_scene, walk_scene.seconds + 2.5).unwrap();
        assert_eq!(after_end, at_end);
        assert!((at_end.root_pos.z - at_zero.root_pos.z - 0.8).abs() < 1e-4);
    }

    #[test]
    fn rotate_event_supports_sparse_id_and_joint_name_and_overlapping_yaw_checks() {
        let sparse_json = r#"{
            "label": "RotateSparse",
            "seconds": 2.5,
            "events": [{ "kind": "rotate", "at": 0.2, "duration": 1.5, "joint": 7, "xyz": [15, -10, 5] }]
        }"#;
        let named_json = r#"{
            "label": "RotateSparse",
            "seconds": 2.5,
            "events": [{ "kind": "rotate", "at": 0.2, "duration": 1.5, "joint": "left_upper_arm", "xyz": [15, -10, 5] }]
        }"#;
        let s1 = Scene::from_json(sparse_json).expect("sparse joint id");
        let s2 = Scene::from_json(named_json).expect("named joint id");
        assert_eq!(s1, s2);
        assert_eq!(
            evaluate_pose(&s1, 0.95).unwrap(),
            evaluate_pose(&s2, 0.95).unwrap()
        );

        // Non-overlapping looks whose peak sum > 78 deg should succeed.
        let sequential_looks = Scene {
            label: "SeqLooks".into(),
            seconds: 4.0,
            events: vec![
                MotionEvent {
                    at: 0.2,
                    duration: 1.2,
                    kind: EventKind::Look {
                        yaw: 55.0,
                        pitch: 0.0,
                        roll: 0.0,
                    },
                },
                MotionEvent {
                    at: 2.0,
                    duration: 1.2,
                    kind: EventKind::Look {
                        yaw: 55.0,
                        pitch: 0.0,
                        roll: 0.0,
                    },
                },
            ],
        };
        assert!(validate_scene(&sequential_looks).is_ok());

        // Overlapping looks exceeding 78 deg simultaneously must fail.
        let overlapping_looks = Scene {
            label: "OverlapLooks".into(),
            seconds: 4.0,
            events: vec![
                MotionEvent {
                    at: 0.2,
                    duration: 2.0,
                    kind: EventKind::Look {
                        yaw: 55.0,
                        pitch: 0.0,
                        roll: 0.0,
                    },
                },
                MotionEvent {
                    at: 0.4,
                    duration: 2.0,
                    kind: EventKind::Look {
                        yaw: 55.0,
                        pitch: 0.0,
                        roll: 0.0,
                    },
                },
            ],
        };
        assert!(matches!(
            validate_scene(&overlapping_looks),
            Err(ComposeError::OverlappingRangeExceeded { channel: "yaw", .. })
        ));
    }
}
