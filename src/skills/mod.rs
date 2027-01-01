//! Zero-allocation analytical full-body procedural skills ported from Ajian Motion
//! `v6.5.0` (`Ajian-Motion/ajian-motion@bbd381aa89e019cecd084bd8466a87fe00a6977e`, MIT).
//!
//! All per-frame `sample*` evaluators use fixed stack storage only (zero heap allocations),
//! sanitize non-finite inputs, and produce unit-norm quaternions in Ajian coordinates
//! (`+X` actor right, `+Y` up, `+Z` forward, metres).

pub mod jump;
pub mod kin;
pub mod recovery;
pub mod stairs;
pub mod vault;

pub use jump::{JumpKind, JumpParams, JumpSample, flight_duration_s, flight_z, sample_jump};
pub use kin::{
    align_quat, ease, frame_from_z_hint, mix, qtime_sign_continuity, sanitize_f32, sanitize_quat,
    sanitize_unit_vec3, smoother, wrap_pi,
};
pub use recovery::{RecoverySample, sample_crouch_move, sample_reversal};
pub use stairs::{StairParams, StairSample, sample_stair_phase};
pub use vault::{VaultParams, VaultSample, VaultStyle, resolve_style, sample_vault};
