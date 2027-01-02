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

pub use jump::{
    JumpKind, JumpMemo, JumpParams, JumpSample, flight_duration_s, flight_z, sample_jump,
    sample_jump_held,
};
pub use kin::{
    ArmIkTarget, PALM_GRIP_OFFSET_M, align_quat, ease, frame_from_z_hint, mix,
    palm_grip_offset_local, qtime_sign_continuity, sanitize_f32, sanitize_quat, sanitize_unit_vec3,
    smoother, solve_arm_ik, upper_chest_world_frame, wrap_pi,
};
pub use recovery::{
    CrouchMoveMemo, CrouchMoveParams, RecoverySample, ReversalMemo, ReversalParams,
    sample_crouch_move, sample_crouch_move_held, sample_reversal, sample_reversal_held,
};
pub use stairs::{
    StairMemo, StairParams, StairSample, sample_stair_phase, sample_stair_phase_held,
};
pub use vault::{
    VaultMemo, VaultParams, VaultSample, VaultStyle, resolve_style, sample_vault, sample_vault_held,
};
