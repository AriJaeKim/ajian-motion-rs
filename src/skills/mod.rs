//! Zero-allocation analytical full-body procedural skills ported from Ajian Motion
//! `v6.5.0` (`Ajian-Motion/ajian-motion@bbd381aa89e019cecd084bd8466a87fe00a6977e`, MIT).
//!
//! All per-frame `sample*` evaluators use fixed stack storage only (zero heap allocations),
//! sanitize non-finite inputs, and produce unit-norm quaternions in Ajian coordinates
//! (`+X` actor right, `+Y` up, `+Z` forward, metres).

pub mod interact;
pub mod jump;
pub mod kin;
pub mod ladder;
pub mod recovery;
pub mod seating;
pub mod stairs;
pub mod terrain;
pub mod vault;

pub use interact::{
    DoorAction, DoorMemo, DoorOpenParams, DoorSample, PickupMemo, PickupParams, PickupSample,
    ReachOffset, sample_door_open, sample_door_open_held, sample_pickup_reach,
    sample_pickup_reach_held,
};
pub use jump::{
    JumpKind, JumpMemo, JumpParams, JumpSample, flight_duration_s, flight_z, sample_jump,
    sample_jump_held,
};
pub use kin::{
    ArmIkTarget, PALM_GRIP_OFFSET_M, align_quat, ease, frame_from_z_hint, mix,
    palm_grip_offset_local, qtime_sign_continuity, sanitize_f32, sanitize_quat, sanitize_unit_vec3,
    smoother, solve_arm_ik, upper_chest_world_frame, wrap_pi,
};
pub use ladder::{
    LadderCoordination, LadderMemo, LadderParams, LadderSample, sample_ladder_climb,
    sample_ladder_climb_held,
};
pub use recovery::{
    CrouchMoveMemo, CrouchMoveParams, RecoverySample, ReversalMemo, ReversalParams,
    sample_crouch_move, sample_crouch_move_held, sample_reversal, sample_reversal_held,
};
pub use seating::{
    SeatedArmPose, SeatingMemo, SeatingParams, SeatingPhase, SeatingSample, SeatingState,
    blend_seating_with_gait, sample_seated_idle, sample_seated_idle_held, sample_seating_held,
    sample_sit_down, sample_sit_down_held, sample_stand_up, sample_stand_up_held,
};
pub use stairs::{
    StairMemo, StairParams, StairSample, sample_stair_phase, sample_stair_phase_held,
};
pub use terrain::{
    SlopeAdaptParams, SlopeAdaptSample, SlopeMemo, adapt_pose_to_terrain,
    adapt_pose_to_terrain_held, sample_slope_gait,
};
pub use vault::{
    VaultMemo, VaultParams, VaultSample, VaultStyle, resolve_style, sample_vault, sample_vault_held,
};
