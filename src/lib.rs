//! Zero-allocation Rust port of Ajian Motion's MIT procedural humanoid motion
//! engine.

pub mod balance;
pub mod bvh;
pub mod check;
pub mod compose;
pub mod conversational_hands;
pub mod digits;
pub mod gait;
pub mod gesture_pose;
pub mod gestures;
pub mod held;
pub mod retarget;
pub mod rig;
pub mod skills;
pub mod stride;
pub mod types;

pub use held::{Held, SteadyKey};
pub use skills::{
    DoorAction, DoorMemo, DoorOpenParams, DoorSample, LadderCoordination, LadderMemo, LadderParams,
    LadderSample, PickupMemo, PickupParams, PickupSample, ReachOffset, SeatedArmPose, SeatingMemo,
    SeatingParams, SeatingPhase, SeatingSample, SeatingState, SlopeAdaptParams, SlopeAdaptSample,
    SlopeMemo, adapt_pose_to_terrain, adapt_pose_to_terrain_held, blend_seating_with_gait,
    sample_door_open, sample_door_open_held, sample_ladder_climb, sample_ladder_climb_held,
    sample_pickup_reach, sample_pickup_reach_held, sample_seated_idle, sample_seated_idle_held,
    sample_seating_held, sample_sit_down, sample_sit_down_held, sample_slope_gait, sample_stand_up,
    sample_stand_up_held,
};
pub use types::{DEFAULT_HIPS_Y_M, Detail, JointId, Pose, TOPOLOGICAL_ORDER};
