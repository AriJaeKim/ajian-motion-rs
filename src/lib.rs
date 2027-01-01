//! Zero-allocation Rust port of Ajian Motion's MIT procedural humanoid motion
//! engine.

pub mod balance;
pub mod bvh;
pub mod check;
pub mod compose;
pub mod digits;
pub mod gait;
pub mod gestures;
pub mod retarget;
pub mod rig;
pub mod types;

pub use types::{DEFAULT_HIPS_Y_M, JointId, Pose, TOPOLOGICAL_ORDER};
pub mod conversational_hands;
pub mod gesture_pose;
pub mod skills;
pub mod stride;
