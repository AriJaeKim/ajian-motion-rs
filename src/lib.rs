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
pub use types::{DEFAULT_HIPS_Y_M, Detail, JointId, Pose, TOPOLOGICAL_ORDER};
