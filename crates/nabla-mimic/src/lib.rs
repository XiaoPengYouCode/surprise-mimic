//! G1 motion tracking observations, rewards, and evaluation on Burn tensors.

mod base_policy;
mod error;
pub use error::{Error, Result};

mod evaluation;
mod geometry;
mod model;
mod motion;
mod randomization;
mod robot;
mod task;

pub use base_policy::BeniOnnxBase;
pub use evaluation::{ClipScore, Evaluation, Fall, Scores};
pub use model::{BODY_NAMES, JOINTS, Link, Model};
pub use motion::{Clip, LAFAN1_G1_MANIFEST, MotionLibrary};
pub use nabla_env::ManagerBasedRlEnvCfg;
pub use robot::{ClearanceBox, FootCapsule, RobotSpec};
pub use task::{Mode, Observation, State, TERM_NAMES, Terms, TrackingTask};

#[cfg(test)]
mod fixture;
#[cfg(test)]
mod tests;
