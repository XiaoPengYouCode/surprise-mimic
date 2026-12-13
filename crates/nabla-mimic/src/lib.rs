//! G1 motion tracking observations, rewards, and evaluation on Burn tensors.

mod base_policy;
mod error;
pub use error::{Error, Result};

mod evaluation;
mod geometry;
mod model;
mod motion;
mod obs_manager;
mod randomization;
mod robot;
mod task;
mod velocity;

pub use base_policy::BeniOnnxBase;
pub use evaluation::{ClipScore, Evaluation, Fall, Scores};
pub use model::{BODY_NAMES, JOINTS, Link, Model};
pub use motion::{Clip, LAFAN1_G1_MANIFEST, MotionLibrary};
pub use nabla_env::ManagerBasedRlEnvCfg;
pub use obs_manager::{ObsContext, ObsManager, TerrainSampler};
pub use robot::{ClearanceBox, FootCapsule, RobotSpec};
pub use task::{Mode, Observation, State, TERM_NAMES, Terms, TrackingTask};
pub use velocity::{VelocityObs, VelocityState, VelocityTask};

#[cfg(test)]
mod fixture;
#[cfg(test)]
mod tests;
