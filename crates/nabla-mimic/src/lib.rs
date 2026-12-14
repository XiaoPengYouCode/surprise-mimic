//! Multi-robot RL environment managers, tasks, sensors, curricula, and differentiable rewards on Burn tensors.

mod action_manager;
mod base_policy;
mod curriculum_manager;
mod custom_terms;
mod env_adapter;
mod error;
pub use error::{Error, Result};

mod evaluation;
mod geometry;
mod metrics_manager;
mod model;
mod motion;
mod obs_manager;
mod randomization;
mod robot;
mod sensor_manager;
mod task;
mod velocity;

pub use action_manager::{ActionManager, ActionState};
pub use base_policy::BeniOnnxBase;
pub use curriculum_manager::{CurriculumManager, EpisodeTerrainStats};
pub use custom_terms::{
    CustomObsContext, CustomObsEntry, CustomObsFn, CustomObsTarget, CustomRewardEntry,
    CustomRewardFn, CustomStepContext, CustomTerminationEntry, CustomTerminationFn, CustomTerms,
};
pub use env_adapter::{PhysicsBackend, TrackingEnv, TrackingEnvTape, VelocityEnv, VelocityEnvTape};
pub use evaluation::{ClipScore, Evaluation, Fall, Scores};
pub use metrics_manager::{MetricsManager, StepMetricSample};
pub use model::{BODY_NAMES, JOINTS, Link, Model};
pub use motion::{Clip, LAFAN1_G1_MANIFEST, MotionLibrary};
pub use nabla_env::ManagerBasedRlEnvCfg;
pub use obs_manager::{ObsContext, ObsHistory, ObsManager, TerrainSampler};
pub use randomization::{PhysicsDrBatch, Randomization};
pub use robot::{ClearanceBox, FootCapsule, RobotSpec};
pub use sensor_manager::{ContactReading, ImuReading, SensorManager, SensorReadings, SensorState};
pub use task::{Mode, Observation, State, TERM_NAMES, Terms, TrackingTask};
pub use velocity::{VelocityObs, VelocityState, VelocityTask};

#[cfg(test)]
mod fixture;
#[cfg(test)]
mod tests;
