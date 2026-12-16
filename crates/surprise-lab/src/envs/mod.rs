//! Manager-based RL environment runtime, configuration, builders, state views, and built-in MDP terms.

pub mod builder;
pub mod env_state;
pub mod env_view;
pub mod manager_based_rl_env;
pub mod manager_based_rl_env_cfg;
pub mod mdp;
pub mod vec_env;
pub mod velocity_env_cfg;

pub use builder::{
    EnvCfgBuilder, EventManagerBuilder, ObsGroupBuilder, RewardManagerBuilder,
    TerminationManagerBuilder,
};
pub use env_state::EnvState;
pub use env_view::{
    ClearanceTarget, EnvView, KinematicsLeaves, compile_clearance_targets, eval_clearance,
};
pub use manager_based_rl_env::{
    Domain, EnvBuildOptions, ManagerBasedCotangent, ManagerBasedRlEnv, ManagerBasedRlEnvTape,
    Physics, PhysicsBackend, PhysicsDr, StepResult,
};
pub use manager_based_rl_env_cfg::{
    CommandManagerCfg, CommandTermCfg, EventManagerCfg, EventMode, EventTerm, EventTermCfg,
    JointMask, ManagerBasedRlEnvCfg, ObsGroupCfg, ObsTermCfg, ObservationManagerCfg,
    PhysicsRandomizationParams, PushEventSpec, PushGate, ResetRandomizationParams,
    RewardManagerCfg, RewardTermCfg, SensorNoiseCfg, SimCfg, StartupRandomizationParams,
    TerminationKind, TerminationManagerCfg, TerminationTermCfg,
};
pub use vec_env::{
    ActionSpec, CurriculumSnapshot, DiffVecEnv, Mode, ObsBatch, ObsGroupSpec, ObsGroupsSpec,
    StepGrads, StepOutput, VecEnv,
};
pub use velocity_env_cfg::{
    LocomotionCommandsCfg, LocomotionRewardsCfg, LocomotionTerminationsCfg,
    LocomotionVelocityEnvCfg, WeightedTerm,
};
