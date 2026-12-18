//! Isaac Lab-style runtime managers, manager configurations, and open MDP term registry.

pub mod action_cfg;
pub mod action_manager;
pub mod command_manager;
pub mod curriculum_cfg;
pub mod curriculum_manager;
pub mod custom_terms;
pub mod event_manager;
pub mod metrics_cfg;
pub mod metrics_manager;
pub mod observation_manager;
pub mod reward_manager;
pub mod term_registry;
pub mod termination_manager;

pub use action_cfg::{
    ActionDelayCfg, ActionFilterCfg, ActionManagerCfg, ActionTerm, ActionTermCfg,
};
pub use action_manager::{ActionManager, ActionState, BaseController};
pub use command_manager::{CommandManager, CommandResetPose, CommandSnapshot, CommandTerm};
pub use curriculum_cfg::{
    CurriculumManagerCfg, CurriculumState, CurriculumTerm, CurriculumTermCfg, RewardStage,
};
pub use curriculum_manager::{CurriculumManager, EpisodeTerrainStats};
pub use custom_terms::{
    CustomEventEntry, CustomEventFn, CustomObsEntry, CustomObsFn, CustomRewardEntry,
    CustomRewardFn, CustomTerminationEntry, CustomTerminationFn, CustomTerms,
};
pub use event_manager::EventManager;
pub use metrics_cfg::{MetricKind, MetricTermCfg, MetricsManagerCfg};
pub use metrics_manager::{
    DeferredMetrics, MetricsManager, StepMetricSample, masked_max_1d, masked_mean_1d,
    masked_mean_rows,
};
pub use observation_manager::{
    CompiledObsGroup, CompiledObsTerm, FusedObsEvaluator, FusedObsVjp, JointSelection, ObsHistory,
    ObsManager, TerrainSampler,
};
pub use reward_manager::{
    CompiledRewardTerm, FusedRewardEvaluator, FusedRewardVjp, RewardFn, RewardManager, RewardOutput,
};
pub use term_registry::{
    CommandCompileFn, CommandFactory, CompileContext, FusedObsCompileFn, FusedRewardCompileFn,
    ObsCompileFn, ObsFactory, ObsFn, ObsVjpDotCompileFn, ObsVjpDotFn, RewardCompileFn,
    RewardFactory, TermRegistry, TerminationCompileFn, TerminationFactory, compile_command_term,
    compile_fused_obs, compile_fused_reward, compile_obs_term, compile_obs_term_full,
    compile_reward_term, compile_termination_term, parse_params, register_command_term,
    register_fused_obs_compiler, register_fused_reward_compiler, register_obs_term,
    register_obs_term_with_vjp_dot, register_reward_term, register_termination_term,
    validate_command_term, validate_obs_term, validate_reward_term, validate_termination_term,
};
pub use termination_manager::{CompiledTerminationTerm, TerminationFn, TerminationManager};
