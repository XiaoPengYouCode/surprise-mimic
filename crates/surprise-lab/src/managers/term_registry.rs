//! Open, thread-safe plugin registry for `func + params` MDP term configs.
//!
//! Mirrors Isaac Lab's open callable term pattern: built-in MDP terms register via
//! `crate::envs::mdp::register_builtin_terms()` on first lookup, and downstream task plugins
//! can register custom observation, reward, termination, and command factories at runtime
//! without `surprise-lab` knowing their types.

use crate::assets::model::Model;
use crate::envs::env_view::EnvView;
use crate::envs::manager_based_rl_env_cfg::{ObservationManagerCfg, RewardTermCfg};
use crate::error::{Error, Result};
use crate::managers::action_manager::ActionManager;
use crate::managers::command_manager::{CommandManager, CommandTerm};
use crate::managers::observation_manager::{FusedObsEvaluator, TerrainSampler};
use crate::managers::reward_manager::{FusedRewardEvaluator, RewardFn};
use crate::managers::termination_manager::TerminationFn;
use crate::sensors::sensor_manager::SensorManager;
use burn::tensor::{Device, Tensor};
use serde::de::DeserializeOwned;
use std::any::Any;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Once, OnceLock, PoisonError, RwLock};

/// Compiled differentiable observation term closure returning `[N, dim]`.
pub type ObsFn = Arc<dyn Fn(&EnvView<'_>) -> Result<Tensor<2>> + Send + Sync>;

/// Compiled observation VJP-dot closure returning `<obs(view), d_term>` (`[1]` scalar)
/// directly without materializing detached/constant feature blocks.
pub type ObsVjpDotFn = Arc<dyn Fn(&EnvView<'_>, Tensor<2>) -> Result<Tensor<1>> + Send + Sync>;

/// Factory closure compiling an optional [`ObsVjpDotFn`] for an observation term.
pub type ObsVjpDotCompileFn =
    Arc<dyn Fn(&CompileContext<'_>, &serde_json::Value) -> Result<ObsVjpDotFn> + Send + Sync>;

/// Factory closure compiling a reward term from JSON parameters.
///
/// Returns `(func, scale_by_dt)`.
pub type RewardCompileFn =
    Arc<dyn Fn(&CompileContext<'_>, &serde_json::Value) -> Result<(RewardFn, bool)> + Send + Sync>;

/// Factory closure attempting to compile an entire reward term list into a single fused evaluator.
pub type FusedRewardCompileFn = Arc<
    dyn Fn(&CompileContext<'_>, &[RewardTermCfg]) -> Result<Option<Arc<dyn FusedRewardEvaluator>>>
        + Send
        + Sync,
>;

/// Factory closure attempting to compile an entire observation configuration into a single fused
/// evaluator and analytical VJP backend.
pub type FusedObsCompileFn = Arc<
    dyn Fn(
            &CompileContext<'_>,
            &ObservationManagerCfg,
        ) -> Result<Option<Arc<dyn FusedObsEvaluator>>>
        + Send
        + Sync,
>;

/// Factory closure compiling a termination term from JSON parameters.
pub type TerminationCompileFn =
    Arc<dyn Fn(&CompileContext<'_>, &serde_json::Value) -> Result<TerminationFn> + Send + Sync>;

/// Factory closure compiling an observation term from JSON parameters.
///
/// Returns `(func, feature_dim)`.
pub type ObsCompileFn =
    Arc<dyn Fn(&CompileContext<'_>, &serde_json::Value) -> Result<(ObsFn, usize)> + Send + Sync>;

/// Factory closure compiling a command term from JSON parameters.
pub type CommandCompileFn = Arc<
    dyn Fn(&CompileContext<'_>, &serde_json::Value) -> Result<Box<dyn CommandTerm>> + Send + Sync,
>;

/// Compile-time context passed to registered MDP term factories.
pub struct CompileContext<'a> {
    pub model: &'a Model,
    pub device: &'a Device,
    pub active_entity_name: &'a str,
    pub actions: &'a ActionManager,
    pub sensors: &'a SensorManager,
    pub terrain: Option<&'a TerrainSampler>,
    pub commands: &'a CommandManager,
    pub dt: f64,
    /// Open extension bag allowing downstream task plugins to inject
    /// domain-specific runtime resources without coupling `surprise-lab`.
    pub extras: &'a BTreeMap<String, Arc<dyn Any + Send + Sync>>,
}

impl CompileContext<'_> {
    /// Retrieves a borrowed reference to a typed plugin resource stored in [`Self::extras`].
    pub fn extra_ref<T: Any + Send + Sync + 'static>(&self, key: &str) -> Result<&T> {
        let entry = self.extras.get(key).ok_or_else(|| Error::InvalidConfig {
            field: "extras",
            reason: format!("missing compile context resource `{key}`"),
        })?;
        (**entry)
            .downcast_ref::<T>()
            .ok_or_else(|| Error::InvalidConfig {
                field: "extras",
                reason: format!(
                    "compile context resource `{key}` does not match expected type `{}`",
                    std::any::type_name::<T>()
                ),
            })
    }

    /// Retrieves a cloned `Arc<T>` handle to a typed plugin resource stored in [`Self::extras`].
    pub fn extra_arc<T: Any + Send + Sync + 'static>(&self, key: &str) -> Result<Arc<T>> {
        let entry = self.extras.get(key).ok_or_else(|| Error::InvalidConfig {
            field: "extras",
            reason: format!("missing compile context resource `{key}`"),
        })?;
        Arc::downcast::<T>(Arc::clone(entry)).map_err(|_| Error::InvalidConfig {
            field: "extras",
            reason: format!(
                "compile context resource `{key}` does not match expected type `{}`",
                std::any::type_name::<T>()
            ),
        })
    }
}

/// Deserializes typed parameters for registered term `func` from a JSON value.
///
/// Treats `serde_json::Value::Null` as an empty JSON object `{}` so parameterless
/// or all-defaulted parameter structs work effortlessly.
pub fn parse_params<T: DeserializeOwned>(func: &str, params: &serde_json::Value) -> Result<T> {
    let normalized = if params.is_null() {
        serde_json::Value::Object(serde_json::Map::new())
    } else {
        params.clone()
    };
    serde_json::from_value(normalized).map_err(|err| Error::InvalidConfig {
        field: "params",
        reason: format!("invalid params for term `{func}`: {err}"),
    })
}

/// Registration entry for a reward term factory.
#[derive(Clone)]
pub struct RewardFactory {
    pub validate: fn(&serde_json::Value) -> Result<()>,
    pub compile: RewardCompileFn,
    pub needs_kinematics: bool,
}

/// Registration entry for a termination term factory.
#[derive(Clone)]
pub struct TerminationFactory {
    pub validate: fn(&serde_json::Value) -> Result<()>,
    pub compile: TerminationCompileFn,
    pub needs_kinematics: bool,
}

/// Registration entry for an observation term factory.
#[derive(Clone)]
pub struct ObsFactory {
    pub validate: fn(&serde_json::Value) -> Result<()>,
    pub compile: ObsCompileFn,
    pub needs_kinematics: bool,
}

/// Registration entry for a command term factory.
#[derive(Clone)]
pub struct CommandFactory {
    pub validate: fn(&serde_json::Value) -> Result<()>,
    pub compile: CommandCompileFn,
}

#[derive(Clone)]
struct RegisteredObsFactory {
    factory: ObsFactory,
    compile_vjp_dot: Option<ObsVjpDotCompileFn>,
}

#[derive(Default)]
struct RegistryInner {
    rewards: HashMap<String, RewardFactory>,
    fused_rewards: Vec<FusedRewardCompileFn>,
    terminations: HashMap<String, TerminationFactory>,
    observations: HashMap<String, RegisteredObsFactory>,
    fused_observations: Vec<FusedObsCompileFn>,
    commands: HashMap<String, CommandFactory>,
}

static REGISTRY: OnceLock<RwLock<RegistryInner>> = OnceLock::new();
static BUILTIN_INIT: Once = Once::new();

fn registry() -> &'static RwLock<RegistryInner> {
    REGISTRY.get_or_init(|| RwLock::new(RegistryInner::default()))
}

fn ensure_builtins() {
    BUILTIN_INIT.call_once(|| {
        crate::envs::mdp::register_builtin_terms();
    });
}

/// Registers a reward term factory under `id`.
pub fn register_reward_term(id: &'static str, factory: RewardFactory) {
    let mut guard = registry().write().unwrap_or_else(PoisonError::into_inner);
    guard.rewards.insert(id.to_owned(), factory);
}

/// Registers an optional plugin fused-reward compiler tried across all configured reward terms.
pub fn register_fused_reward_compiler(compiler: FusedRewardCompileFn) {
    let mut guard = registry().write().unwrap_or_else(PoisonError::into_inner);
    guard.fused_rewards.push(compiler);
}

/// Registers an optional plugin fused-observation compiler tried across the configured groups.
pub fn register_fused_obs_compiler(compiler: FusedObsCompileFn) {
    let mut guard = registry().write().unwrap_or_else(PoisonError::into_inner);
    guard.fused_observations.push(compiler);
}

/// Registers a termination term factory under `id`.
pub fn register_termination_term(id: &'static str, factory: TerminationFactory) {
    let mut guard = registry().write().unwrap_or_else(PoisonError::into_inner);
    guard.terminations.insert(id.to_owned(), factory);
}

/// Registers an observation term factory under `id`.
pub fn register_obs_term(id: &'static str, factory: ObsFactory) {
    let mut guard = registry().write().unwrap_or_else(PoisonError::into_inner);
    guard.observations.insert(
        id.to_owned(),
        RegisteredObsFactory {
            factory,
            compile_vjp_dot: None,
        },
    );
}

/// Registers an observation term factory under `id` together with an optional [`ObsVjpDotCompileFn`]
/// fast path used during `obs_vjp` / `step_vjp` when the term has no non-linear post-clipping.
pub fn register_obs_term_with_vjp_dot(
    id: &'static str,
    factory: ObsFactory,
    compile_vjp_dot: ObsVjpDotCompileFn,
) {
    let mut guard = registry().write().unwrap_or_else(PoisonError::into_inner);
    guard.observations.insert(
        id.to_owned(),
        RegisteredObsFactory {
            factory,
            compile_vjp_dot: Some(compile_vjp_dot),
        },
    );
}

/// Registers a command term factory under `id`.
pub fn register_command_term(id: &'static str, factory: CommandFactory) {
    let mut guard = registry().write().unwrap_or_else(PoisonError::into_inner);
    guard.commands.insert(id.to_owned(), factory);
}

/// Validates JSON parameters for a registered reward term `func`.
pub fn validate_reward_term(func: &str, params: &serde_json::Value) -> Result<()> {
    ensure_builtins();
    let validate =
        {
            let guard = registry().read().unwrap_or_else(PoisonError::into_inner);
            guard.rewards.get(func).map(|f| f.validate).ok_or_else(|| {
                Error::UnsupportedTaskTerm {
                    term: func.to_owned(),
                    family: "reward",
                }
            })?
        };
    validate(params)
}

/// Validates JSON parameters for a registered termination term `func`.
pub fn validate_termination_term(func: &str, params: &serde_json::Value) -> Result<()> {
    ensure_builtins();
    let validate = {
        let guard = registry().read().unwrap_or_else(PoisonError::into_inner);
        guard
            .terminations
            .get(func)
            .map(|f| f.validate)
            .ok_or_else(|| Error::UnsupportedTaskTerm {
                term: func.to_owned(),
                family: "termination",
            })?
    };
    validate(params)
}

/// Validates JSON parameters for a registered observation term `func`.
pub fn validate_obs_term(func: &str, params: &serde_json::Value) -> Result<()> {
    ensure_builtins();
    let validate = {
        let guard = registry().read().unwrap_or_else(PoisonError::into_inner);
        guard
            .observations
            .get(func)
            .map(|f| f.factory.validate)
            .ok_or_else(|| Error::UnsupportedTaskTerm {
                term: func.to_owned(),
                family: "observation",
            })?
    };
    validate(params)
}

/// Validates JSON parameters for a registered command term `func`.
pub fn validate_command_term(func: &str, params: &serde_json::Value) -> Result<()> {
    ensure_builtins();
    let validate = {
        let guard = registry().read().unwrap_or_else(PoisonError::into_inner);
        guard
            .commands
            .get(func)
            .map(|f| f.validate)
            .ok_or_else(|| Error::UnsupportedTaskTerm {
                term: func.to_owned(),
                family: "command",
            })?
    };
    validate(params)
}

/// Compiles a registered reward term `func`, returning `(func, scale_by_dt, needs_kinematics)`.
pub fn compile_reward_term(
    ctx: &CompileContext<'_>,
    func: &str,
    params: &serde_json::Value,
) -> Result<(RewardFn, bool, bool)> {
    ensure_builtins();
    let factory = {
        let guard = registry().read().unwrap_or_else(PoisonError::into_inner);
        guard
            .rewards
            .get(func)
            .cloned()
            .ok_or_else(|| Error::UnsupportedTaskTerm {
                term: func.to_owned(),
                family: "reward",
            })?
    };
    (factory.validate)(params)?;
    let (reward_fn, scale_by_dt) = (factory.compile)(ctx, params)?;
    Ok((reward_fn, scale_by_dt, factory.needs_kinematics))
}

/// Attempts to compile `terms` into a single fused reward evaluator / analytical VJP backend.
pub fn compile_fused_reward(
    ctx: &CompileContext<'_>,
    terms: &[RewardTermCfg],
) -> Result<Option<Arc<dyn FusedRewardEvaluator>>> {
    ensure_builtins();
    let compilers: Vec<FusedRewardCompileFn> = {
        let guard = registry().read().unwrap_or_else(PoisonError::into_inner);
        guard.fused_rewards.clone()
    };
    for compiler in compilers {
        if let Some(evaluator) = compiler(ctx, terms)? {
            return Ok(Some(evaluator));
        }
    }
    Ok(None)
}

/// Attempts to compile `cfg` into a single fused observation evaluator / analytical VJP backend.
pub fn compile_fused_obs(
    ctx: &CompileContext<'_>,
    cfg: &ObservationManagerCfg,
) -> Result<Option<Arc<dyn FusedObsEvaluator>>> {
    ensure_builtins();
    let compilers: Vec<FusedObsCompileFn> = {
        let guard = registry().read().unwrap_or_else(PoisonError::into_inner);
        guard.fused_observations.clone()
    };
    for compiler in compilers {
        if let Some(evaluator) = compiler(ctx, cfg)? {
            return Ok(Some(evaluator));
        }
    }
    Ok(None)
}

/// Compiles a registered termination term `func`, returning `(func, needs_kinematics)`.
pub fn compile_termination_term(
    ctx: &CompileContext<'_>,
    func: &str,
    params: &serde_json::Value,
) -> Result<(TerminationFn, bool)> {
    ensure_builtins();
    let factory = {
        let guard = registry().read().unwrap_or_else(PoisonError::into_inner);
        guard
            .terminations
            .get(func)
            .cloned()
            .ok_or_else(|| Error::UnsupportedTaskTerm {
                term: func.to_owned(),
                family: "termination",
            })?
    };
    (factory.validate)(params)?;
    let term_fn = (factory.compile)(ctx, params)?;
    Ok((term_fn, factory.needs_kinematics))
}

/// Compiles a registered observation term `func`, returning `(func, dim, needs_kinematics)`.
pub fn compile_obs_term(
    ctx: &CompileContext<'_>,
    func: &str,
    params: &serde_json::Value,
) -> Result<(ObsFn, usize, bool)> {
    let (obs_fn, _vjp_dot, dim, needs_kinematics) = compile_obs_term_full(ctx, func, params)?;
    Ok((obs_fn, dim, needs_kinematics))
}

/// Compiles a registered observation term `func`, returning
/// `(func, vjp_dot, dim, needs_kinematics)`.
pub fn compile_obs_term_full(
    ctx: &CompileContext<'_>,
    func: &str,
    params: &serde_json::Value,
) -> Result<(ObsFn, Option<ObsVjpDotFn>, usize, bool)> {
    ensure_builtins();
    let registered = {
        let guard = registry().read().unwrap_or_else(PoisonError::into_inner);
        guard
            .observations
            .get(func)
            .cloned()
            .ok_or_else(|| Error::UnsupportedTaskTerm {
                term: func.to_owned(),
                family: "observation",
            })?
    };
    (registered.factory.validate)(params)?;
    let (obs_fn, dim) = (registered.factory.compile)(ctx, params)?;
    let vjp_dot = registered
        .compile_vjp_dot
        .map(|compile_fn| compile_fn(ctx, params))
        .transpose()?;
    Ok((obs_fn, vjp_dot, dim, registered.factory.needs_kinematics))
}

/// Compiles a registered command term `func`.
pub fn compile_command_term(
    ctx: &CompileContext<'_>,
    func: &str,
    params: &serde_json::Value,
) -> Result<Box<dyn CommandTerm>> {
    ensure_builtins();
    let factory = {
        let guard = registry().read().unwrap_or_else(PoisonError::into_inner);
        guard
            .commands
            .get(func)
            .cloned()
            .ok_or_else(|| Error::UnsupportedTaskTerm {
                term: func.to_owned(),
                family: "command",
            })?
    };
    (factory.validate)(params)?;
    (factory.compile)(ctx, params)
}

/// Namespace facade exposing the global term registry functions as associated methods.
pub struct TermRegistry;

impl TermRegistry {
    pub fn register_reward_term(id: &'static str, factory: RewardFactory) {
        register_reward_term(id, factory);
    }

    pub fn register_termination_term(id: &'static str, factory: TerminationFactory) {
        register_termination_term(id, factory);
    }

    pub fn register_obs_term(id: &'static str, factory: ObsFactory) {
        register_obs_term(id, factory);
    }

    pub fn register_obs_term_with_vjp_dot(
        id: &'static str,
        factory: ObsFactory,
        compile_vjp_dot: ObsVjpDotCompileFn,
    ) {
        register_obs_term_with_vjp_dot(id, factory, compile_vjp_dot);
    }

    pub fn register_command_term(id: &'static str, factory: CommandFactory) {
        register_command_term(id, factory);
    }

    pub fn validate_reward_term(func: &str, params: &serde_json::Value) -> Result<()> {
        validate_reward_term(func, params)
    }

    pub fn validate_termination_term(func: &str, params: &serde_json::Value) -> Result<()> {
        validate_termination_term(func, params)
    }

    pub fn validate_obs_term(func: &str, params: &serde_json::Value) -> Result<()> {
        validate_obs_term(func, params)
    }

    pub fn validate_command_term(func: &str, params: &serde_json::Value) -> Result<()> {
        validate_command_term(func, params)
    }

    pub fn compile_reward_term(
        ctx: &CompileContext<'_>,
        func: &str,
        params: &serde_json::Value,
    ) -> Result<(RewardFn, bool, bool)> {
        compile_reward_term(ctx, func, params)
    }

    pub fn compile_termination_term(
        ctx: &CompileContext<'_>,
        func: &str,
        params: &serde_json::Value,
    ) -> Result<(TerminationFn, bool)> {
        compile_termination_term(ctx, func, params)
    }

    pub fn compile_obs_term(
        ctx: &CompileContext<'_>,
        func: &str,
        params: &serde_json::Value,
    ) -> Result<(ObsFn, usize, bool)> {
        compile_obs_term(ctx, func, params)
    }

    pub fn compile_obs_term_full(
        ctx: &CompileContext<'_>,
        func: &str,
        params: &serde_json::Value,
    ) -> Result<(ObsFn, Option<ObsVjpDotFn>, usize, bool)> {
        compile_obs_term_full(ctx, func, params)
    }

    pub fn compile_command_term(
        ctx: &CompileContext<'_>,
        func: &str,
        params: &serde_json::Value,
    ) -> Result<Box<dyn CommandTerm>> {
        compile_command_term(ctx, func, params)
    }
}
