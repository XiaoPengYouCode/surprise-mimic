mod goals;
mod network;
mod optimize;
mod update;

pub use goals::{Goals, goal_indices};
pub use network::{Actor, Critic, Dynamics};
pub use optimize::{Optimizer, OptimizerKind, learning_rate};
pub use update::{
    ActorCritic, HORIZON, ImaginedEnvironment, Observation, Rollout, UpdateStage, UpdateStats,
    imagine,
};

pub fn autoreleasepool<T>(f: impl FnOnce() -> T) -> T {
    #[cfg(all(target_os = "macos", feature = "metal"))]
    {
        objc2::rc::autoreleasepool(|_| f())
    }
    #[cfg(not(all(target_os = "macos", feature = "metal")))]
    {
        f()
    }
}
