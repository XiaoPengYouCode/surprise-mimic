//! Data preparation, training and evaluation for G1 motion tracking.

mod error;
pub use error::{Error, Result};
pub mod assets;
pub mod checkpoint;
mod continuation;
mod evaluate;
mod probe_random;
mod rollout;
pub mod sampler;
mod training;

pub use evaluate::{evaluate, record};
pub use training::{Schedule, train};

use burn::tensor::Device;
use nabla_engine::Engine;
use nabla_mimic::{MotionLibrary, TrackingTask};
use std::{path::Path, sync::Arc};

fn runtime(data: &Path) -> Result<(Device, Arc<Engine>, TrackingTask)> {
    if !cfg!(target_os = "macos") {
        return Err(Error::Invalid(
            "G1 physics requires an Apple Metal GPU".into(),
        ));
    }
    let device = Engine::default_device()?;
    let engine = Arc::new(Engine::new(&device)?);
    let task = TrackingTask::new(MotionLibrary::load(data, &device)?, &device)?;
    #[cfg(target_os = "macos")]
    let task = task.with_engine(engine.clone());
    Ok((device, engine, task))
}
