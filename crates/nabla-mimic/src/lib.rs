//! G1 motion tracking observations, rewards, and evaluation on Burn tensors.

mod evaluation;
mod geometry;
mod model;
mod motion;
mod randomization;
mod task;

pub use evaluation::{ClipScore, Evaluation, Fall, Scores};
pub use model::{BODY_NAMES, JOINTS, Link, Model};
pub use motion::{Clip, LAFAN1_G1_MANIFEST, MotionLibrary};
pub use randomization::{Randomization, sensor_noise};
pub use task::{Mode, Observation, State, TERM_NAMES, Terms, TrackingTask};

#[cfg(test)]
mod fixture;
#[cfg(test)]
mod tests;
