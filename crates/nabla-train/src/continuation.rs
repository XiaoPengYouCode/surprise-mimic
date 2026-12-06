//! State needed to continue training from a Burnpack.
use crate::training::Dimensions;
use crate::{Error, Result, checkpoint::publish, sampler::Sampler};
use burn::tensor::Device;
use nabla_po::{Checkpoint, Learner};
use std::path::Path;

const FILE_NAME: &str = "training.bpk";

pub(crate) struct TrainingRun {
    pub learner: Learner,
    pub sampler: Sampler,
    pub dimensions: Dimensions,
    pub seconds: f64,
}

impl TrainingRun {
    pub fn checkpoint(&self) -> Checkpoint {
        self.learner
            .checkpoint(self.sampler.checkpoint_tensors())
            .with_scalar("training_seconds", self.seconds.into())
            .with_scalar("worlds", self.dimensions.worlds.into())
            .with_scalar("horizon", self.dimensions.horizon.into())
            .with_scalar("regression_rows", self.dimensions.regression_rows.into())
    }

    pub fn save(&self, out: &Path) -> Result<()> {
        publish(
            out,
            usize::try_from(self.learner.iteration())?,
            |stage, name| {
                self.checkpoint()
                    .into_writer()
                    .write_to_file(stage.join(FILE_NAME))?;
                self.learner
                    .save_policy_at(stage.join(name), self.seconds)?;
                nabla_po::export_tracking_policy(stage.join(name), stage.join("deployment"))?;
                Ok(())
            },
        )
    }

    pub fn restore(path: &Path, device: &Device) -> Result<Self> {
        let file = if path.is_dir() {
            path.join(FILE_NAME)
        } else {
            path.to_owned()
        };
        Self::from_checkpoint(&Checkpoint::open(file)?, device)
    }

    pub fn from_checkpoint(checkpoint: &Checkpoint, device: &Device) -> Result<Self> {
        let seconds: f64 = checkpoint.scalar("training_seconds")?;
        if !seconds.is_finite() || seconds < 0. {
            return Err(Error::Checkpoint(
                "invalid cumulative training seconds".into(),
            ));
        }
        Ok(Self {
            dimensions: Dimensions {
                worlds: checkpoint.scalar("worlds")?,
                horizon: checkpoint.scalar("horizon")?,
                regression_rows: checkpoint.scalar("regression_rows")?,
            },
            seconds,
            sampler: Sampler::from_tensors(&checkpoint.tensors)?,
            learner: Learner::from_checkpoint(checkpoint, device)?,
        })
    }
}
