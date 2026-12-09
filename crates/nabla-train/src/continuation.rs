//! State needed to continue training from a Burnpack.
use crate::training::Dimensions;
use crate::{Error, Result, sampler::Sampler};
use burn::tensor::Device;
use nabla_po::{Checkpoint, Learner, PolicySpec, RobotMetadata};
use std::path::Path;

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

    pub fn restore_for_robot(
        path: &Path,
        expected_spec: PolicySpec,
        expected_meta: Option<&RobotMetadata>,
        device: &Device,
    ) -> Result<Self> {
        Self::from_checkpoint_for_robot(
            &Checkpoint::open(path)?,
            expected_spec,
            expected_meta,
            device,
        )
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

    pub fn from_checkpoint_for_robot(
        checkpoint: &Checkpoint,
        expected_spec: PolicySpec,
        expected_meta: Option<&RobotMetadata>,
        device: &Device,
    ) -> Result<Self> {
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
            learner: Learner::from_checkpoint_for_robot(
                checkpoint,
                expected_spec,
                expected_meta,
                device,
            )?,
        })
    }
}
