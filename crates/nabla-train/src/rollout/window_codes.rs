use anyhow::{Context, Result, ensure};
use candle_core::Tensor;
use nabla_mimic::TrackingTask;
use nabla_po::Learner;

pub(super) struct WindowCodes {
    row_of_frame: Vec<Option<u32>>,
    codes: Tensor,
}

impl WindowCodes {
    pub(super) fn new(
        task: &TrackingTask,
        learner: &Learner,
        continuation: &[u32],
        reset: &[u32],
        horizon: usize,
    ) -> Result<Self> {
        ensure!(
            !continuation.is_empty() && continuation.len() == reset.len() && horizon > 0,
            "expected matching nonempty start and reset batches and a positive horizon"
        );
        let library = task.library();
        let last_offset = u32::try_from(horizon - 1)?;
        let mut row_of_frame = vec![None; usize::try_from(library.frames)?];
        let mut frames = Vec::new();
        for &start in continuation.iter().chain(reset) {
            let last = start
                .saturating_add(last_offset)
                .min(library.clip_end(start)?);
            for frame in start..=last {
                let row = &mut row_of_frame[frame as usize];
                if row.is_none() {
                    *row = Some(u32::try_from(frames.len())?);
                    frames.push(frame);
                }
            }
        }
        let mut chunks = Vec::new();
        for frames in frames.chunks(4096) {
            chunks.push(crate::scope(|| -> Result<_> {
                Ok(learner.encode(&task.static_actor_goal(frames)?)?.detach())
            })?);
        }
        let codes = Tensor::cat(&chunks, 0)?;
        Ok(Self {
            row_of_frame,
            codes,
        })
    }

    pub(super) fn select(&self, frames: &[u32]) -> Result<Tensor> {
        let rows = frames
            .iter()
            .map(|&frame| {
                self.row_of_frame
                    .get(frame as usize)
                    .copied()
                    .flatten()
                    .with_context(|| format!("frame {frame} outside the encoded window"))
            })
            .collect::<Result<Vec<_>>>()?;
        let ids = Tensor::from_vec(rows, frames.len(), self.codes.device())?;
        Ok(self.codes.index_select(&ids, 0)?)
    }
}
