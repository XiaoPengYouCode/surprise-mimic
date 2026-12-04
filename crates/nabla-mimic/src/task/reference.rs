use super::TrackingTask;
use anyhow::{Result, ensure};
use candle_core::{DType, Device, Tensor};

/// Row-wise frame and episode counters stored either on the host or as device U32 tensors.
pub trait ReferenceBatch: sealed::Ops + Clone {}
impl ReferenceBatch for Vec<u32> {}
impl ReferenceBatch for Tensor {}

pub(super) struct Tables {
    next: Tensor,
    previous_base: Tensor,
    lookahead: Tensor,
    end: Tensor,
    one: Tensor,
}

impl Tables {
    fn new(last: &[u32], device: &Device) -> Result<Self> {
        let count = last.len();
        let mut next = Vec::with_capacity(count);
        let mut previous_base = Vec::with_capacity(count);
        let mut lookahead = Vec::with_capacity(count * 10);
        let mut end = Vec::with_capacity(count);
        for (row, &clip_end) in last.iter().enumerate() {
            let frame = u32::try_from(row)?;
            next.push(frame.saturating_add(1).min(clip_end));
            let previous = row.saturating_sub(1);
            previous_base.push(next[previous]);
            lookahead.extend((0..10).map(|offset| frame.saturating_add(offset).min(clip_end)));
            end.push(u8::from(frame >= clip_end));
        }
        Ok(Self {
            next: Tensor::from_vec(next, count, device)?,
            previous_base: Tensor::from_vec(previous_base, count, device)?,
            lookahead: Tensor::from_vec(lookahead, (count, 10), device)?,
            end: Tensor::from_vec(end, count, device)?,
            one: Tensor::ones(1, DType::U32, device)?,
        })
    }
}

impl TrackingTask {
    fn tables(&self) -> Result<&Tables> {
        if let Some(tables) = self.tables.get() {
            return Ok(tables);
        }
        let tables = Tables::new(&self.library.last, &self.device)?;
        Ok(self.tables.get_or_init(|| tables))
    }
}

mod sealed {
    use super::*;

    pub trait Ops: Sized {
        fn indices(&self, task: &TrackingTask) -> Result<Tensor>;
        fn next_frame(&self, task: &TrackingTask) -> Result<Self>;
        fn previous_base_indices(&self, task: &TrackingTask) -> Result<Tensor>;
        fn lookahead_indices(&self, task: &TrackingTask) -> Result<Tensor>;
        fn at_clip_end(&self, task: &TrackingTask) -> Result<Tensor>;
        fn increment_age(&self, task: &TrackingTask) -> Result<Self>;
        fn fresh(&self, task: &TrackingTask) -> Result<Tensor>;
    }

    impl Ops for Vec<u32> {
        fn indices(&self, task: &TrackingTask) -> Result<Tensor> {
            task.ids(self)
        }
        fn next_frame(&self, task: &TrackingTask) -> Result<Self> {
            task.next(self)
        }
        fn previous_base_indices(&self, task: &TrackingTask) -> Result<Tensor> {
            let previous: Vec<_> = self.iter().map(|f| f.saturating_sub(1)).collect();
            task.ids(&task.next(&previous)?)
        }
        fn lookahead_indices(&self, task: &TrackingTask) -> Result<Tensor> {
            let mut ids = Vec::with_capacity(self.len() * 10);
            for &f in self {
                let end = task.library.clip_end(f)?;
                ids.extend((0..10).map(|k| (f + k).min(end)));
            }
            task.ids(&ids)
        }
        fn at_clip_end(&self, task: &TrackingTask) -> Result<Tensor> {
            let flags = self
                .iter()
                .map(|&f| Ok(u8::from(f >= task.library.clip_end(f)?)))
                .collect::<Result<Vec<_>>>()?;
            Ok(Tensor::from_vec(flags, self.len(), &task.device)?)
        }
        fn increment_age(&self, _: &TrackingTask) -> Result<Self> {
            Ok(self.iter().map(|t| t + 1).collect())
        }
        fn fresh(&self, task: &TrackingTask) -> Result<Tensor> {
            let flags = self.iter().map(|&t| u8::from(t == 0)).collect();
            Ok(Tensor::from_vec(flags, (self.len(), 1), &task.device)?)
        }
    }

    impl Ops for Tensor {
        fn indices(&self, task: &TrackingTask) -> Result<Tensor> {
            ensure!(
                self.rank() == 1
                    && self.dtype() == DType::U32
                    && self.device().same_device(&task.device),
                "expected device U32 reference indices [worlds]"
            );
            Ok(self.contiguous()?)
        }
        fn next_frame(&self, task: &TrackingTask) -> Result<Self> {
            Ok(task.tables()?.next.index_select(&self.indices(task)?, 0)?)
        }
        fn previous_base_indices(&self, task: &TrackingTask) -> Result<Tensor> {
            Ok(task
                .tables()?
                .previous_base
                .index_select(&self.indices(task)?, 0)?)
        }
        fn lookahead_indices(&self, task: &TrackingTask) -> Result<Tensor> {
            Ok(task
                .tables()?
                .lookahead
                .index_select(&self.indices(task)?, 0)?
                .flatten_all()?)
        }
        fn at_clip_end(&self, task: &TrackingTask) -> Result<Tensor> {
            Ok(task.tables()?.end.index_select(&self.indices(task)?, 0)?)
        }
        fn increment_age(&self, task: &TrackingTask) -> Result<Self> {
            Ok(self.indices(task)?.broadcast_add(&task.tables()?.one)?)
        }
        fn fresh(&self, task: &TrackingTask) -> Result<Tensor> {
            Ok(self.indices(task)?.eq(0u32)?.unsqueeze(1)?)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_table_respects_both_clip_boundaries() -> Result<()> {
        let tables = Tables::new(&[2, 2, 2, 5, 5, 5], &Device::Cpu)?;
        assert_eq!(tables.next.to_vec1::<u32>()?, [1, 2, 2, 4, 5, 5]);
        assert_eq!(tables.previous_base.to_vec1::<u32>()?, [1, 1, 2, 2, 4, 5]);
        assert_eq!(tables.end.to_vec1::<u8>()?, [0, 0, 1, 0, 0, 1]);
        let ahead = tables.lookahead.to_vec2::<u32>()?;
        assert_eq!(ahead[2], [2; 10]);
        assert_eq!(ahead[3], [3, 4, 5, 5, 5, 5, 5, 5, 5, 5]);
        Ok(())
    }
}
