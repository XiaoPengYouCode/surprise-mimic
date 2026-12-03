use anyhow::{Context, Result, ensure};
use candle_core::{Device, Tensor};
use mimic_learn::{Goals, goal_indices};
use mimic_nexus::motion::{self, Frame};
use rand::Rng;
use std::{fs, path::Path};

pub struct Clip {
    pub name: String,
    pub start: usize,
    pub end: usize,
}
pub struct Corpus {
    pub clips: Vec<Clip>,
    pub frames: Vec<Frame>,
    last: Vec<usize>,
    full: Tensor,
}
impl Corpus {
    pub fn load(dir: &Path, device: &Device) -> Result<Self> {
        let mut files: Vec<_> = fs::read_dir(dir)?
            .map(|entry| entry.map(|e| e.path()))
            .collect::<std::io::Result<_>>()?;
        files.retain(|p| p.extension().is_some_and(|x| x == "csv"));
        files.sort();
        ensure!(
            files.len() == 40,
            "G1 LAFAN1 requires 40 clips, found {}",
            files.len()
        );
        Self::from_files(files, device)
    }
    pub(crate) fn from_files(files: Vec<std::path::PathBuf>, device: &Device) -> Result<Self> {
        let mut clips = Vec::new();
        let mut frames = Vec::new();
        let mut last = Vec::new();
        let mut values = Vec::new();
        for path in files {
            let clip = motion::load(&path)?;
            ensure!(clip.len() >= 2, "short motion {}", path.display());
            let start = frames.len();
            let end = start + clip.len();
            for f in &clip {
                values.extend(f.xyz);
                values.extend([f.xyzw[3], f.xyzw[0], f.xyzw[1], f.xyzw[2]]);
                values.extend(f.q);
                values.extend(f.linear);
                values.extend(f.angular);
                values.extend(f.dq);
            }
            last.resize(end, end - 1);
            frames.extend(clip);
            clips.push(Clip {
                name: path
                    .file_stem()
                    .and_then(|v| v.to_str())
                    .context("invalid clip name")?
                    .to_owned(),
                start,
                end,
            });
        }
        let full = Tensor::from_vec(values, (frames.len(), 71), device)?;
        Ok(Self {
            clips,
            frames,
            last,
            full,
        })
    }
    pub fn last(&self, i: usize) -> usize {
        self.last[i]
    }
    pub fn advance(&self, i: usize) -> usize {
        (i + 1).min(self.last[i])
    }
    fn gather(&self, ids: &[usize]) -> Result<Tensor> {
        let ids = ids
            .iter()
            .map(|&n| u32::try_from(n))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let count = ids.len();
        Ok(self
            .full
            .index_select(&Tensor::from_vec(ids, count, self.full.device())?, 0)?)
    }
    pub fn reference(&self, ids: &[usize]) -> Result<Tensor> {
        self.gather(ids)
    }
    pub fn windows(&self, ids: &[usize]) -> Result<Tensor> {
        let mut windows = Vec::with_capacity(ids.len() * 10);
        for &id in ids {
            windows.extend(goal_indices(id, self.last[id]));
        }
        Ok(self.gather(&windows)?.reshape((ids.len(), 10, 71))?)
    }
    pub fn goals(&self, ids: &[usize], pose: &Tensor) -> Result<Goals> {
        Self::window_goals(pose, &self.windows(ids)?)
    }
    pub fn window_goals(pose: &Tensor, f: &Tensor) -> Result<Goals> {
        let joints = Tensor::cat(&[f.narrow(2, 7, 29)?, f.narrow(2, 42, 29)?], 2)?;
        Goals::assemble(pose, &joints, &f.narrow(2, 0, 7)?)
    }
}
pub fn reset_frame(f: &Frame, limits: &[(f32, f32)], rng: &mut impl Rng, noise: bool) -> Frame {
    let mut frame = f.clone();
    if noise {
        let mut perturb = |width: f32| rng.random_range(-width..width);
        for (i, (position, velocity, angular)) in
            [(0.05, 0.5, 0.52), (0.05, 0.5, 0.52), (0.01, 0.2, 0.78)]
                .into_iter()
                .enumerate()
        {
            frame.xyz[i] += perturb(position);
            frame.linear[i] += perturb(velocity);
            frame.angular[i] += perturb(angular);
        }
        let (sr, cr) = (perturb(0.1) * 0.5).sin_cos();
        let (sp, cp) = (perturb(0.1) * 0.5).sin_cos();
        let (sy, cy) = (perturb(0.2) * 0.5).sin_cos();
        let (x, y, z, w) = (
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy,
        );
        let [a, b, c, d] = frame.xyzw;
        frame.xyzw = [
            w * a + x * d + y * c - z * b,
            w * b - x * c + y * d + z * a,
            w * c + x * b - y * a + z * d,
            w * d - x * a - y * b - z * c,
        ];
        for q in &mut frame.q {
            *q += perturb(0.1);
        }
    }
    for (q, &(lo, hi)) in frame.q.iter_mut().zip(limits) {
        *q = q.clamp(lo, hi);
    }
    frame
}
