use crate::Result;
use crate::tracking::npz::load_npz_motion;
use burn::tensor::{Device, Tensor, TensorData};
use nalgebra::{UnitQuaternion, Vector3};
use std::{fs, path::Path};
use surprise_lab::assets::{
    Model,
    model::{quat, wxyz},
};

#[derive(Debug, Clone)]
pub struct Clip {
    pub name: String,
    pub start: u32,
    pub frames: u32,
}

pub struct MotionLibrary {
    pub clips: Vec<Clip>,
    pub frames: u32,
    pub qpos: Tensor<2>,
    pub qvel: Tensor<2>,
    pub bodies: Tensor<3>,
    pub goal: Tensor<2>,
    pub(crate) last: Vec<u32>,
}

impl MotionLibrary {
    /// Reads all preprocessed 50 Hz `wxyz` `.npz` motion clips for an arbitrary [`Model`].
    ///
    /// Each `.npz` must contain a 2D C-contiguous `qpos` array (`[T, model.qpos()]`, `T >= 2`) in
    /// MuJoCo `wxyz` quaternion order (`[px, py, pz, qw, qx, qy, qz, j_0, ..., j_{nj-1}]`) at
    /// 50 Hz (`dt = 0.02s`). Optional `fps` / `dt` entries are validated to be 50 Hz.
    ///
    /// Discovers `.npz` files directly under `directory` (clip name `stem`) and recursively inside
    /// subdirectories (clip name `subdir/stem`), enabling natural group-based dataset layouts such
    /// as `lafan1/`, `omnixtreme/`, and `stand_balance/`.
    pub fn load_for_model(directory: &Path, model: &Model, device: &Device) -> Result<Self> {
        let names = read_npz_relative_names(directory)?;
        if names.is_empty() {
            return Err(crate::Error::Invalid(format!(
                "no 50 Hz .npz motion clips found in {} (convert legacy 30 Hz CSVs offline with tools/convert_csv_to_npz.py)",
                directory.display()
            )));
        }
        Self::load_clips(directory, &names, model, device)
    }

    /// Constructs a motion library directly from already-preprocessed 50 Hz poses
    /// (in MuJoCo `wxyz` quaternion order `[px, py, pz, qw, qx, qy, qz, joints...]`).
    pub fn from_poses(
        clips_input: &[(&str, Vec<Vec<f64>>)],
        model: &Model,
        device: &Device,
    ) -> Result<Self> {
        if clips_input.is_empty() {
            return Err(crate::Error::Invalid(
                "motion library needs at least one clip".into(),
            ));
        }
        let mut clips = Vec::new();
        let mut last = Vec::new();
        let mut qs = Vec::new();
        let mut vs = Vec::new();
        let mut geom = Vec::new();
        let mut goals = Vec::new();

        for (name, q) in clips_input {
            if q.len() < 2 {
                return Err(crate::Error::Invalid(format!(
                    "clip {name} needs at least two frames"
                )));
            }
            for frame in q {
                if frame.len() != model.qpos() {
                    return Err(crate::Error::Invalid(format!(
                        "clip {name} frame width {} does not match model qpos {}",
                        frame.len(),
                        model.qpos()
                    )));
                }
            }
            append_clip(
                name, q, model, &mut clips, &mut last, &mut qs, &mut vs, &mut geom, &mut goals,
            )?;
        }

        let f = last.len();
        Ok(Self {
            clips,
            frames: u32::try_from(f)?,
            last,
            qpos: Tensor::from_data(TensorData::new(qs, [f, model.qpos()]), device),
            qvel: Tensor::from_data(TensorData::new(vs, [f, model.qvel()]), device),
            bodies: Tensor::from_data(TensorData::new(geom, [f, model.tracked.len(), 13]), device),
            goal: Tensor::from_data(TensorData::new(goals, [f, model.goal_channels()]), device),
        })
    }

    fn load_clips(
        directory: &Path,
        names: &[String],
        model: &Model,
        device: &Device,
    ) -> Result<Self> {
        let mut clips = Vec::new();
        let mut last = Vec::new();
        let mut qs = Vec::new();
        let mut vs = Vec::new();
        let mut geom = Vec::new();
        let mut goals = Vec::new();
        for name in names {
            let path = directory.join(name);
            let bytes = fs::read(&path).map_err(|source| crate::Error::MotionFile {
                path: path.clone(),
                source: Box::new(source),
            })?;
            let q = load_npz_motion(&bytes, model.qpos()).map_err(|source| {
                crate::Error::MotionFile {
                    path,
                    source: Box::new(source),
                }
            })?;
            append_clip(
                name.trim_end_matches(".npz"),
                &q,
                model,
                &mut clips,
                &mut last,
                &mut qs,
                &mut vs,
                &mut geom,
                &mut goals,
            )?;
        }
        let f = last.len();
        Ok(Self {
            clips,
            frames: u32::try_from(f)?,
            last,
            qpos: Tensor::from_data(TensorData::new(qs, [f, model.qpos()]), device),
            qvel: Tensor::from_data(TensorData::new(vs, [f, model.qvel()]), device),
            bodies: Tensor::from_data(TensorData::new(geom, [f, model.tracked.len(), 13]), device),
            goal: Tensor::from_data(TensorData::new(goals, [f, model.goal_channels()]), device),
        })
    }

    pub(crate) fn into_device(self, device: &Device) -> Self {
        Self {
            qpos: self.qpos.to_device(device),
            qvel: self.qvel.to_device(device),
            bodies: self.bodies.to_device(device),
            goal: self.goal.to_device(device),
            ..self
        }
    }

    pub fn valid_frames(&self) -> Vec<bool> {
        self.last
            .iter()
            .enumerate()
            .map(|(i, &end)| i < end as usize)
            .collect()
    }

    pub fn clip_end(&self, frame: u32) -> Result<u32> {
        self.last
            .get(frame as usize)
            .copied()
            .ok_or_else(|| crate::Error::Invalid("reference frame outside motion library".into()))
    }
}

fn read_npz_relative_names(root: &Path) -> Result<Vec<String>> {
    let mut names = Vec::new();
    collect_npz_recursive(root, "", &mut names)?;
    names.sort();
    Ok(names)
}

fn collect_npz_recursive(dir: &Path, prefix: &str, out: &mut Vec<String>) -> Result<()> {
    for item in fs::read_dir(dir).map_err(|source| crate::Error::MotionFile {
        path: dir.to_owned(),
        source: Box::new(source),
    })? {
        let entry = item?;
        let path = entry.path();
        let file_name = entry.file_name();
        let Some(name_str) = file_name.to_str() else {
            return Err(crate::Error::Invalid("invalid clip name".into()));
        };
        if name_str.starts_with('.') {
            continue;
        }
        let rel = if prefix.is_empty() {
            name_str.to_owned()
        } else {
            format!("{prefix}/{name_str}")
        };
        if path.is_dir() {
            collect_npz_recursive(&path, &rel, out)?;
        } else if path.extension().is_some_and(|v| v == "npz") {
            out.push(rel);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn append_clip(
    name: &str,
    q: &[Vec<f64>],
    model: &Model,
    clips: &mut Vec<Clip>,
    last: &mut Vec<u32>,
    qs: &mut Vec<f32>,
    vs: &mut Vec<f32>,
    geom: &mut Vec<f32>,
    goals: &mut Vec<f32>,
) -> Result<()> {
    let start = u32::try_from(last.len())?;
    let frames = u32::try_from(q.len())?;
    last.resize(last.len() + q.len(), start + frames - 1);
    clips.push(Clip {
        name: name.into(),
        start,
        frames,
    });
    let nj = model.joints();
    for (i, p) in q.iter().enumerate() {
        let v = velocity(q, i, model.qvel());
        qs.extend(p.iter().map(|&x| x as f32));
        vs.extend(v.iter().map(|&x| x as f32));
        let bodies = model.bodies(p, &v);
        for &id in &model.tracked {
            geom.extend(bodies[id].components().map(|x| x as f32));
        }
        let orientation = quat(&p[3..7]);
        let g = orientation.inverse_transform_vector(&-Vector3::z());
        let [w, x, y, z] = wxyz(orientation);
        let yaw = (2. * (w * z + x * y)).atan2(1. - 2. * (y * y + z * z));
        let heading = UnitQuaternion::from_axis_angle(&Vector3::z_axis(), -yaw)
            * Vector3::from_column_slice(&v[..3]);
        goals.extend((0..nj).map(|j| {
            if model.velocity_joints.get(j).copied().unwrap_or(false) {
                0.0f32
            } else {
                (p[7 + j] - model.offset[j]) as f32
            }
        }));
        goals.extend(v[6..6 + nj].iter().map(|x| (x * 0.2) as f32));
        goals.extend(g.iter().map(|&x| x as f32));
        goals.extend(v[3..6].iter().map(|x| (x * 0.5) as f32));
        goals.extend(heading.iter().map(|&x| x as f32));
        goals.push(p[2] as f32);
    }
    Ok(())
}

fn velocity(poses: &[Vec<f64>], i: usize, nv: usize) -> Vec<f64> {
    let lo = i.saturating_sub(1);
    let hi = (i + 1).min(poses.len() - 1);
    let dt = (hi - lo) as f64 * 0.02;
    let (a, b) = (&poses[lo], &poses[hi]);
    let mut v = vec![0.; nv];
    for k in 0..3 {
        v[k] = (b[k] - a[k]) / dt;
    }
    let delta = quat(&a[3..7]).inverse() * quat(&b[3..7]);
    v[3..6].copy_from_slice((delta.scaled_axis() / dt).as_slice());
    for k in 6..nv {
        v[k] = (b[k + 1] - a[k + 1]) / dt;
    }
    v
}
