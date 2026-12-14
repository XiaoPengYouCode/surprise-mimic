use crate::Result;
use crate::model::{Model, quat, wxyz};
use burn::tensor::{Device, Tensor, TensorData};
use nalgebra::{Quaternion, UnitQuaternion, Vector3};
use std::{fs, path::Path};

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
pub const LAFAN1_G1_MANIFEST: &str = include_str!("../assets/lafan1_g1.txt");

impl MotionLibrary {
    /// Read the 40 official G1 LAFAN1 motion clips, resample them, and upload to `device`.
    pub fn load(directory: &Path, device: &Device) -> Result<Self> {
        let names = read_csv_names(directory)?;
        if names
            .iter()
            .map(String::as_str)
            .ne(LAFAN1_G1_MANIFEST.lines())
        {
            return Err(crate::Error::Invalid(
                "expected the 40 official G1 LAFAN1 CSVs".into(),
            ));
        }
        let model = Model::new()?;
        Self::load_clips(directory, &names, &model, device)
    }

    /// Read all `.csv` motion clips for an arbitrary [`Model`] (each row has
    /// `model.qpos()` columns in `[px, py, pz, qx, qy, qz, qw, j_0, ..., j_{nj-1}]`
    /// order at 30 Hz, resampled to 50 Hz).
    pub fn load_for_model(directory: &Path, model: &Model, device: &Device) -> Result<Self> {
        let names = read_csv_names(directory)?;
        if names.is_empty() {
            return Err(crate::Error::Invalid(format!(
                "no CSV motion clips found in {}",
                directory.display()
            )));
        }
        Self::load_clips(directory, &names, model, device)
    }

    /// Construct a motion library directly from already-resampled 50 Hz poses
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
            let data = fs::read_to_string(&path).map_err(|source| crate::Error::MotionFile {
                path: path.clone(),
                source: Box::new(source),
            })?;
            let q = parse(&data, model.qpos())
                .and_then(|raw| resample(&raw, model))
                .map_err(|source| crate::Error::MotionFile {
                    path,
                    source: Box::new(source),
                })?;
            append_clip(
                name.trim_end_matches(".csv"),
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

fn read_csv_names(directory: &Path) -> Result<Vec<String>> {
    let mut names = Vec::new();
    for item in fs::read_dir(directory).map_err(|source| crate::Error::MotionFile {
        path: directory.to_owned(),
        source: Box::new(source),
    })? {
        let path = item?.path();
        if path.extension().is_some_and(|v| v == "csv") {
            names.push(
                path.file_name()
                    .and_then(|x| x.to_str())
                    .ok_or_else(|| crate::Error::Invalid("invalid clip name".into()))?
                    .to_owned(),
            );
        }
    }
    names.sort();
    Ok(names)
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

fn parse(csv: &str, width: usize) -> Result<Vec<Vec<f64>>> {
    csv.lines()
        .filter(|s| !s.trim().is_empty())
        .enumerate()
        .map(|(i, line)| {
            let mut row = Vec::with_capacity(width);
            let mut values = line.split(',');
            for _ in 0..width {
                let v = values
                    .next()
                    .ok_or_else(|| crate::Error::Invalid("missing CSV column".into()))?
                    .trim()
                    .parse::<f64>()
                    .map_err(|source| crate::Error::CsvNumber { row: i + 1, source })?;
                row.push(v);
            }
            if values.next().is_some() || row.iter().any(|v| !v.is_finite()) {
                return Err(crate::Error::Invalid(format!("invalid CSV row {}", i + 1)));
            }
            Ok(row)
        })
        .collect()
}

fn resample(raw: &[Vec<f64>], m: &Model) -> Result<Vec<Vec<f64>>> {
    if raw.len() < 2 {
        return Err(crate::Error::Invalid("clip needs two source frames".into()));
    }
    let width = m.qpos();
    let n = (((raw.len() - 1) as f64 / 30.) / 0.02).ceil() as usize;
    let mut frames = Vec::with_capacity(n);
    let mut lows = Vec::with_capacity(n);
    for i in 0..n {
        let x = (i as f64 * 0.02) * 30.;
        let t = (x.floor() as usize).min(raw.len() - 2);
        let w = x - t as f64;
        let (a, b) = (&raw[t], &raw[t + 1]);
        let mut q: Vec<f64> = (0..width).map(|j| a[j] * (1. - w) + b[j] * w).collect();
        let qa = Quaternion::new(a[6], a[3], a[4], a[5]);
        let mut qb = Quaternion::new(b[6], b[3], b[4], b[5]);
        let dot = qa.coords.dot(&qb.coords);
        if dot < 0. {
            qb = -qb
        };
        let theta = dot.abs().clamp(-1., 1.).acos();
        let r = if theta < 1e-6 {
            qa * (1. - w) + qb * w
        } else {
            (qa * ((1. - w) * theta).sin() + qb * (w * theta).sin()) / theta.sin()
        };
        q[3..7].copy_from_slice(&wxyz(UnitQuaternion::new_normalize(r)));
        lows.push(m.foot_min(&q));
        frames.push(q);
    }
    lows.sort_unstable_by(f64::total_cmp);
    let rank = (lows.len() - 1) as f64 * 0.05;
    let l = rank.floor() as usize;
    let h = rank.ceil() as usize;
    let floor = lows[l] + (lows[h] - lows[l]) * (rank - l as f64);
    for q in &mut frames {
        q[2] -= floor
    }
    Ok(frames)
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
