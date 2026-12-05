use crate::model::{Model, quat, wxyz};
use anyhow::{Context, Result, ensure};
use burn::tensor::{Device, Tensor, TensorData};
use glam::{DQuat, DVec3};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs, path::Path};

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
pub const LAFAN1_G1_MANIFEST: &str = include_str!("../assets/lafan1_g1.sha256");

impl MotionLibrary {
    /// Verify the official clips, resample them, and upload their references to `device`.
    pub fn load(directory: &Path, device: &Device) -> Result<Self> {
        let manifest: BTreeMap<_, _> = LAFAN1_G1_MANIFEST
            .lines()
            .filter(|l| !l.starts_with('#'))
            .filter_map(|l| l.split_once("  ").map(|(s, n)| (n, s)))
            .collect();
        let mut names = Vec::new();
        for item in
            fs::read_dir(directory).with_context(|| format!("read {}", directory.display()))?
        {
            let path = item?.path();
            if path.extension().is_some_and(|v| v == "csv") {
                names.push(
                    path.file_name()
                        .and_then(|x| x.to_str())
                        .context("invalid clip name")?
                        .to_owned(),
                );
            }
        }
        names.sort();
        ensure!(
            names
                .iter()
                .map(String::as_str)
                .eq(manifest.keys().copied()),
            "expected the 40 official G1 LAFAN1 CSVs"
        );
        let model = Model::new()?;
        let mut clips = Vec::new();
        let mut last = Vec::new();
        let mut qs = Vec::new();
        let mut vs = Vec::new();
        let mut geom = Vec::new();
        let mut goals = Vec::new();
        for name in names {
            let data = fs::read(directory.join(&name))?;
            ensure!(
                format!("{:x}", Sha256::digest(&data)) == manifest[name.as_str()],
                "wrong G1 LAFAN1 SHA-256 for {name}"
            );
            let raw = parse(std::str::from_utf8(&data)?)?;
            let q = resample(&raw, &model)?;
            let start = u32::try_from(last.len())?;
            let frames = u32::try_from(q.len())?;
            last.resize(last.len() + q.len(), start + frames - 1);
            clips.push(Clip {
                name: name.trim_end_matches(".csv").into(),
                start,
                frames,
            });
            for (i, p) in q.iter().enumerate() {
                let v = velocity(&q, i);
                qs.extend(p.map(|x| x as f32));
                vs.extend(v.map(|x| x as f32));
                let bodies = model.bodies(p, &v);
                for &id in &model.tracked {
                    let b = bodies[id];
                    for x in
                        b.p.to_array()
                            .into_iter()
                            .chain(wxyz(b.q))
                            .chain(b.v.to_array())
                            .chain(b.w.to_array())
                    {
                        geom.push(x as f32)
                    }
                }
                let orientation = quat(&p[3..]);
                let g = orientation.conjugate() * DVec3::NEG_Z;
                let yaw = (2. * (orientation.w * orientation.z + orientation.x * orientation.y))
                    .atan2(1. - 2. * (orientation.y.powi(2) + orientation.z.powi(2)));
                let heading = DQuat::from_rotation_z(-yaw) * DVec3::from_slice(&v);
                goals.extend((0..29).map(|j| (p[7 + j] - model.offset[j]) as f32));
                goals.extend(v[6..].iter().map(|x| (x * 0.2) as f32));
                goals.extend(g.to_array().map(|x| x as f32));
                goals.extend(v[3..6].iter().map(|x| (x * 0.5) as f32));
                goals.extend(heading.to_array().map(|x| x as f32));
                goals.push(p[2] as f32);
            }
        }
        let f = last.len();
        Ok(Self {
            clips,
            frames: u32::try_from(f)?,
            last,
            qpos: Tensor::from_data(TensorData::new(qs, [f, 36]), device),
            qvel: Tensor::from_data(TensorData::new(vs, [f, 35]), device),
            bodies: Tensor::from_data(TensorData::new(geom, [f, 14, 13]), device),
            goal: Tensor::from_data(TensorData::new(goals, [f, 68]), device),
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
            .context("reference frame outside G1 LAFAN1 library")
    }
}
fn parse(csv: &str) -> Result<Vec<[f64; 36]>> {
    csv.lines()
        .filter(|s| !s.trim().is_empty())
        .enumerate()
        .map(|(i, line)| {
            let mut row = [0.; 36];
            let mut values = line.split(',');
            for v in &mut row {
                *v = values
                    .next()
                    .context("missing CSV column")?
                    .trim()
                    .parse::<f64>()
                    .with_context(|| format!("CSV row {}", i + 1))?;
            }
            ensure!(
                values.next().is_none() && row.iter().all(|v| v.is_finite()),
                "invalid CSV row {}",
                i + 1
            );
            Ok(row)
        })
        .collect()
}
fn resample(raw: &[[f64; 36]], m: &Model) -> Result<Vec<[f64; 36]>> {
    ensure!(raw.len() >= 2, "clip needs two source frames");
    let n = (((raw.len() - 1) as f64 / 30.) / 0.02).ceil() as usize;
    let mut frames = Vec::with_capacity(n);
    let mut lows = Vec::with_capacity(n);
    for i in 0..n {
        let x = (i as f64 * 0.02) * 30.;
        let t = (x.floor() as usize).min(raw.len() - 2);
        let w = x - t as f64;
        let (a, b) = (&raw[t], &raw[t + 1]);
        let mut q = std::array::from_fn(|j| a[j] * (1. - w) + b[j] * w);
        let qa = DQuat::from_xyzw(a[3], a[4], a[5], a[6]);
        let mut qb = DQuat::from_xyzw(b[3], b[4], b[5], b[6]);
        let dot = qa.dot(qb);
        if dot < 0. {
            qb = -qb
        };
        let theta = dot.abs().clamp(-1., 1.).acos();
        let r = if theta < 1e-6 {
            qa * (1. - w) + qb * w
        } else {
            (qa * ((1. - w) * theta).sin() + qb * (w * theta).sin()) / theta.sin()
        };
        q[3..7].copy_from_slice(&wxyz(r.normalize()));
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
fn velocity(poses: &[[f64; 36]], i: usize) -> [f64; 35] {
    let lo = i.saturating_sub(1);
    let hi = (i + 1).min(poses.len() - 1);
    let dt = (hi - lo) as f64 * 0.02;
    let (a, b) = (&poses[lo], &poses[hi]);
    let mut v = [0.; 35];
    for i in 0..3 {
        v[i] = (b[i] - a[i]) / dt;
    }
    let mut delta = quat(&a[3..]).conjugate() * quat(&b[3..]);
    if delta.w < 0. {
        delta = -delta
    }
    let xyz = DVec3::new(delta.x, delta.y, delta.z);
    let sin = xyz.length();
    let factor = if sin > 1e-15 {
        2. * sin.atan2(delta.w) / sin
    } else {
        2.
    };
    v[3..6].copy_from_slice(&(xyz * (factor / dt)).to_array());
    for i in 6..35 {
        v[i] = (b[i + 1] - a[i + 1]) / dt;
    }
    v
}
