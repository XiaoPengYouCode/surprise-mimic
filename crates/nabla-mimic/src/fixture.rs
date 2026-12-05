use crate::{
    Clip, MotionLibrary,
    model::{self, Model},
};
use anyhow::Result;
use burn::tensor::{Device, Tensor, TensorData};

/// Synthetic motion library covering every tracked body and observation channel.
pub(crate) fn fixture(d: &Device) -> Result<MotionLibrary> {
    let n = 16usize;
    let model = Model::new()?;
    let mut qs = vec![];
    let mut vs = vec![];
    let mut bs = vec![];
    let mut feature = vec![];
    for i in 0..n {
        let mut q = [0.; 36];
        q[0] = i as f64 / 200.;
        q[2] = 0.8;
        q[3] = 1.;
        for j in 0..29 {
            q[j + 7] = model.offset[j] + 0.05 * (i as f64 * 0.1 + j as f64).sin();
        }
        let v = std::array::from_fn(|j| (j as f64 * 0.25 + i as f64 * 0.15).sin() * 0.04);
        qs.extend(q.map(|x| x as f32));
        vs.extend(v.map(|x| x as f32));
        let bodies = model.bodies(&q, &v);
        for &j in &model.tracked {
            let b = bodies[j];
            bs.extend(
                b.p.to_array()
                    .into_iter()
                    .chain(model::wxyz(b.q))
                    .chain(b.v.to_array())
                    .chain(b.w.to_array())
                    .map(|x| x as f32),
            );
        }
        feature.extend((0..68).map(|channel| i as f32 + channel as f32 / 128.));
    }
    Ok(MotionLibrary {
        clips: vec![Clip {
            name: "fixture".into(),
            start: 0,
            frames: n as u32,
        }],
        frames: n as u32,
        last: vec![n as u32 - 1; n],
        qpos: Tensor::from_data(TensorData::new(qs, [n, 36]), d),
        qvel: Tensor::from_data(TensorData::new(vs, [n, 35]), d),
        bodies: Tensor::from_data(TensorData::new(bs, [n, 14, 13]), d),
        goal: Tensor::from_data(TensorData::new(feature, [n, 68]), d),
    })
}
