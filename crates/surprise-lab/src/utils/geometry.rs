use crate::Result;
use crate::assets::Model;
use burn::tensor::{Device, Int, Tensor, TensorData};

pub fn part<const D: usize>(x: &Tensor<D>, start: usize, count: usize) -> Tensor<D> {
    x.clone().slice_dim(D - 1, start..start + count)
}

pub fn cat<const D: usize>(tensors: Vec<Tensor<D>>) -> Tensor<D> {
    Tensor::cat(tensors, D - 1)
}

pub fn conjugate<const D: usize>(q: &Tensor<D>) -> Tensor<D> {
    cat(vec![part(q, 0, 1), -part(q, 1, 3)])
}

pub fn cross<const D: usize>(a: &Tensor<D>, b: &Tensor<D>) -> Tensor<D> {
    let (ax, ay, az) = (part(a, 0, 1), part(a, 1, 1), part(a, 2, 1));
    let (bx, by, bz) = (part(b, 0, 1), part(b, 1, 1), part(b, 2, 1));
    cat(vec![
        ay.clone() * bz.clone() - az.clone() * by.clone(),
        az * bx.clone() - ax.clone() * bz,
        ax * by - ay * bx,
    ])
}

pub fn multiply<const D: usize>(a: &Tensor<D>, b: &Tensor<D>) -> Tensor<D> {
    let (w, v) = (part(a, 0, 1), part(a, 1, 3));
    let (z, u) = (part(b, 0, 1), part(b, 1, 3));
    cat(vec![
        w.clone() * z.clone() - (v.clone() * u.clone()).sum_dim(D - 1),
        w * u.clone() + z * v.clone() + cross(&v, &u),
    ])
}

pub fn rotate<const D: usize>(q: &Tensor<D>, x: &Tensor<D>) -> Tensor<D> {
    let u = part(q, 1, 3);
    let t = cross(&u, x) * 2.;
    x.clone() + part(q, 0, 1) * t.clone() + cross(&u, &t)
}

fn vector<const D: usize, const N: usize>(v: [f32; N], device: &Device) -> Tensor<D> {
    let mut dims = [1; D];
    dims[D - 1] = N;
    Tensor::from_data(TensorData::new(v.to_vec(), dims), device)
}

pub fn gravity<const D: usize>(q: &Tensor<D>) -> Tensor<D> {
    let (w, x, y, z) = (part(q, 0, 1), part(q, 1, 1), part(q, 2, 1), part(q, 3, 1));
    cat(vec![
        (w.clone() * y.clone() - x.clone() * z.clone()) * 2.,
        (w * x.clone() + y.clone() * z) * -2.,
        (x.square() + y.square()).mul_scalar(2.).add_scalar(-1.),
    ])
}

/// Z-component of projected gravity `R(q)^T [0, 0, -1]`, equal to `2(x^2 + y^2) - 1`.
pub fn gravity_z<const D: usize>(q: &Tensor<D>) -> Tensor<D> {
    let (x, y) = (part(q, 1, 1), part(q, 2, 1));
    (x.square() + y.square()).mul_scalar(2.).add_scalar(-1.)
}

pub fn columns<const D: usize>(q: &Tensor<D>) -> Tensor<D> {
    let (w, x, y, z) = (part(q, 0, 1), part(q, 1, 1), part(q, 2, 1), part(q, 3, 1));
    let xx = x.clone().square();
    let yy = y.clone().square();
    let zz = z.clone().square();
    let xy = x.clone() * y.clone();
    let xz = x.clone() * z.clone();
    let yz = y.clone() * z.clone();
    let wx = w.clone() * x;
    let wy = w.clone() * y;
    let wz = w * z;
    cat(vec![
        (yy + zz.clone()).mul_scalar(-2.).add_scalar(1.),
        (xy.clone() + wz.clone()) * 2.,
        (xz - wy) * 2.,
        (xy - wz) * 2.,
        (xx + zz).mul_scalar(-2.).add_scalar(1.),
        (yz + wx) * 2.,
    ])
}

pub fn yaw<const D: usize>(q: &Tensor<D>) -> Tensor<D> {
    let (w, x, y, z) = (part(q, 0, 1), part(q, 1, 1), part(q, 2, 1), part(q, 3, 1));
    let a = (w * z.clone() + x * y.clone()) * 2.;
    let b = (y.square() + z.square()).mul_scalar(-2.).add_scalar(1.);
    let n = (a.clone().square() + b.clone().square())
        .clamp_min(1e-40)
        .sqrt();
    let positive = b.clone().greater_equal_elem(0.);
    let real = a
        .clone()
        .mask_where(positive.clone(), n.clone() + b.clone());
    let imag = (n - b).mask_where(positive, a);
    let norm = (real.clone().square() + imag.clone().square())
        .clamp_min(1e-40)
        .sqrt();
    let zero = real.zeros_like();
    cat(vec![real / norm.clone(), zero.clone(), zero, imag / norm])
}

pub fn angle_squared<const D: usize>(q: &Tensor<D>, r: &Tensor<D>) -> Tensor<D> {
    let e = multiply(q, &conjugate(r));
    let a = part(&e, 0, 1).abs();
    let b = (part(&e, 1, 3).square().sum_dim(D - 1) + 1e-12).sqrt();
    // Two half-angle reductions keep the atan series below tan(pi/8).
    let t = b.clone() / ((a.clone().square() + b.square()).sqrt() + a);
    let x = t.clone() / ((t.square() + 1.).sqrt() + 1.);
    let x2 = x.clone().square();
    let mut p = x2.ones_like() / 17.;
    for k in (0..8).rev() {
        let c = if k % 2 == 0 { 1. } else { -1. } / f64::from(2 * k + 1);
        p = p * x2.clone() + c;
    }
    (x * p * 8.).square()
}

struct Layer {
    index: Tensor<1, Int>,
    axis: Tensor<3>,
    offset: Tensor<3>,
    rotation: Tensor<3>,
}

pub struct ChainStep {
    qpos_index: usize,
    offset: Tensor<2>,
    rotation: Tensor<2>,
    axis: Tensor<2>,
}

pub struct Kinematics {
    joints: usize,
    layers: Vec<Layer>,
    torso_steps: Vec<ChainStep>,
}

impl Kinematics {
    pub fn new(model: &Model, device: &Device) -> Result<Self> {
        let joints = model.joints();
        let paths: Vec<_> = model
            .tracked
            .iter()
            .map(|&id| {
                let mut id = id;
                let mut path = Vec::new();
                while id != 0 {
                    path.push(id);
                    id = model.links[id].parent;
                }
                path.reverse();
                path
            })
            .collect();
        let count = paths.len();
        let layers = (0..paths.iter().map(Vec::len).max().unwrap_or_default())
            .map(|depth| {
                let mut indices = Vec::with_capacity(count);
                let mut axes = Vec::with_capacity(3 * count);
                let mut offsets = Vec::with_capacity(3 * count);
                let mut rotations = Vec::with_capacity(4 * count);
                for path in &paths {
                    if let Some(&id) = path.get(depth) {
                        let link = &model.links[id];
                        indices.push(i32::try_from(id - 1)?);
                        let anorm = link
                            .axis
                            .iter()
                            .map(|v| v * v)
                            .sum::<f64>()
                            .sqrt()
                            .max(1e-12);
                        axes.extend(link.axis.map(|v| (v / anorm) as f32));
                        offsets.extend(link.offset.map(|v| v as f32));
                        let norm = link
                            .rotation
                            .iter()
                            .map(|v| v * v)
                            .sum::<f64>()
                            .sqrt()
                            .max(1e-12);
                        rotations.extend(link.rotation.map(|v| (v / norm) as f32));
                    } else {
                        // Chain already terminated: apply identity transform and zero joint angle/vel.
                        indices.push(i32::try_from(joints)?);
                        axes.extend([0.0f32, 0.0, 1.0]);
                        offsets.extend([0.0f32, 0.0, 0.0]);
                        rotations.extend([1.0f32, 0.0, 0.0, 0.0]);
                    }
                }
                Ok(Layer {
                    index: Tensor::from_data(TensorData::new(indices, [count]), device),
                    axis: Tensor::from_data(TensorData::new(axes, [1, count, 3]), device),
                    offset: Tensor::from_data(TensorData::new(offsets, [1, count, 3]), device),
                    rotation: Tensor::from_data(TensorData::new(rotations, [1, count, 4]), device),
                })
            })
            .collect::<Result<_>>()?;

        let torso_steps = Self::chain(model, model.torso, device);

        Ok(Self {
            joints,
            layers,
            torso_steps,
        })
    }

    pub fn chain(model: &Model, target_body: usize, device: &Device) -> Vec<ChainStep> {
        let mut ids = Vec::new();
        let mut cur = target_body;
        while cur != 0 {
            ids.push(cur);
            cur = model.links[cur].parent;
        }
        ids.reverse();
        ids.into_iter()
            .map(|id| {
                let link = &model.links[id];
                let anorm = link
                    .axis
                    .iter()
                    .map(|v| v * v)
                    .sum::<f64>()
                    .sqrt()
                    .max(1e-12);
                let rnorm = link
                    .rotation
                    .iter()
                    .map(|v| v * v)
                    .sum::<f64>()
                    .sqrt()
                    .max(1e-12);
                ChainStep {
                    qpos_index: id + 6,
                    offset: vector(link.offset.map(|v| v as f32), device),
                    rotation: vector(link.rotation.map(|v| (v / rnorm) as f32), device),
                    axis: vector(link.axis.map(|v| (v / anorm) as f32), device),
                }
            })
            .collect()
    }

    pub fn eval_chain(qpos: &Tensor<2>, steps: &[ChainStep]) -> (Tensor<2>, Tensor<2>) {
        let mut pos = part(qpos, 0, 3);
        let mut q = unit_root(qpos);
        for step in steps {
            pos = pos + rotate(&q, &step.offset);
            let start = multiply(&q, &step.rotation);
            let half = part(qpos, step.qpos_index, 1) * 0.5;
            let local = cat(vec![half.clone().cos(), half.sin() * step.axis.clone()]);
            q = multiply(&start, &local);
        }
        (pos, q)
    }

    pub fn torso_pose(&self, qpos: &Tensor<2>) -> (Tensor<2>, Tensor<2>) {
        Self::eval_chain(qpos, &self.torso_steps)
    }

    pub fn torso_ang_vel_body(&self, qpos: &Tensor<2>, qvel: &Tensor<2>) -> Tensor<2> {
        let mut q = unit_root(qpos);
        let mut w = rotate(&q, &part(qvel, 3, 3));
        for step in &self.torso_steps {
            let start = multiply(&q, &step.rotation);
            let vel = part(qvel, step.qpos_index - 1, 1);
            w = w + rotate(&start, &step.axis) * vel;
            let half = part(qpos, step.qpos_index, 1) * 0.5;
            let local = cat(vec![half.clone().cos(), half.sin() * step.axis.clone()]);
            q = multiply(&start, &local);
        }
        rotate(&conjugate(&q), &w)
    }

    pub fn bodies(&self, qpos: &Tensor<2>, qvel: &Tensor<2>) -> Tensor<3> {
        let [n, _] = qpos.dims();
        let pad = Tensor::zeros([n, 1], &qpos.device());
        let angles = cat(vec![part(qpos, 7, self.joints), pad.clone()]);
        let speeds = cat(vec![part(qvel, 6, self.joints), pad]);
        let mut pos = part(qpos, 0, 3).unsqueeze_dim(1);
        let mut q = unit_root(qpos).unsqueeze_dim(1);
        let mut v = part(qvel, 0, 3).unsqueeze_dim(1);
        let mut w = rotate(&q, &part(qvel, 3, 3).unsqueeze_dim(1));
        for layer in &self.layers {
            let delta = rotate(&q, &layer.offset);
            pos = pos + delta.clone();
            v = v + cross(&w, &delta);
            let start = multiply(&q, &layer.rotation);
            let theta: Tensor<3> = angles
                .clone()
                .select(1, layer.index.clone())
                .unsqueeze_dim(2)
                * 0.5;
            let vel = speeds
                .clone()
                .select(1, layer.index.clone())
                .unsqueeze_dim(2);
            w = w + rotate(&start, &layer.axis) * vel;
            q = multiply(
                &start,
                &cat(vec![theta.clone().cos(), theta.sin() * layer.axis.clone()]),
            );
        }
        cat(vec![pos, q, v, w])
    }
}

pub fn unit_root(qpos: &Tensor<2>) -> Tensor<2> {
    let root = part(qpos, 3, 4);
    root.clone() / root.square().sum_dim(1).clamp_min(1e-40).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kinematics_bodies_matches_cpu_when_root_link_has_nonzero_offset_and_rotation() -> Result<()>
    {
        let mut model = Model::new()?;
        // Simulate exported MJCF models (e.g. rp1.json, g1.json) where links[0] carries the
        // standing spawn offset and a non-identity orientation.
        model.links[0].offset = [0.12, -0.08, 0.78];
        model.links[0].rotation = [0.9238795, 0.0, 0.3826834, 0.0];

        let device = Device::default();
        let kin = Kinematics::new(&model, &device)?;

        let mut q = vec![0.0_f64; model.qpos()];
        q[0] = 0.25;
        q[1] = -0.15;
        q[2] = 0.81;
        // Non-identity unit root quaternion.
        let rq = [0.91_f64, 0.18, -0.22, 0.30];
        let rnorm = rq.iter().map(|v| v * v).sum::<f64>().sqrt();
        for (i, v) in rq.iter().enumerate() {
            q[3 + i] = v / rnorm;
        }
        for j in 0..model.joints() {
            q[7 + j] = 0.15 * ((j as f64) * 0.7 + 0.3).sin();
        }
        let mut v = vec![0.0_f64; model.qvel()];
        v[0] = 0.4;
        v[1] = -0.2;
        v[2] = 0.1;
        v[3] = -0.3;
        v[4] = 0.5;
        v[5] = -0.4;
        for j in 0..model.joints() {
            v[6 + j] = 0.3 * ((j as f64) * 0.5 - 0.2).cos();
        }

        let cpu_all = model.bodies(&q, &v);
        let q_t = Tensor::<2>::from_data(
            TensorData::new(q.iter().map(|&x| x as f32).collect(), [1, model.qpos()]),
            &device,
        );
        let v_t = Tensor::<2>::from_data(
            TensorData::new(v.iter().map(|&x| x as f32).collect(), [1, model.qvel()]),
            &device,
        );
        let gpu_flat: Vec<f32> = kin.bodies(&q_t, &v_t).try_into_data()?.try_into_vec()?;

        let mut max_err = 0.0_f64;
        for (slot, &body_id) in model.tracked.iter().enumerate() {
            let cpu: Vec<f64> = cpu_all[body_id].components().collect();
            let gpu = &gpu_flat[slot * 13..(slot + 1) * 13];
            // Position (0..3), linear vel (7..10), angular vel (10..13) match directly;
            // quaternion (3..7) matches up to sign `q ~ -q`.
            let q_sign = if (0..4)
                .map(|k| cpu[3 + k] * f64::from(gpu[3 + k]))
                .sum::<f64>()
                < 0.0
            {
                -1.0
            } else {
                1.0
            };
            for k in 0..13 {
                let g = f64::from(gpu[k]) * if (3..7).contains(&k) { q_sign } else { 1.0 };
                max_err = max_err.max((cpu[k] - g).abs());
            }
        }
        assert!(
            max_err < 1e-4,
            "Kinematics::bodies diverged from Model::bodies: max_err={max_err:.3e}"
        );
        Ok(())
    }
}
