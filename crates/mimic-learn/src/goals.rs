use anyhow::{Result, ensure};
use candle_core::{D, Tensor};

pub fn goal_indices(frame: usize, last: usize) -> [usize; 10] {
    std::array::from_fn(|i| frame.saturating_add(5 * i).min(last))
}

pub struct Goals {
    pub actor: Tensor,
    pub world: Tensor,
}

fn rotation(q: &Tensor) -> Result<Tensor> {
    let (n, _) = q.dims2()?;
    let v = q.chunk(4, 1)?;
    let [w, x, y, z] = v.as_slice() else {
        anyhow::bail!("expected wxyz quaternion")
    };
    let s = (2. / q.sqr()?.sum_keepdim(1)?)?;
    let component = |a: &Tensor, b: &Tensor| -> candle_core::Result<Tensor> { (a * b)? * &s };
    let (xx, yy, zz) = (component(x, x)?, component(y, y)?, component(z, z)?);
    let (xy, xz, yz) = (component(x, y)?, component(x, z)?, component(y, z)?);
    let (wx, wy, wz) = (component(w, x)?, component(w, y)?, component(w, z)?);
    let elements = [
        (1. - (&yy + &zz)?)?,
        (&xy - &wz)?,
        (&xz + &wy)?,
        (&xy + &wz)?,
        (1. - (&xx + &zz)?)?,
        (&yz - &wx)?,
        (&xz - &wy)?,
        (&yz + &wx)?,
        (1. - (&xx + &yy)?)?,
    ];
    Ok(Tensor::cat(&elements, 1)?.reshape((n, 3, 3))?)
}

impl Goals {
    /// Poses use XYZ followed by a scalar-first quaternion. Joint windows carry [q, dq] per frame.
    pub fn assemble(root: &Tensor, joints: &Tensor, targets: &Tensor) -> Result<Self> {
        let (b, r) = root.dims2()?;
        ensure!(
            r == 7 && targets.dims() == [b, 10, 7] && joints.dims() == [b, 10, 58],
            "invalid G1 goal batch"
        );
        let root_basis = rotation(&root.narrow(1, 3, 4)?)?
            .transpose(1, 2)?
            .unsqueeze(1)?;
        let target_basis =
            rotation(&targets.narrow(2, 3, 4)?.reshape((b * 10, 4))?)?.reshape((b, 10, 3, 3))?;
        let delta = targets
            .narrow(2, 0, 3)?
            .broadcast_sub(&root.narrow(1, 0, 3)?.unsqueeze(1)?)?;
        let rel_pos = root_basis
            .broadcast_matmul(&delta.unsqueeze(3)?)?
            .reshape((b, 30))?;
        let rel_rot = root_basis
            .broadcast_matmul(&target_basis)?
            .narrow(D::Minus1, 0, 2)?
            .reshape((b, 60))?;
        let content = joints.reshape((b, 580))?;
        Ok(Self {
            actor: Tensor::cat(&[&content, &rel_rot], 1)?,
            world: Tensor::cat(&[&content, &rel_pos, &rel_rot], 1)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device, Var};
    #[test]
    fn goal_layout_is_row_major_and_uses_the_robot_frame() -> Result<()> {
        goal_fixture(Device::Cpu)
    }
    #[cfg(all(target_os = "macos", feature = "metal"))]
    #[test]
    fn metal_goal_layout_and_pose_gradient() -> Result<()> {
        goal_fixture(Device::new_metal(0)?)
    }
    fn goal_fixture(d: Device) -> Result<()> {
        let h = std::f32::consts::FRAC_1_SQRT_2;
        let root = Var::new(&[[1f32, 3., 0., h, 0., 0., h]], &d)?;
        let target = Tensor::new(&[[1f32, 5., 0., 1., 0., 0., 0.]], &d)?
            .unsqueeze(1)?
            .repeat((1, 10, 1))?;
        let joints = Tensor::zeros((1, 10, 58), DType::F32, &d)?;
        let g = Goals::assemble(&root, &joints, &target)?;
        let p = g.world.narrow(1, 580, 3)?.flatten_all()?.to_vec1::<f32>()?;
        let r = g.actor.narrow(1, 580, 6)?.flatten_all()?.to_vec1::<f32>()?;
        for (a, b) in p.iter().zip([2., 0., 0.]) {
            assert!((a - b).abs() < 1e-5);
        }
        for (a, b) in r.iter().zip([0., 1., -1., 0., 0., 0.]) {
            assert!((a - b).abs() < 1e-5);
        }
        assert!(g.world.sum_all()?.backward()?.get(&root).is_some());
        assert_eq!(goal_indices(8, 10), [8, 10, 10, 10, 10, 10, 10, 10, 10, 10]);
        Ok(())
    }
}
