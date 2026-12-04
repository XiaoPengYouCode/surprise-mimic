use std::sync::Arc;

use crate::{
    State,
    geometry::{cross, part},
};
use candle_core::{CpuStorage, CustomOp2, Layout, Result, Shape, Tensor};
#[cfg(target_os = "macos")]
use candle_core::{MetalStorage, Storage};
use nabla_engine::{Domain, Engine, Kinematics};

pub(crate) fn bodies(engine: &Arc<Engine>, ids: &Tensor, state: &State) -> Result<Tensor> {
    let domain = Domain {
        friction: state.friction.clone(),
        com: state.com.clone(),
    };
    let physical = nabla_engine::State {
        qpos: state.qpos.clone(),
        qvel: state.qvel.clone(),
        warm: state.warm.clone(),
    };
    let k = engine
        .kinematics(&physical, &domain)
        .map_err(candle_core::Error::wrap)?;
    let mut packed = Tensor::cat(&[&k.xpos, &k.xquat, &k.cvel, &k.subtree_com], 2)?;
    if state.qpos.track_op() || state.qvel.track_op() {
        let op = Derivatives {
            engine: Arc::clone(engine),
            output: packed,
            domain,
            warm: state.warm.clone(),
        };
        packed = state.qpos.apply_op2(&state.qvel, op)?;
    }
    let root_com = part(&packed.narrow(1, 1, 1)?, 13, 3)?;
    let rows = packed.index_select(ids, 1)?;
    let pos = part(&rows, 0, 3)?;
    let q = part(&rows, 3, 4)?;
    let w = part(&rows, 7, 3)?;
    let v = (part(&rows, 10, 3)? - cross(&pos.broadcast_sub(&root_com)?, &w)?)?;
    Tensor::cat(&[&pos, &q, &v, &w], 2)
}

struct Derivatives {
    engine: Arc<Engine>,
    output: Tensor,
    domain: Domain,
    warm: Tensor,
}
impl CustomOp2 for Derivatives {
    fn name(&self) -> &'static str {
        "nabla_g1_kinematics"
    }
    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!(
            "cannot attach native G1 kinematics on {:?} to CPU tensors",
            self.output.device()
        )
    }
    #[cfg(target_os = "macos")]
    fn metal_fwd(
        &self,
        _: &MetalStorage,
        _: &Layout,
        _: &MetalStorage,
        _: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        let (storage, layout) = self.output.storage_and_layout();
        match &*storage {
            Storage::Metal(s) if layout.is_contiguous() && layout.start_offset() == 0 => {
                Ok((s.clone(), layout.shape().clone()))
            }
            _ => candle_core::bail!("unexpected output storage of G1 kinematics"),
        }
    }
    fn bwd(
        &self,
        q: &Tensor,
        v: &Tensor,
        _: &Tensor,
        g: &Tensor,
    ) -> Result<(Option<Tensor>, Option<Tensor>)> {
        let state = nabla_engine::State {
            qpos: q.clone(),
            qvel: v.clone(),
            warm: self.warm.clone(),
        };
        let gradients = Kinematics {
            qpos: q.zeros_like()?,
            xpos: part(g, 0, 3)?.contiguous()?,
            xquat: part(g, 3, 4)?.contiguous()?,
            cvel: part(g, 7, 6)?.contiguous()?,
            subtree_com: part(g, 13, 3)?.contiguous()?,
        };
        let (dq, dv) = self
            .engine
            .kinematics_vjp(&state, &self.domain, &gradients)
            .map_err(candle_core::Error::wrap)?;
        Ok((Some(dq), Some(dv)))
    }
}
