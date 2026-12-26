//! SurpriseEngine: multi-robot differentiable physics and kinematics engine on CubeCL Metal.

mod error;
pub mod layout;
use burn::tensor::Tensor;
pub use error::{Error, Result};
pub use layout::{
    BufferLayout, ContactPairLayout, Layout, LayoutError, ModelFeatureFlags, SparsePattern,
    Topology, TopologyError, deduce_feature_flags, model_hash,
};

#[cfg(target_os = "macos")]
mod forest;
#[cfg(target_os = "macos")]
mod forest_solver;
#[cfg(target_os = "macos")]
mod generic_kinematics;
#[cfg(target_os = "macos")]
mod math;
#[cfg(target_os = "macos")]
mod model_init;
mod ray;
mod ray_burn;
#[cfg(target_os = "macos")]
mod ray_metal;
#[cfg(target_os = "macos")]
mod tracking_dsl;
mod tracking_obs;
mod tracking_reward;

pub use ray::{
    RayFilter, RayGeom, RayOutput, RayPose, RenderContext, RenderContextCfg, SingleRayOutput,
    create_render_context, geom_poses, get_depth, ray, rays, refit_bvh, render, transform_rays,
};

pub use tracking_obs::{
    TrackingObsConfig, TrackingObsForwardOut, TrackingObsInputs, TrackingObsVjpInputs,
    TrackingObsVjpOut, fold_history_grad_metal, obs_history_shift_push, tracking_obs_forward,
    tracking_obs_vjp,
};
pub use tracking_reward::{
    SLOT_ACTION_RATE_SUM_L2, SLOT_BODY_ANG_VEL, SLOT_BODY_LIN_VEL, SLOT_BODY_ORI, SLOT_BODY_POS,
    SLOT_FOOT_LANDING_IMPACT, SLOT_FOOT_ORI, SLOT_FOOT_POS, SLOT_JOINT_POS_LIMITS, SLOT_PELVIS_ORI,
    SLOT_ROOT_ORI, SLOT_ROOT_POS, SLOT_TERM_BARRIER, TRACKING_REWARD_HEADER_LEN,
    TRACKING_REWARD_SLOTS, TrackingRewardDims, TrackingRewardForwardOut, TrackingRewardInputs,
    TrackingRewardVjpOut, tracking_reward_forward, tracking_reward_vjp,
};

/// Batched generalized positions, velocities, and solver warm-start values.
#[derive(Clone, Debug)]
pub struct State {
    pub qpos: Tensor<2>,
    pub qvel: Tensor<2>,
    pub warm: Tensor<2>,
}

/// Per-world friction and center-of-mass offsets.
#[derive(Clone, Debug)]
pub struct Domain {
    pub friction: Tensor<1>,
    pub com: Tensor<2>,
}

/// Extended per-world Sim-to-Real domain randomization multipliers `[N, 6]`:
/// `[mass_scale, kp_scale, kv_scale, motor_strength_scale, joint_friction_scale, restitution]`.
#[derive(Clone, Debug)]
pub struct PhysicsDr {
    pub params: Tensor<2>,
}

impl PhysicsDr {
    /// Construct nominal (unperturbed) per-world physics multipliers `[1, 1, 1, 1, 1, 0]`.
    #[must_use]
    pub fn nominal(worlds: usize, device: &burn::tensor::Device) -> Self {
        let mut vals = Vec::with_capacity(worlds * 6);
        for _ in 0..worlds {
            vals.extend_from_slice(&[1.0f32, 1.0, 1.0, 1.0, 1.0, 0.0]);
        }
        Self {
            params: Tensor::from_data(burn::tensor::TensorData::new(vals, [worlds, 6]), device),
        }
    }
}

/// Extended forward step output pairing [`State`] with per-body normal contact forces `[N, nb]`.
#[derive(Clone, Debug)]
pub struct StepResult {
    pub state: State,
    pub contact_forces: Tensor<2>,
}

/// Batched normalized positions and rigid-body kinematics.
#[derive(Clone, Debug)]
pub struct Kinematics {
    pub qpos: Tensor<2>,
    pub xpos: Tensor<3>,
    pub xquat: Tensor<3>,
    pub cvel: Tensor<3>,
    pub subtree_com: Tensor<3>,
}

#[cfg(target_os = "macos")]
pub use forest::{ForestEngine, ForestTape, gather_goal_window};

#[cfg(not(target_os = "macos"))]
#[derive(Debug)]
pub struct ForestTape {
    _private: (),
}

#[cfg(not(target_os = "macos"))]
pub struct ForestEngine {
    _private: (),
}

#[cfg(not(target_os = "macos"))]
impl ForestEngine {
    pub fn default_device() -> Result<burn::tensor::Device> {
        Err(Error::Unsupported)
    }

    pub fn from_model(
        _: &burn::tensor::Device,
        _: &surprise_model::EngineModel,
        _: &crate::layout::Layout,
    ) -> Result<Self> {
        Err(Error::Unsupported)
    }

    pub fn robot_id(&self) -> &str {
        ""
    }

    pub fn model_hash(&self) -> &str {
        ""
    }

    pub fn layout_hash(&self) -> &str {
        ""
    }

    pub fn substeps(&self) -> usize {
        0
    }

    pub fn drop_work_scratch(&self) {}

    pub fn release_scratch(&self) {}

    pub fn step(&self, _: &State, _: &Tensor<2>, _: &Domain) -> Result<(State, ForestTape)> {
        Err(Error::Unsupported)
    }

    pub fn step_with_dr(
        &self,
        _: &State,
        _: &Tensor<2>,
        _: &Domain,
        _: Option<&PhysicsDr>,
    ) -> Result<(StepResult, ForestTape)> {
        Err(Error::Unsupported)
    }

    pub fn forward(&self, _: &State, _: &Tensor<2>, _: &Domain) -> Result<State> {
        Err(Error::Unsupported)
    }

    pub fn forward_with_dr(
        &self,
        _: &State,
        _: &Tensor<2>,
        _: &Domain,
        _: Option<&PhysicsDr>,
    ) -> Result<StepResult> {
        Err(Error::Unsupported)
    }

    pub fn vjp(
        &self,
        _: &ForestTape,
        _: &Domain,
        _: &Tensor<2>,
        _: &Tensor<2>,
    ) -> Result<(Tensor<2>, Tensor<2>, Tensor<2>)> {
        Err(Error::Unsupported)
    }

    pub fn vjp_with_dr(
        &self,
        _: &ForestTape,
        _: &Domain,
        _: Option<&PhysicsDr>,
        _: &Tensor<2>,
        _: &Tensor<2>,
    ) -> Result<(Tensor<2>, Tensor<2>, Tensor<2>)> {
        Err(Error::Unsupported)
    }

    pub fn kinematics(&self, _: &State, _: &Domain) -> Result<Kinematics> {
        Err(Error::Unsupported)
    }

    pub fn kinematics_vjp(
        &self,
        _: &State,
        _: &Domain,
        _: &Kinematics,
    ) -> Result<(Tensor<2>, Tensor<2>)> {
        Err(Error::Unsupported)
    }

    pub fn rotation_error(&self, _: &Tensor<2>, _: &Tensor<2>) -> Result<Tensor<1>> {
        Err(Error::Unsupported)
    }

    pub fn rotation_error_vjp(
        &self,
        _: &Tensor<2>,
        _: &Tensor<2>,
        _: &Tensor<1>,
    ) -> Result<(Tensor<2>, Tensor<2>)> {
        Err(Error::Unsupported)
    }
}

#[cfg(not(target_os = "macos"))]
pub fn gather_goal_window(
    _: &Tensor<2>,
    _: &Tensor<1, burn::tensor::Int>,
    _: &Tensor<1, burn::tensor::Int>,
    _: usize,
    _: usize,
) -> Option<Tensor<2>> {
    None
}
