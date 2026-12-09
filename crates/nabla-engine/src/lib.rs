//! Unitree G1 simulation and adjoints on CubeCL's native Metal runtime.

mod error;
use burn::tensor::{Device, Tensor};
pub use error::{Error, Result};

#[cfg(target_os = "macos")]
mod forest;
#[cfg(target_os = "macos")]
mod forest_solver;
#[cfg(target_os = "macos")]
mod generic_kinematics;
#[cfg(target_os = "macos")]
mod kinematics_dsl;
#[cfg(target_os = "macos")]
mod metal;
#[cfg(target_os = "macos")]
mod solver_dsl;
#[cfg(target_os = "macos")]
mod tracking_dsl;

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

/// Batched normalized positions and rigid-body kinematics.
#[derive(Clone, Debug)]
pub struct Kinematics {
    pub qpos: Tensor<2>,
    pub xpos: Tensor<3>,
    pub xquat: Tensor<3>,
    pub cvel: Tensor<3>,
    pub subtree_com: Tensor<3>,
}

/// Device-resident solver records for the adjoint of one control step.
#[derive(Debug)]
pub struct Tape {
    #[cfg(target_os = "macos")]
    worlds: usize,
    #[cfg(target_os = "macos")]
    device: Device,
    #[cfg(target_os = "macos")]
    data: cubecl::server::Handle,
}

#[cfg(target_os = "macos")]
pub use forest::{ForestEngine, ForestTape};
#[cfg(target_os = "macos")]
pub use metal::Engine;

#[cfg(not(target_os = "macos"))]
pub struct Engine {
    _private: (),
}

#[cfg(not(target_os = "macos"))]
impl Engine {
    pub fn default_device() -> Result<Device> {
        Err(Error::Unsupported)
    }

    pub fn new(_: &Device) -> Result<Self> {
        Err(Error::Unsupported)
    }
    pub fn step(&self, _: &State, _: &Tensor<2>, _: &Domain) -> Result<(State, Tape)> {
        Err(Error::Unsupported)
    }
    pub fn forward(&self, _: &State, _: &Tensor<2>, _: &Domain) -> Result<State> {
        Err(Error::Unsupported)
    }
    pub fn vjp(
        &self,
        _: &Tape,
        _: &Domain,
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
    pub fn torso_anchor(&self, _: &Tensor<2>, _: &Tensor<2>, _: [f32; 3]) -> Result<Tensor<2>> {
        Err(Error::Unsupported)
    }
    pub fn torso_anchor_vjp(
        &self,
        _: &Tensor<2>,
        _: &Tensor<2>,
        _: [f32; 3],
        _: &Tensor<2>,
    ) -> Result<Tensor<2>> {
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
