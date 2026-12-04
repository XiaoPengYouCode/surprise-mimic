#[cfg(target_os = "macos")]
use candle_core::DType;
use candle_core::{Device, Tensor};

#[cfg(target_os = "macos")]
mod metal;

mod sensor;
pub use sensor::{pack_sensor_keys, unpack_sensor_keys};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("G1 simulation requires an Apple Metal device")]
    Unsupported,
    #[error("{0}")]
    Invalid(String),
    #[cfg(feature = "warp-oracle")]
    #[error("MuJoCo Warp CPU: {0}")]
    Python(#[from] pyo3::PyErr),
    #[error(transparent)]
    Tensor(#[from] candle_core::Error),
    #[cfg(target_os = "macos")]
    #[error("Metal kernel: {0}")]
    Kernel(#[from] candle_metal_kernels::MetalKernelError),
}

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Clone, Debug)]
pub struct State {
    pub qpos: Tensor,
    pub qvel: Tensor,
    pub warm: Tensor,
}

#[derive(Clone, Debug)]
pub struct Domain {
    pub friction: Tensor,
    pub com: Tensor,
}

#[derive(Clone, Debug)]
pub struct Kinematics {
    pub qpos: Tensor,
    pub xpos: Tensor,
    pub xquat: Tensor,
    pub cvel: Tensor,
    pub subtree_com: Tensor,
}

#[derive(Debug)]
pub struct Tape {
    #[cfg(target_os = "macos")]
    data: Tensor,
}

#[cfg(target_os = "macos")]
pub use metal::Engine;

#[cfg(not(target_os = "macos"))]
pub struct Engine {
    _private: (),
}

#[cfg(not(target_os = "macos"))]
impl Engine {
    pub fn new(_: &Device) -> Result<Self> {
        Err(Error::Unsupported)
    }
    pub fn sensor_noise(&self, _: &Tensor) -> Result<(Tensor, Tensor)> {
        Err(Error::Unsupported)
    }
    pub fn step(&self, _: &State, _: &Tensor, _: &Domain) -> Result<(State, Tape)> {
        Err(Error::Unsupported)
    }
    pub fn forward(&self, _: &State, _: &Tensor, _: &Domain) -> Result<State> {
        Err(Error::Unsupported)
    }
    pub fn vjp(
        &self,
        _: &Tape,
        _: &Domain,
        _: &Tensor,
        _: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor)> {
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
    ) -> Result<(Tensor, Tensor)> {
        Err(Error::Unsupported)
    }
}

#[cfg(target_os = "macos")]
fn checked(t: &Tensor, name: &str, dims: &[usize], device: &Device) -> Result<Tensor> {
    if t.dims() != dims || t.dtype() != DType::F32 || !device.same_device(t.device()) {
        return Err(Error::Invalid(format!(
            "{name} must be a Metal f32 tensor of shape {dims:?}, got {:?} {:?} on {:?}",
            t.dtype(),
            t.dims(),
            t.device(),
        )));
    }
    Ok(t.detach().contiguous()?)
}

#[cfg(feature = "warp-oracle")]
mod warp;
#[cfg(feature = "warp-oracle")]
pub use warp::WarpOracle;
