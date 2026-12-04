#[cfg(all(target_os = "macos", feature = "fused-activation"))]
mod activation;
mod export;
mod learner;
mod matmul;
#[cfg(all(target_os = "macos", feature = "m5-gemm"))]
mod metal;
mod network;
mod npz;
mod optim;
mod random;
mod window;

pub use export::export_tracking_policy;
pub use learner::{Learner, Update, WindowBatch};
pub use window::{clip_cotangents, td_lambda};

pub const HISTORY_DIM: usize = 930;
pub const GOAL_DIM: usize = 686;
pub const CRITIC_DIM: usize = 825;
pub const JOINTS: usize = 29;
pub const HORIZON: usize = 64;
pub const WORLDS: usize = 2048;
pub const UPDATES: usize = 24000;

pub(crate) fn scoped<T>(f: impl FnOnce() -> T) -> T {
    #[cfg(all(target_os = "macos", feature = "metal"))]
    {
        objc2::rc::autoreleasepool(|_| f())
    }
    #[cfg(not(all(target_os = "macos", feature = "metal")))]
    {
        f()
    }
}
