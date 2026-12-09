//! CPU reference simulation used to validate the generated CubeCL kernels.

mod adjoint;
mod collision;
mod dynamics;
mod kinematics;
mod solver;

pub use adjoint::{StepGrad, step_control_vjp, step_substep_vjp};
pub use collision::{Contact, detect_contacts, make_frame};
pub use dynamics::{
    Dynamics, actuator_and_passive_forces, cholesky_factor, cholesky_solve, dynamics,
    forward_smooth_qacc,
};
pub use kinematics::{Kinematics, forward};
pub use solver::{
    ConstraintRow, DomainParams, SimState, SubstepTape, build_constraints, compute_body_invweight0,
    eval_kbimp, integrate_qpos, step_control, step_substep,
};
