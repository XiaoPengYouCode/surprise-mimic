//! CPU reference simulation for SurpriseEngine used to validate the generated CubeCL kernels.

mod adjoint;
mod collision;
mod dynamics;
mod kinematics;
mod solver;

pub use adjoint::{StepGrad, step_control_vjp, step_substep_vjp};
pub use collision::{Contact, detect_contacts, make_frame};
pub use dynamics::{
    Dynamics, actuator_and_passive_forces, actuator_and_passive_forces_full, cholesky_factor,
    cholesky_solve, dynamics, eval_tendon, forward_smooth_qacc, muscle_bias, muscle_gain,
};
pub use kinematics::{Kinematics, forward};
pub use solver::{
    ConstraintRow, ConstraintSet, DomainParams, EllipticContact, SimState, SubstepTape,
    build_constraint_set, build_constraints, compute_body_invweight0, eval_elliptic, eval_kbimp,
    integrate_qpos, step_control, step_substep,
};
