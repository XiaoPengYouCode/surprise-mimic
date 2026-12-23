//! Multi-robot differentiable physics engine wrapper backed by [`ForestEngine`].

use crate::Result;
use burn::tensor::Tensor;
use std::sync::Arc;
use surprise_engine::{
    Domain, ForestEngine, ForestTape, Kinematics, PhysicsDr, State as Physics, StepResult,
};
use surprise_po::RobotMetadata;

/// Device-resident reverse-mode tape for one control step.
pub struct SimTape(ForestTape);

/// Differentiable Metal physics engine used by rollouts, training, and evaluation.
#[derive(Clone)]
pub struct SimEngine(Arc<ForestEngine>);

impl SimEngine {
    pub fn new(engine: Arc<ForestEngine>) -> Self {
        Self(engine)
    }

    pub fn forest(&self) -> &Arc<ForestEngine> {
        &self.0
    }

    pub fn drop_work_scratch(&self) {
        self.0.drop_work_scratch();
    }

    pub fn release_scratch(&self) {
        self.0.release_scratch();
    }

    pub fn step(
        &self,
        state: &Physics,
        ctrl: &Tensor<2>,
        domain: &Domain,
    ) -> Result<(Physics, SimTape)> {
        let (next, tape) = self.0.step(state, ctrl, domain)?;
        Ok((next, SimTape(tape)))
    }

    pub fn step_with_dr(
        &self,
        state: &Physics,
        ctrl: &Tensor<2>,
        domain: &Domain,
        dr: Option<&PhysicsDr>,
    ) -> Result<(StepResult, SimTape)> {
        let (res, tape) = self.0.step_with_dr(state, ctrl, domain, dr)?;
        Ok((res, SimTape(tape)))
    }

    pub fn forward(&self, state: &Physics, ctrl: &Tensor<2>, domain: &Domain) -> Result<Physics> {
        Ok(self.0.forward(state, ctrl, domain)?)
    }

    pub fn forward_with_dr(
        &self,
        state: &Physics,
        ctrl: &Tensor<2>,
        domain: &Domain,
        dr: Option<&PhysicsDr>,
    ) -> Result<StepResult> {
        Ok(self.0.forward_with_dr(state, ctrl, domain, dr)?)
    }

    pub fn vjp(
        &self,
        tape: &SimTape,
        domain: &Domain,
        dq_out: &Tensor<2>,
        dv_out: &Tensor<2>,
    ) -> Result<(Tensor<2>, Tensor<2>, Tensor<2>)> {
        Ok(self.0.vjp(&tape.0, domain, dq_out, dv_out)?)
    }

    pub fn vjp_with_dr(
        &self,
        tape: &SimTape,
        domain: &Domain,
        dr: Option<&PhysicsDr>,
        dq_out: &Tensor<2>,
        dv_out: &Tensor<2>,
    ) -> Result<(Tensor<2>, Tensor<2>, Tensor<2>)> {
        Ok(self.0.vjp_with_dr(&tape.0, domain, dr, dq_out, dv_out)?)
    }

    pub fn kinematics(&self, state: &Physics, domain: &Domain) -> Result<Kinematics> {
        Ok(self.0.kinematics(state, domain)?)
    }

    pub fn kinematics_vjp(
        &self,
        state: &Physics,
        domain: &Domain,
        grad: &Kinematics,
    ) -> Result<(Tensor<2>, Tensor<2>)> {
        Ok(self.0.kinematics_vjp(state, domain, grad)?)
    }

    pub fn backend_label(&self) -> String {
        format!("SurpriseEngine Forest CubeCL Metal ({})", self.0.robot_id())
    }

    pub fn robot_metadata(&self) -> RobotMetadata {
        RobotMetadata {
            robot_id: self.0.robot_id().to_owned(),
            model_hash: self.0.model_hash().to_owned(),
            layout_hash: self.0.layout_hash().to_owned(),
            substeps: self.0.substeps(),
        }
    }
}

impl surprise_lab::envs::PhysicsBackend for SimEngine {
    type Tape = SimTape;

    fn forward_with_dr(
        &self,
        state: &Physics,
        ctrl: &Tensor<2>,
        domain: &Domain,
        dr: Option<&PhysicsDr>,
    ) -> surprise_lab::Result<StepResult> {
        SimEngine::forward_with_dr(self, state, ctrl, domain, dr)
            .map_err(|e| surprise_lab::Error::Backend(Box::new(e)))
    }

    fn step_with_dr(
        &self,
        state: &Physics,
        ctrl: &Tensor<2>,
        domain: &Domain,
        dr: Option<&PhysicsDr>,
    ) -> surprise_lab::Result<(StepResult, Self::Tape)> {
        SimEngine::step_with_dr(self, state, ctrl, domain, dr)
            .map_err(|e| surprise_lab::Error::Backend(Box::new(e)))
    }

    fn vjp_with_dr(
        &self,
        tape: &Self::Tape,
        domain: &Domain,
        dr: Option<&PhysicsDr>,
        dq_out: &Tensor<2>,
        dv_out: &Tensor<2>,
    ) -> surprise_lab::Result<(Tensor<2>, Tensor<2>, Tensor<2>)> {
        SimEngine::vjp_with_dr(self, tape, domain, dr, dq_out, dv_out)
            .map_err(|e| surprise_lab::Error::Backend(Box::new(e)))
    }

    fn kinematics(
        &self,
        state: &Physics,
        domain: &Domain,
    ) -> surprise_lab::Result<Option<Kinematics>> {
        SimEngine::kinematics(self, state, domain)
            .map(Some)
            .map_err(|e| surprise_lab::Error::Backend(Box::new(e)))
    }

    fn kinematics_vjp(
        &self,
        state: &Physics,
        domain: &Domain,
        grad: &Kinematics,
    ) -> surprise_lab::Result<Option<(Tensor<2>, Tensor<2>)>> {
        SimEngine::kinematics_vjp(self, state, domain, grad)
            .map(Some)
            .map_err(|e| surprise_lab::Error::Backend(Box::new(e)))
    }
}
