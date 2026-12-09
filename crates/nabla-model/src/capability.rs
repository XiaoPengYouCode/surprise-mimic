//! Supported-model checks, ported from NablaEngine's `model/capability.py`.
//!
//! The full upstream report has dozens of findings. This module starts with the
//! structural checks that decide whether the Rust engine can build a layout at
//! all; later stages add the remaining codes with the same names.

use std::fmt;

use crate::model::{EngineModel, GeomType, JointType};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scope {
    Forward,
    Engine,
    Kinematics,
    Forest,
}

impl Scope {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Forward => "forward",
            Self::Engine => "engine",
            Self::Kinematics => "kinematics",
            Self::Forest => "forest",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Error,
    Warn,
    Info,
    Ok,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Finding {
    pub code: &'static str,
    pub status: Status,
    pub what: String,
    pub value: Option<String>,
}

impl Finding {
    fn new(code: &'static str, status: Status, what: impl Into<String>) -> Self {
        Self {
            code,
            status,
            what: what.into(),
            value: None,
        }
    }

    fn with_value(mut self, value: impl fmt::Display) -> Self {
        self.value = Some(value.to_string());
        self
    }
}

#[derive(Clone, Debug)]
pub struct Report {
    pub scope: Scope,
    pub findings: Vec<Finding>,
}

impl Report {
    pub fn errors(&self) -> impl Iterator<Item = &Finding> {
        self.findings.iter().filter(|f| f.status == Status::Error)
    }

    pub fn warnings(&self) -> impl Iterator<Item = &Finding> {
        self.findings.iter().filter(|f| f.status == Status::Warn)
    }

    pub fn ok(&self) -> bool {
        self.errors().next().is_none()
    }

    pub fn summary(&self) -> String {
        let errors = self.errors().count();
        let warnings = self.warnings().count();
        format!(
            "scope {}: {} errors, {} warnings",
            self.scope.as_str(),
            errors,
            warnings
        )
    }
}

#[derive(Debug)]
pub struct UnsupportedModel {
    pub report: Report,
}

impl fmt::Display for UnsupportedModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.report.summary())?;
        for finding in self.report.errors() {
            write!(f, "; {}: {}", finding.code, finding.what)?;
            if let Some(value) = &finding.value {
                write!(f, " [{value}]")?;
            }
        }
        Ok(())
    }
}

impl std::error::Error for UnsupportedModel {}

/// Validate the structural part of the supported model class.
///
/// The checks use the same codes as upstream so a failure can be compared
/// directly with `capability.py` output.
pub fn check(model: &EngineModel, scope: Scope) -> Report {
    let mut findings = Vec::new();

    // H6: one kinematic tree rooted at the world body.
    if model.bodies.is_empty() {
        findings.push(Finding::new("H6", Status::Error, "model has no bodies"));
        return Report { scope, findings };
    }
    for (i, body) in model.bodies.iter().enumerate().skip(1) {
        if body.parent >= i {
            findings.push(
                Finding::new(
                    "H9",
                    Status::Error,
                    "a body's parent must precede it in MuJoCo order",
                )
                .with_value(format!("body {i} parent {}", body.parent)),
            );
        }
        if body.rootid != model.bodies[body.rootid.min(model.bodies.len() - 1)].rootid {
            findings
                .push(Finding::new("H6", Status::Error, "multiple kinematic roots").with_value(i));
        }
    }

    // H7: the root is free and every other body has exactly one hinge/slide.
    for (i, body) in model.bodies.iter().enumerate() {
        if i == 0 {
            continue;
        }
        if body.jntnum != 1 {
            findings.push(
                Finding::new(
                    "H7",
                    Status::Error,
                    "every body after the world must have exactly one joint",
                )
                .with_value(format!("body {i} has {}", body.jntnum)),
            );
        }
        let joint = model.joints.get(body.jntadr);
        match joint {
            Some(j) if body.parent == 0 && j.kind == JointType::Free => {}
            Some(j)
                if body.parent != 0 && matches!(j.kind, JointType::Hinge | JointType::Slide) => {}
            Some(j) => findings.push(
                Finding::new(
                    "H7",
                    Status::Error,
                    "only hinge and slide joints are supported",
                )
                .with_value(format!("body {i}: {:?}", j.kind)),
            ),
            None => findings.push(
                Finding::new("H7", Status::Error, "joint address is out of range").with_value(i),
            ),
        }
    }

    let roots: Vec<_> = model
        .joints
        .iter()
        .filter(|j| j.kind == JointType::Free)
        .collect();
    if roots.len() != 1 {
        findings.push(
            Finding::new("H6", Status::Error, "expected exactly one free root joint")
                .with_value(roots.len()),
        );
    }

    // H14a: accepted collision primitives.
    for (i, geom) in model.geoms.iter().enumerate() {
        let supported = matches!(
            geom.kind,
            GeomType::Plane
                | GeomType::Sphere
                | GeomType::Capsule
                | GeomType::Box
                | GeomType::Cylinder
                | GeomType::Mesh
        );
        if !supported && !geom.is_visual() {
            findings.push(
                Finding::new("H14a", Status::Error, "unsupported collision geom type")
                    .with_value(format!("geom {i}: {:?}", geom.kind)),
            );
        }
    }

    // H15: the engine consumes explicit pairs only.
    if !model.pairs.is_empty() {
        for (i, pair) in model.pairs.iter().enumerate() {
            if pair.geom1 >= model.geoms.len() || pair.geom2 >= model.geoms.len() {
                findings.push(
                    Finding::new("H15", Status::Error, "pair references an unknown geom")
                        .with_value(i),
                );
            }
        }
    } else {
        let filter_contacts = model
            .geoms
            .iter()
            .any(|g| g.contype != 0 || g.conaffinity != 0);
        if filter_contacts {
            findings.push(Finding::new(
                "H15",
                Status::Error,
                "contype/conaffinity contacts are not supported; export explicit pairs",
            ));
        }
    }

    // H11a: actuator transmissions and force limits.
    for (i, act) in model.actuators.iter().enumerate() {
        if act.trntype != 0 {
            findings.push(
                Finding::new(
                    "H11a",
                    Status::Error,
                    "only joint transmissions are supported",
                )
                .with_value(format!("actuator {i}: trntype {}", act.trntype)),
            );
        }
        if act.target.is_none() {
            findings.push(
                Finding::new("H11a", Status::Error, "actuator target joint is missing")
                    .with_value(i),
            );
        }
    }

    // H20: joint limits need a valid solver reference.
    for (i, joint) in model.joints.iter().enumerate() {
        if joint.limited && joint.range[0] >= joint.range[1] {
            findings.push(
                Finding::new("H20", Status::Error, "limited joint has an empty range")
                    .with_value(i),
            );
        }
    }

    Report { scope, findings }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_model() -> EngineModel {
        EngineModel {
            robot: "test".into(),
            source: "test".into(),
            bodies: Vec::new(),
            joints: Vec::new(),
            dofs: Vec::new(),
            geoms: Vec::new(),
            pairs: Vec::new(),
            actuators: Vec::new(),
            options: crate::model::Options {
                timestep: 0.01,
                gravity: [0.0, 0.0, -9.81],
                integrator: 0,
                solver: 0,
                cone: 0,
                iterations: 100,
                ls_iterations: 50,
                tolerance: 1e-8,
                ls_tolerance: 0.01,
                impratio: 1.0,
                ccd_iterations: 0,
                disableflags: 0,
                enableflags: 0,
            },
            init_qpos: Vec::new(),
            foot_pairs: Vec::new(),
            foot_geoms: Vec::new(),
            com_body: String::new(),
            substeps_per_control_step: 1,
            mujoco_version: String::new(),
        }
    }

    #[test]
    fn empty_model_fails_the_body_check() {
        let report = check(&empty_model(), Scope::Forest);
        assert!(!report.ok());
        assert_eq!(report.errors().next().unwrap().code, "H6");
    }
}
