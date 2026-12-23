//! Supported-model checks, ported from NablaEngine's `model/capability.py`.
//!
//! Covers structural checks (body/joint/tree invariants), actuator models,
//! integrator/solver options, collision pair compatibility, contact parameters,
//! inertia/DOF parameters, and initial pose validity using the upstream codes.

use std::collections::HashSet;
use std::fmt;

use crate::model::{CameraProjection, EngineModel, GeomType, JointType};

/// MuJoCo disable flags relevant to capability checks (`mjtDisableBit`).
const MJDSBL_CONSTRAINT: i32 = 1 << 0;
const MJDSBL_EQUALITY: i32 = 1 << 1;
const MJDSBL_FRICTIONLOSS: i32 = 1 << 2;
const MJDSBL_LIMIT: i32 = 1 << 3;
const MJDSBL_CONTACT: i32 = 1 << 4;
const MJDSBL_PASSIVE: i32 = 1 << 5;
const MJDSBL_GRAVITY: i32 = 1 << 6;
const MJDSBL_CLAMPCTRL: i32 = 1 << 7;
const MJDSBL_WARMSTART: i32 = 1 << 8;
const MJDSBL_FILTERPARENT: i32 = 1 << 9;
const MJDSBL_ACTUATION: i32 = 1 << 10;
const MJDSBL_REFSAFE: i32 = 1 << 11;
const MJDSBL_EULERDAMP: i32 = 1 << 16;

/// MuJoCo enable flags relevant to capability checks (`mjtEnableBit`).
const MJENBL_OVERRIDE: i32 = 1 << 0;
const MJENBL_MULTICCD: i32 = 1 << 5;

/// Maximum bodies and DOFs for a single-warp straight-line Cholesky tree.
pub const SINGLE_WARP_MAX_BODIES: usize = 64;
pub const SINGLE_WARP_MAX_DOFS: usize = 64;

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

fn pair_supported(a: GeomType, b: GeomType) -> bool {
    let (a, b) = if (a as u8) <= (b as u8) {
        (a, b)
    } else {
        (b, a)
    };
    matches!(
        (a, b),
        (GeomType::Plane, GeomType::Sphere)
            | (GeomType::Plane, GeomType::Capsule)
            | (GeomType::Plane, GeomType::Ellipsoid)
            | (GeomType::Plane, GeomType::Box)
            | (GeomType::Plane, GeomType::Cylinder)
            | (GeomType::Plane, GeomType::Mesh)
            | (GeomType::Hfield, GeomType::Sphere)
            | (GeomType::Hfield, GeomType::Capsule)
            | (GeomType::Hfield, GeomType::Ellipsoid)
            | (GeomType::Hfield, GeomType::Cylinder)
            | (GeomType::Hfield, GeomType::Box)
            | (GeomType::Hfield, GeomType::Mesh)
            | (GeomType::Sphere, GeomType::Sphere)
            | (GeomType::Sphere, GeomType::Capsule)
            | (GeomType::Sphere, GeomType::Ellipsoid)
            | (GeomType::Sphere, GeomType::Cylinder)
            | (GeomType::Sphere, GeomType::Box)
            | (GeomType::Sphere, GeomType::Mesh)
            | (GeomType::Capsule, GeomType::Capsule)
            | (GeomType::Capsule, GeomType::Ellipsoid)
            | (GeomType::Capsule, GeomType::Cylinder)
            | (GeomType::Capsule, GeomType::Box)
            | (GeomType::Capsule, GeomType::Mesh)
            | (GeomType::Ellipsoid, GeomType::Ellipsoid)
            | (GeomType::Ellipsoid, GeomType::Cylinder)
            | (GeomType::Ellipsoid, GeomType::Box)
            | (GeomType::Ellipsoid, GeomType::Mesh)
            | (GeomType::Cylinder, GeomType::Cylinder)
            | (GeomType::Cylinder, GeomType::Box)
            | (GeomType::Cylinder, GeomType::Mesh)
            | (GeomType::Box, GeomType::Box)
            | (GeomType::Box, GeomType::Mesh)
            | (GeomType::Mesh, GeomType::Mesh)
            | (GeomType::Sphere, GeomType::BoxTerrain)
            | (GeomType::Capsule, GeomType::BoxTerrain)
            | (GeomType::Cylinder, GeomType::BoxTerrain)
            | (GeomType::Box, GeomType::BoxTerrain)
    )
}

/// Validate a compiled `EngineModel` against the supported model class.
///
/// The checks use the same codes as upstream `capability.py` so a failure can
/// be compared directly with upstream diagnostics.
pub fn check(model: &EngineModel, scope: Scope) -> Report {
    let mut findings = Vec::new();

    // H6: at least world + one body.
    if model.bodies.is_empty() {
        findings.push(Finding::new("H6", Status::Error, "model has no bodies"));
        return Report { scope, findings };
    }

    // H1: body and DOF capacity limits.
    if model.bodies.len() > SINGLE_WARP_MAX_BODIES {
        let status = match scope {
            Scope::Forest | Scope::Forward => Status::Warn,
            Scope::Engine | Scope::Kinematics => Status::Error,
        };
        findings.push(
            Finding::new(
                "H1",
                status,
                "body count exceeds single-warp limit (64); sparse layout required",
            )
            .with_value(model.bodies.len()),
        );
    }
    if model.dofs.len() > SINGLE_WARP_MAX_DOFS {
        let status = match scope {
            Scope::Forest | Scope::Forward => Status::Warn,
            Scope::Engine | Scope::Kinematics => Status::Error,
        };
        findings.push(
            Finding::new(
                "H1",
                status,
                "DOF count exceeds single-warp limit (64); sparse Cholesky required",
            )
            .with_value(model.dofs.len()),
        );
    }

    // H9 & H6: parent-before-child ordering and tree root topology.
    let mut tree_roots = Vec::new();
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
        if body.parent == 0 {
            tree_roots.push(i);
        }
        if body.rootid >= model.bodies.len() || body.rootid != model.bodies[body.rootid].rootid {
            findings
                .push(Finding::new("H6", Status::Error, "inconsistent body rootid").with_value(i));
        }
    }
    if tree_roots.is_empty() {
        findings.push(Finding::new(
            "H6",
            Status::Error,
            "model has no non-world root body",
        ));
    } else if tree_roots.len() > 1 && !matches!(scope, Scope::Forest | Scope::Forward) {
        findings.push(
            Finding::new("H6", Status::Error, "multiple kinematic roots")
                .with_value(tree_roots.len()),
        );
    }

    // H7 & H8: joint structure per body and joint origin offset.
    for (i, body) in model.bodies.iter().enumerate().skip(1) {
        if body.jntnum != 1 {
            findings.push(
                Finding::new(
                    "H7",
                    Status::Error,
                    "every body after the world must have exactly one joint (run fusestatic for fixed bodies)",
                )
                .with_value(format!("body {i} ({}) has {} joints", body.name, body.jntnum)),
            );
            continue;
        }
        match model.joints.get(body.jntadr) {
            Some(j)
                if body.parent == 0
                    && matches!(
                        j.kind,
                        JointType::Free | JointType::Ball | JointType::Hinge | JointType::Slide
                    ) =>
            {
                if j.kind != JointType::Free {
                    findings.push(
                        Finding::new(
                            "H7",
                            Status::Warn,
                            "fixed-base root joint (ball/hinge/slide on world child)",
                        )
                        .with_value(format!("body {i}: {:?}", j.kind)),
                    );
                }
            }
            Some(j)
                if body.parent != 0
                    && matches!(
                        j.kind,
                        JointType::Ball | JointType::Hinge | JointType::Slide
                    ) => {}
            Some(j) => findings.push(
                Finding::new(
                    "H7",
                    Status::Error,
                    "only free root and ball/hinge/slide joints are supported",
                )
                .with_value(format!("body {i}: {:?}", j.kind)),
            ),
            None => findings.push(
                Finding::new("H7", Status::Error, "joint address is out of range").with_value(i),
            ),
        }
        if let Some(j) = model.joints.get(body.jntadr) {
            if !matches!(j.kind, JointType::Free | JointType::Ball)
                && j.pos.iter().any(|&v| v.abs() > 1e-9)
            {
                findings.push(
                    Finding::new(
                        "H8",
                        Status::Warn,
                        "non-zero joint offset in body frame; kernel assumes joint origin at body frame",
                    )
                    .with_value(format!("joint {} pos={:?}", j.name, j.pos)),
                );
            }
            if matches!(j.kind, JointType::Hinge | JointType::Slide) {
                let axis_norm =
                    (j.axis[0] * j.axis[0] + j.axis[1] * j.axis[1] + j.axis[2] * j.axis[2]).sqrt();
                if (axis_norm - 1.0).abs() > 1e-4 {
                    findings.push(
                        Finding::new("H8", Status::Error, "joint axis must be a unit vector")
                            .with_value(format!("joint {} norm={axis_norm:.6}", j.name)),
                    );
                }
            }
        }
    }

    let free_roots = model
        .joints
        .iter()
        .filter(|j| j.kind == JointType::Free)
        .count();
    if free_roots == 0 && !matches!(scope, Scope::Forest | Scope::Forward) {
        findings.push(
            Finding::new("H6", Status::Error, "expected at least one free root joint")
                .with_value(free_roots),
        );
    }

    // H14a: accepted collision primitives.
    for (i, geom) in model.geoms.iter().enumerate() {
        let supported = matches!(
            geom.kind,
            GeomType::Plane
                | GeomType::Hfield
                | GeomType::Sphere
                | GeomType::Capsule
                | GeomType::Ellipsoid
                | GeomType::Box
                | GeomType::Cylinder
                | GeomType::Mesh
                | GeomType::BoxTerrain
        );
        if !supported && !geom.is_visual() {
            findings.push(
                Finding::new("H14a", Status::Error, "unsupported collision geom type")
                    .with_value(format!("geom {i}: {:?}", geom.kind)),
            );
        }
        if geom.kind == GeomType::BoxTerrain && !geom.is_visual() {
            if geom.body != 0 {
                findings.push(
                    Finding::new(
                        "H14a",
                        Status::Error,
                        "box_terrain geom must be attached to static world body 0",
                    )
                    .with_value(format!("geom {i}: body={}", geom.body)),
                );
            }
            match usize::try_from(geom.dataid)
                .ok()
                .and_then(|id| model.box_terrains.get(id))
            {
                None => {
                    findings.push(
                        Finding::new(
                            "H14a",
                            Status::Error,
                            "box_terrain geom references an invalid box_terrains dataid",
                        )
                        .with_value(format!("geom {i}: dataid={}", geom.dataid)),
                    );
                }
                Some(bt) => {
                    let expected_ptr = bt.nx.saturating_mul(bt.ny).saturating_add(1);
                    if bt.cell_ptr.len() != expected_ptr {
                        findings.push(
                            Finding::new(
                                "H14a",
                                Status::Error,
                                "box_terrain CSR cell_ptr length must equal nx * ny + 1",
                            )
                            .with_value(format!(
                                "geom {i}: cell_ptr.len()={} expected={expected_ptr}",
                                bt.cell_ptr.len()
                            )),
                        );
                    }
                }
            }
        }
    }

    // H15, H14b, H16, H17: explicit contact pairs and contact parameters.
    if !model.pairs.is_empty() {
        for (i, pair) in model.pairs.iter().enumerate() {
            if pair.geom1 >= model.geoms.len() || pair.geom2 >= model.geoms.len() {
                findings.push(
                    Finding::new("H15", Status::Error, "pair references an unknown geom")
                        .with_value(i),
                );
                continue;
            }
            let g1 = &model.geoms[pair.geom1];
            let g2 = &model.geoms[pair.geom2];
            if !pair_supported(g1.kind, g2.kind) {
                findings.push(
                    Finding::new(
                        "H14b",
                        Status::Error,
                        "unsupported collision pair geom combination",
                    )
                    .with_value(format!("pair {i}: {:?} vs {:?}", g1.kind, g2.kind)),
                );
            }
            for &(gi, g) in &[(pair.geom1, g1), (pair.geom2, g2)] {
                if g.kind == GeomType::BoxTerrain
                    && usize::try_from(g.dataid)
                        .map(|id| id >= model.box_terrains.len())
                        .unwrap_or(true)
                {
                    findings.push(
                        Finding::new(
                            "H14a",
                            Status::Error,
                            "box_terrain geom references an invalid box_terrains dataid",
                        )
                        .with_value(format!("pair {i} geom {gi}: dataid={}", g.dataid)),
                    );
                }
            }
            if !matches!(pair.dim, 1 | 3 | 4 | 6) {
                findings.push(
                    Finding::new("H16", Status::Error, "invalid contact condim")
                        .with_value(format!("pair {i}: condim={}", pair.dim)),
                );
            } else if pair.dim > 3 && model.options.cone == 0 {
                findings.push(
                    Finding::new(
                        "H16",
                        Status::Warn,
                        "condim > 3 with pyramidal cone; torsional/rolling rows clamp to condim=3 in locomotion mode",
                    )
                    .with_value(format!("pair {i}: condim={}", pair.dim)),
                );
            }
            let sr = pair.solref;
            let solref_valid = (sr[0] > 0.0 && sr[1] >= 0.0) || (sr[0] < 0.0 && sr[1] <= 0.0);
            if !solref_valid || !sr[0].is_finite() || !sr[1].is_finite() {
                findings.push(
                    Finding::new("H17", Status::Error, "invalid contact solref")
                        .with_value(format!("pair {i}: solref={sr:?}")),
                );
            }
            let si = pair.solimp;
            let solimp_valid = si.iter().all(|v| v.is_finite())
                && si[0] >= 0.0
                && si[0] <= 1.0
                && si[1] >= 0.0
                && si[1] <= 1.0
                && si[2] >= 0.0;
            if !solimp_valid {
                findings.push(
                    Finding::new("H17", Status::Error, "invalid contact solimp")
                        .with_value(format!("pair {i}: solimp={si:?}")),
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

    // H11a, H11b, H11c, H11d: actuator checks.
    let mut seen_targets = HashSet::new();
    for (i, act) in model.actuators.iter().enumerate() {
        let is_tendon = act.trntype == 3;
        if act.trntype != 0 && !(is_tendon && matches!(scope, Scope::Forest | Scope::Forward)) {
            findings.push(
                Finding::new(
                    "H11a",
                    Status::Error,
                    "only joint (and tendon in forest scope) transmissions are supported",
                )
                .with_value(format!("actuator {i}: trntype {}", act.trntype)),
            );
        }
        if is_tendon {
            match act.tendon_target {
                Some(t) if t < model.tendons.len() => {}
                _ => findings.push(
                    Finding::new("H11a", Status::Error, "actuator target tendon out of range")
                        .with_value(i),
                ),
            }
        } else {
            match act.target {
                None => {
                    findings.push(
                        Finding::new("H11a", Status::Error, "actuator target joint is missing")
                            .with_value(i),
                    );
                }
                Some(target) => {
                    if target >= model.joints.len() {
                        findings.push(
                            Finding::new(
                                "H11a",
                                Status::Error,
                                "actuator target joint out of range",
                            )
                            .with_value(format!("actuator {i}: joint {target}")),
                        );
                    } else if !seen_targets.insert(target) {
                        findings.push(
                            Finding::new(
                                "H11d",
                                Status::Error,
                                "multiple actuators target the same joint",
                            )
                            .with_value(format!("actuator {i}: joint {target}")),
                        );
                    }
                }
            }
        }
        // H11b: dyntype (0 = none, 4 = muscle in forest scope).
        if act.dyntype != 0
            && !(act.dyntype == 4 && matches!(scope, Scope::Forest | Scope::Forward))
        {
            findings.push(
                Finding::new(
                    "H11b",
                    Status::Error,
                    "stateful actuator dynamics (dyntype != 0) are not supported",
                )
                .with_value(format!("actuator {i}: dyntype={}", act.dyntype)),
            );
        }
        // H11c: gaintype (0 = fixed, 1 = affine, 2 = muscle) and biastype (0 = none, 1 = affine, 2 = muscle).
        let gain_ok = matches!(act.gaintype, 0 | 1)
            || (act.gaintype == 2 && matches!(scope, Scope::Forest | Scope::Forward));
        if !gain_ok {
            findings.push(
                Finding::new(
                    "H11c",
                    Status::Error,
                    "unsupported actuator gaintype (only fixed/affine/muscle supported)",
                )
                .with_value(format!("actuator {i}: gaintype={}", act.gaintype)),
            );
        }
        let bias_ok = matches!(act.biastype, 0 | 1)
            || (act.biastype == 2 && matches!(scope, Scope::Forest | Scope::Forward));
        if !bias_ok {
            findings.push(
                Finding::new(
                    "H11c",
                    Status::Error,
                    "unsupported actuator biastype (only none/affine/muscle supported)",
                )
                .with_value(format!("actuator {i}: biastype={}", act.biastype)),
            );
        }
        // H11d: gear check.
        if act.gear[0].abs() < 1e-12 || !act.gear[0].is_finite() {
            findings.push(
                Finding::new(
                    "H11d",
                    Status::Error,
                    "actuator gear[0] must be finite and non-zero",
                )
                .with_value(format!("actuator {i}: gear={:?}", act.gear)),
            );
        } else if (act.gear[0] - 1.0).abs() > 1e-6 {
            findings.push(
                Finding::new(
                    "H11d",
                    Status::Warn,
                    "non-unit actuator gear; ensure gain/bias/force limits are scaled",
                )
                .with_value(format!("actuator {i}: gear={}", act.gear[0])),
            );
        }
    }

    // H12: integrator (0 = Euler, 3 = implicitfast; 1 = RK4, 2 = implicit).
    match model.options.integrator {
        0 | 3 => {}
        other => {
            findings.push(
                Finding::new(
                    "H12",
                    Status::Warn,
                    "integrator is not Euler (0) or implicitfast (3); engine uses semi-implicit Euler",
                )
                .with_value(other),
            );
        }
    }

    // H13: solver (0 = PGS, 1 = CG, 2 = Newton) and cone (0 = pyramidal, 1 = elliptic).
    if !matches!(model.options.solver, 0..=2) {
        findings.push(
            Finding::new("H13", Status::Error, "unknown MuJoCo solver enum")
                .with_value(model.options.solver),
        );
    }
    if !matches!(model.options.cone, 0 | 1) {
        findings.push(
            Finding::new("H13", Status::Error, "unknown friction cone type")
                .with_value(model.options.cone),
        );
    }

    // H19: body masses/inertias and DOF parameters.
    for (i, body) in model.bodies.iter().enumerate().skip(1) {
        if !body.mass.is_finite() || body.mass <= 0.0 {
            findings.push(
                Finding::new(
                    "H19",
                    Status::Error,
                    "non-world body must have positive mass",
                )
                .with_value(format!("body {i} ({}): mass={}", body.name, body.mass)),
            );
        }
        if body.inertia.iter().any(|&v| !v.is_finite() || v < 0.0) {
            findings.push(
                Finding::new(
                    "H19",
                    Status::Error,
                    "body inertia must be finite and non-negative",
                )
                .with_value(format!(
                    "body {i} ({}): inertia={:?}",
                    body.name, body.inertia
                )),
            );
        }
    }
    for (i, dof) in model.dofs.iter().enumerate() {
        if !dof.armature.is_finite() || dof.armature < 0.0 {
            findings.push(
                Finding::new("H19", Status::Error, "negative or non-finite DOF armature")
                    .with_value(format!("dof {i}: {}", dof.armature)),
            );
        }
        if !dof.damping.is_finite() || dof.damping < 0.0 {
            findings.push(
                Finding::new("H19", Status::Error, "negative or non-finite DOF damping")
                    .with_value(format!("dof {i}: {}", dof.damping)),
            );
        }
        if dof.frictionloss > 0.0 {
            findings.push(
                Finding::new(
                    "H19",
                    Status::Info,
                    "DOF frictionloss > 0; check whether frictionloss disable flag is intended",
                )
                .with_value(format!("dof {i}: {}", dof.frictionloss)),
            );
            break; // Emit once to keep report concise.
        }
    }

    // H20: joint limits need a valid range.
    for (i, joint) in model.joints.iter().enumerate() {
        if joint.limited && joint.range[0] >= joint.range[1] {
            findings.push(
                Finding::new("H20", Status::Error, "limited joint has an empty range")
                    .with_value(i),
            );
        }
    }

    // H22: timestep & gravity validity.
    if !model.options.timestep.is_finite() || model.options.timestep <= 0.0 {
        findings.push(
            Finding::new("H22", Status::Error, "timestep must be positive and finite")
                .with_value(model.options.timestep),
        );
    }
    if model.options.gravity.iter().any(|g| !g.is_finite()) {
        findings.push(
            Finding::new("H22", Status::Error, "gravity vector must be finite")
                .with_value(format!("{:?}", model.options.gravity)),
        );
    }

    // H24: disableflags / enableflags checks.
    let df = model.options.disableflags;
    if (df & MJDSBL_CONTACT) != 0 && !model.pairs.is_empty() {
        findings.push(Finding::new(
            "H24",
            Status::Warn,
            "MJDSBL_CONTACT is set despite explicit contact pairs",
        ));
    }
    let known_disable = MJDSBL_CONSTRAINT
        | MJDSBL_EQUALITY
        | MJDSBL_FRICTIONLOSS
        | MJDSBL_LIMIT
        | MJDSBL_CONTACT
        | MJDSBL_PASSIVE
        | MJDSBL_GRAVITY
        | MJDSBL_CLAMPCTRL
        | MJDSBL_WARMSTART
        | MJDSBL_FILTERPARENT
        | MJDSBL_ACTUATION
        | MJDSBL_REFSAFE
        | MJDSBL_EULERDAMP;
    if (df & !known_disable) != 0 {
        findings.push(
            Finding::new("H24", Status::Info, "additional MuJoCo disableflags set")
                .with_value(format!("0x{df:x}")),
        );
    }
    let ef = model.options.enableflags;
    if (ef & MJENBL_OVERRIDE) != 0 {
        findings.push(Finding::new(
            "H24",
            Status::Warn,
            "MJENBL_OVERRIDE contact override flag is not modeled by the engine",
        ));
    }
    if (ef & MJENBL_MULTICCD) != 0 {
        findings.push(Finding::new(
            "H24",
            Status::Info,
            "MJENBL_MULTICCD enabled in source XML",
        ));
    }

    // H25: init_qpos length and free-joint quaternion sanity.
    let expected_nq: usize = model
        .joints
        .iter()
        .map(|j| match j.kind {
            JointType::Free => 7,
            JointType::Ball => 4,
            JointType::Hinge | JointType::Slide => 1,
        })
        .sum();
    if model.init_qpos.len() != expected_nq {
        findings.push(
            Finding::new(
                "H25",
                Status::Error,
                "init_qpos length does not match sum of joint widths",
            )
            .with_value(format!(
                "got {}, expected {expected_nq}",
                model.init_qpos.len()
            )),
        );
    } else {
        for joint in &model.joints {
            if joint.kind == JointType::Free && joint.qposadr + 7 <= model.init_qpos.len() {
                let q = &model.init_qpos[joint.qposadr + 3..joint.qposadr + 7];
                let norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
                if (norm - 1.0).abs() > 1e-3 {
                    findings.push(
                        Finding::new(
                            "H25",
                            Status::Error,
                            "init_qpos free-joint quaternion is not unit length",
                        )
                        .with_value(format!("joint {} norm={norm:.6}", joint.name)),
                    );
                }
            }
        }
    }

    for (i, cam) in model.cameras.iter().enumerate() {
        if cam.body >= model.bodies.len() {
            findings.push(
                Finding::new("H26", Status::Error, "camera body index is out of range")
                    .with_value(format!("camera {i} ({}): body {}", cam.name, cam.body)),
            );
        }
        if let Some(tb) = cam.target_body
            && tb >= model.bodies.len()
        {
            findings.push(
                Finding::new(
                    "H26",
                    Status::Error,
                    "camera target_body index is out of range",
                )
                .with_value(format!("camera {i} ({}): target_body {tb}", cam.name)),
            );
        }
        if !cam.pos.iter().all(|v| v.is_finite()) {
            findings.push(
                Finding::new("H26", Status::Error, "camera pos must be finite")
                    .with_value(format!("camera {i} ({}): pos={:?}", cam.name, cam.pos)),
            );
        }
        let q_finite = cam.quat.iter().all(|v| v.is_finite());
        let q_norm = (cam.quat[0] * cam.quat[0]
            + cam.quat[1] * cam.quat[1]
            + cam.quat[2] * cam.quat[2]
            + cam.quat[3] * cam.quat[3])
            .sqrt();
        if !q_finite || (q_norm - 1.0).abs() > 1e-3 {
            findings.push(
                Finding::new(
                    "H26",
                    Status::Error,
                    "camera quat must be finite and unit length",
                )
                .with_value(format!("camera {i} ({}): norm={q_norm:.6}", cam.name)),
            );
        }
        if !cam.fovy.is_finite()
            || cam.fovy <= 0.0
            || (cam.projection == CameraProjection::Perspective && cam.fovy >= 180.0)
        {
            findings.push(
                Finding::new(
                    "H26",
                    Status::Error,
                    "camera fovy must be finite, positive, and < 180 for perspective projection",
                )
                .with_value(format!("camera {i} ({}): fovy={}", cam.name, cam.fovy)),
            );
        }
    }

    Report { scope, findings }
}
