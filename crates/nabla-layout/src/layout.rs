//! The typed replacement for the generated `CONST_LAYOUT` blob.
//!
//! Field order and widths follow `nablaengine.forest_engine.source.CONST_LAYOUT`
//! and `constants()` exactly. Integers are written as `u32`; floats as their
//! IEEE-754 bit patterns, so a layout can be compared with the upstream blob.

use nabla_model::{EngineModel, JointType};

use crate::cholesky::{CholeskyError, Schedule};
use crate::topology::{Topology, TopologyError};

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum LayoutError {
    #[error(transparent)]
    Topology(#[from] TopologyError),
    #[error("missing COM body {0:?}")]
    MissingComBody(String),
    #[error("body {body} references dof {dof}, but the model has {nv}")]
    DofOutOfRange { body: usize, dof: usize, nv: usize },
    #[error("body {body} references joint {joint}, but the model has {njnt}")]
    JointOutOfRange {
        body: usize,
        joint: usize,
        njnt: usize,
    },
    #[error(transparent)]
    Cholesky(#[from] CholeskyError),
}

/// Model arrays in `CONST_LAYOUT` order.
#[derive(Clone, Debug, PartialEq)]
pub struct Layout {
    pub topology: Topology,
    pub qadr: Vec<u32>,
    pub dadr: Vec<u32>,
    pub nchild: Vec<u32>,
    pub child: Vec<u32>,
    pub pos: Vec<[f32; 3]>,
    pub quat: Vec<[f32; 4]>,
    pub axis: Vec<[f32; 3]>,
    pub ipos: Vec<[f32; 3]>,
    pub iquat: Vec<[f32; 4]>,
    pub mass: Vec<f32>,
    pub inert: Vec<[f32; 3]>,
    pub gravity: [f32; 3],
    pub armature: Vec<f32>,
    pub nanc: Vec<u32>,
    pub anc: Vec<u32>,
    pub kp: Vec<f32>,
    pub kv: Vec<f32>,
    pub frclim: Vec<f32>,
    pub timestep: f32,
    pub torso: usize,
    pub jtype: Vec<u32>,
    pub root: Vec<u32>,
    pub kq: Vec<f32>,
    pub afrc: Vec<f32>,
    pub act: Vec<f32>,
    pub ctrlr: Vec<[f32; 2]>,
    pub dqadr: Vec<u32>,
    pub damp: Vec<f32>,
    pub gcomp: Vec<f32>,
    pub max_depth: usize,
}

impl Layout {
    pub fn from_model(model: &EngineModel, com_body: &str) -> Result<Self, LayoutError> {
        let parents: Vec<usize> = model.bodies.iter().map(|body| body.parent).collect();
        let topology = Topology::new(&parents)?;
        let nb = model.bodies.len();
        let nv = model.dofs.len();

        let torso = model
            .bodies
            .iter()
            .position(|body| body.name.split('/').next_back() == Some(com_body))
            .ok_or_else(|| LayoutError::MissingComBody(com_body.to_owned()))?;

        let mut qadr = vec![0u32; nb];
        let mut dadr = vec![0u32; nb];
        let mut axis = vec![[0.0; 3]; nb];
        let mut jtype = vec![0u32; nb];
        let mut root = vec![0u32; nb];
        for body in 1..nb {
            let info = &model.bodies[body];
            if info.jntnum == 0 {
                continue;
            }
            let joint = model
                .joints
                .get(info.jntadr)
                .ok_or(LayoutError::JointOutOfRange {
                    body,
                    joint: info.jntadr,
                    njnt: model.joints.len(),
                })?;
            if joint.dofadr >= nv {
                return Err(LayoutError::DofOutOfRange {
                    body,
                    dof: joint.dofadr,
                    nv,
                });
            }
            qadr[body] = joint.qposadr as u32;
            dadr[body] = joint.dofadr as u32;
            axis[body] = if joint.kind == JointType::Free {
                [0.0; 3]
            } else {
                joint.axis.map(|x| x as f32)
            };
            jtype[body] = match joint.kind {
                JointType::Free => 0,
                JointType::Hinge => 1,
                JointType::Slide => 2,
                JointType::Ball => {
                    return Err(LayoutError::Topology(TopologyError::Shape));
                }
            };
            let mut k = body;
            while parents[k] != 0 {
                k = parents[k];
            }
            root[body] = k as u32;
        }

        let mut kp = vec![0.0; nv];
        let mut kv = vec![0.0; nv];
        let mut kq = vec![0.0; nv];
        let mut frclim = vec![1e30; nv];
        let mut afrc = vec![1e30; nv];
        let mut act = vec![-1.0; nv];
        let mut ctrlr = vec![[-1e30, 1e30]; nv];
        let mut dqadr = vec![0u32; nv];

        for (a, actuator) in model.actuators.iter().enumerate() {
            let Some(target) = actuator.target else {
                continue;
            };
            let joint = &model.joints[target];
            if joint.dofadr >= nv {
                continue;
            }
            let dof = joint.dofadr;
            let gain = actuator.gainprm.first().copied().unwrap_or(0.0) as f32;
            let bias1 = actuator.biasprm.get(1).copied().unwrap_or(0.0) as f32;
            let bias2 = actuator.biasprm.get(2).copied().unwrap_or(0.0) as f32;
            kp[dof] = gain;
            kq[dof] = -bias1;
            kv[dof] = -bias2;
            act[dof] = a as f32;
            dqadr[dof] = joint.qposadr as u32;
            if actuator.ctrllimited {
                ctrlr[dof] = actuator.ctrlrange.map(|x| x as f32);
            }
            if actuator.forcelimited {
                afrc[dof] = actuator.forcerange[1] as f32;
            }
            if joint.actfrclimited {
                frclim[dof] = joint.actfrcrange[1] as f32;
            }
        }

        let armature = model.dofs.iter().map(|d| d.armature as f32).collect();
        let damp = model.dofs.iter().map(|d| d.damping as f32).collect();

        Ok(Self {
            qadr,
            dadr,
            nchild: topology
                .children()
                .iter()
                .map(|list| list.len() as u32)
                .collect(),
            child: topology.child_table().iter().map(|&x| x as u32).collect(),
            pos: model
                .bodies
                .iter()
                .map(|b| b.pos.map(|x| x as f32))
                .collect(),
            quat: model
                .bodies
                .iter()
                .map(|b| b.quat.map(|x| x as f32))
                .collect(),
            axis,
            ipos: model
                .bodies
                .iter()
                .map(|b| b.ipos.map(|x| x as f32))
                .collect(),
            iquat: model
                .bodies
                .iter()
                .map(|b| b.iquat.map(|x| x as f32))
                .collect(),
            mass: model.bodies.iter().map(|b| b.mass as f32).collect(),
            inert: model
                .bodies
                .iter()
                .map(|b| b.inertia.map(|x| x as f32))
                .collect(),
            gravity: model.options.gravity.map(|x| x as f32),
            armature,
            nanc: topology
                .ancestors()
                .iter()
                .map(|list| list.len() as u32)
                .collect(),
            anc: topology
                .ancestor_table()
                .iter()
                .map(|&x| x as u32)
                .collect(),
            kp,
            kv,
            frclim,
            timestep: model.options.timestep as f32,
            torso,
            jtype,
            root,
            kq,
            afrc,
            act,
            ctrlr,
            dqadr,
            damp,
            gcomp: model.bodies.iter().map(|b| b.gravcomp as f32).collect(),
            max_depth: *topology.depths().iter().max().unwrap_or(&0),
            topology,
        })
    }

    /// DOF parents: the six free-root DOFs form a chain, and each hinge or
    /// slide DOF follows the last DOF of its parent body.
    pub fn dof_parents(&self) -> Vec<Option<usize>> {
        let nv = self.dadr.len().max(self.armature.len());
        let mut parents = vec![None; nv];
        for body in 1..self.topology.body_count() {
            if self.jtype[body] == 0 {
                let start = self.dadr[body] as usize;
                for k in 0..6 {
                    if start + k < nv {
                        parents[start + k] = if k > 0 { Some(start + k - 1) } else { None };
                    }
                }
            } else {
                let dof = self.dadr[body] as usize;
                if dof >= nv {
                    continue;
                }
                let parent_body = self.topology.parents()[body];
                parents[dof] = if parent_body == 1 {
                    Some(5)
                } else if parent_body > 1 {
                    Some(self.dadr[parent_body] as usize)
                } else {
                    None
                };
            }
        }
        parents
    }

    pub fn schedule(&self) -> Result<Schedule, LayoutError> {
        Ok(Schedule::new(&self.dof_parents())?)
    }

    /// The `CONST_LAYOUT` blob, as `u32` words.
    pub fn constant_words(&self) -> Vec<u32> {
        let mut out = Vec::new();
        let ints = |out: &mut Vec<u32>, xs: &[u32]| out.extend_from_slice(xs);
        let floats = |out: &mut Vec<u32>, xs: &[f32]| out.extend(xs.iter().map(|x| x.to_bits()));

        ints(
            &mut out,
            self.topology
                .parents()
                .iter()
                .map(|&x| x as u32)
                .collect::<Vec<_>>()
                .as_slice(),
        );
        ints(
            &mut out,
            self.topology
                .depths()
                .iter()
                .map(|&x| x as u32)
                .collect::<Vec<_>>()
                .as_slice(),
        );
        ints(&mut out, &self.qadr);
        ints(&mut out, &self.dadr);
        ints(&mut out, &self.nchild);
        ints(&mut out, &self.child);
        for value in &self.pos {
            floats(&mut out, value);
        }
        for value in &self.quat {
            floats(&mut out, value);
        }
        for value in &self.axis {
            floats(&mut out, value);
        }
        for value in &self.ipos {
            floats(&mut out, value);
        }
        for value in &self.iquat {
            floats(&mut out, value);
        }
        floats(&mut out, &self.mass);
        for value in &self.inert {
            floats(&mut out, value);
        }
        floats(&mut out, &self.gravity);
        floats(&mut out, &self.armature);
        ints(&mut out, &self.nanc);
        ints(&mut out, &self.anc);
        floats(&mut out, &self.kp);
        floats(&mut out, &self.kv);
        floats(&mut out, &self.frclim);
        floats(&mut out, &[self.timestep, self.torso as f32]);
        ints(&mut out, &self.jtype);
        ints(&mut out, &self.root);
        floats(&mut out, &self.kq);
        floats(&mut out, &self.afrc);
        floats(&mut out, &self.act);
        for value in &self.ctrlr {
            floats(&mut out, value);
        }
        ints(&mut out, &self.dqadr);
        floats(&mut out, &self.damp);
        floats(&mut out, &self.gcomp);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nabla_model::{Actuator, Body, ContactPair, Dof, EngineModel, Geom, Joint, Options};

    fn body(name: &str, parent: usize, pos: [f64; 3], mass: f64) -> Body {
        Body {
            name: name.into(),
            parent,
            pos,
            quat: [1.0, 0.0, 0.0, 0.0],
            ipos: [0.0; 3],
            iquat: [1.0, 0.0, 0.0, 0.0],
            mass,
            inertia: [0.1, 0.1, 0.1],
            gravcomp: 0.0,
            jntnum: 1,
            jntadr: 0,
            dofnum: 1,
            dofadr: 0,
            geomnum: 0,
            geomadr: 0,
            rootid: 1,
            weldid: 1,
        }
    }

    fn joint(name: &str, kind: JointType, body: usize, qadr: usize, dadr: usize) -> Joint {
        Joint {
            name: name.into(),
            kind,
            body,
            qposadr: qadr,
            dofadr: dadr,
            axis: [0.0, 1.0, 0.0],
            pos: [0.0; 3],
            range: [-1.0, 1.0],
            limited: true,
            solref: [0.02, 1.0],
            solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
            margin: 0.0,
            stiffness: 0.0,
            actfrcrange: [-10.0, 10.0],
            actfrclimited: true,
        }
    }

    fn model() -> EngineModel {
        let mut world = body("world", 0, [0.0; 3], 0.0);
        world.jntnum = 0;
        world.jntadr = 0;
        world.dofnum = 0;
        world.dofadr = 0;
        let mut root = body("torso", 0, [0.0, 0.0, 1.0], 5.0);
        root.jntadr = 0;
        root.dofadr = 0;
        let mut child = body("thigh", 1, [0.0, 0.0, -0.4], 2.0);
        child.jntadr = 1;
        child.dofadr = 6;
        EngineModel {
            robot: "test".into(),
            source: "test".into(),
            bodies: vec![world, root, child],
            joints: vec![
                joint("root", JointType::Free, 1, 0, 0),
                joint("hip", JointType::Hinge, 2, 7, 6),
            ],
            dofs: (0..7)
                .map(|i| Dof {
                    body: if i < 6 { 1 } else { 2 },
                    joint: if i < 6 { 0 } else { 1 },
                    parent: if i == 0 { usize::MAX } else { i - 1 },
                    armature: 0.01,
                    damping: 0.1,
                    frictionloss: 0.0,
                    invweight0: [1.0, 1.0],
                    m0: 1.0,
                })
                .collect(),
            geoms: Vec::<Geom>::new(),
            pairs: Vec::<ContactPair>::new(),
            actuators: vec![Actuator {
                name: "hip_motor".into(),
                trntype: 0,
                target: Some(1),
                target_name: "hip".into(),
                dyntype: 0,
                gaintype: 0,
                biastype: 0,
                gainprm: vec![50.0],
                biasprm: vec![0.0, -50.0, -2.0],
                gear: [1.0; 6],
                ctrlrange: [-3.0, 3.0],
                ctrllimited: true,
                forcerange: [-40.0, 40.0],
                forcelimited: true,
            }],
            options: Options {
                timestep: 0.004,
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
            init_qpos: vec![0.0; 8],
            foot_pairs: Vec::new(),
            foot_geoms: Vec::new(),
            com_body: "torso".into(),
            substeps_per_control_step: 1,
            mujoco_version: "test".into(),
        }
    }

    #[test]
    fn layout_reads_the_actuator_and_ancestors() {
        let layout = Layout::from_model(&model(), "torso").unwrap();
        assert_eq!(layout.topology.body_count(), 3);
        assert_eq!(layout.topology.child_width(), 3);
        assert_eq!(layout.topology.ancestor_width(), 12);
        assert_eq!(layout.qadr[2], 7);
        assert_eq!(layout.dadr[2], 6);
        assert_eq!(layout.dqadr[6], 7);
        assert_eq!(layout.kp[6], 50.0);
        assert_eq!(layout.kq[6], 50.0);
        assert_eq!(layout.kv[6], 2.0);
        assert_eq!(layout.act[6], 0.0);
        assert_eq!(layout.ctrlr[6], [-3.0, 3.0]);
        assert_eq!(layout.frclim[6], 10.0);
        assert_eq!(layout.afrc[6], 40.0);
        assert_eq!(layout.nanc[2], 0);
        assert_eq!(layout.max_depth, 2);
        let schedule = layout.schedule().unwrap();
        assert_eq!(schedule.len(), 7);
        assert_eq!(schedule.leaves_first()[0], 6);
    }

    #[test]
    fn constant_words_follow_the_upstream_order() {
        let layout = Layout::from_model(&model(), "torso").unwrap();
        let words = layout.constant_words();
        // 3 bodies, 7 dofs, child_width 3, ancestor_width 12.
        let expected = 3
            + 3
            + 3
            + 3
            + 3
            + 9
            + 9
            + 12
            + 9
            + 9
            + 12
            + 3
            + 9
            + 3
            + 7
            + 3
            + 36
            + 7
            + 7
            + 7
            + 2
            + 3
            + 3
            + 7
            + 7
            + 7
            + 14
            + 7
            + 7
            + 3;
        assert_eq!(words.len(), expected);
        let gravity_at = 3 + 3 + 3 + 3 + 3 + 9 + 9 + 12 + 9 + 9 + 12 + 3 + 9;
        assert_eq!(
            words[gravity_at..gravity_at + 3],
            [0.0f32.to_bits(), 0.0f32.to_bits(), (-9.81f32).to_bits()]
        );
        let misc_at = gravity_at + 3 + 7 + 3 + 36 + 7 + 7 + 7;
        assert_eq!(words[misc_at], 0.004f32.to_bits());
        assert_eq!(words[misc_at + 1], 1.0f32.to_bits());
    }
}
