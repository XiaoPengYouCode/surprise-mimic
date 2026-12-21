//! The typed replacement for the generated `CONST_LAYOUT` blob.
//!
//! Field order and widths follow `nablaengine.forest_engine.source.CONST_LAYOUT`
//! and `constants()` exactly. Integers are written as `u32` (signed ints via
//! two's-complement bit cast); floats as their IEEE-754 bit patterns, so a
//! layout can be compared word-for-word with the upstream `constants.bin` blob.

use serde::{Deserialize, Serialize};
use surprise_model::{EngineModel, GeomType, JointType};

use crate::sparse::SparsePattern;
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
}

/// Pre-resolved collision pair descriptor consumed by forward/adjoint solvers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContactPairLayout {
    pub geom1: usize,
    pub geom2: usize,
    pub body1: usize,
    pub body2: usize,
    pub kind1: GeomType,
    pub kind2: GeomType,
    pub dim: i32,
    pub friction: [f32; 5],
    pub solref: [f32; 2],
    pub solimp: [f32; 5],
    pub margin: f32,
    pub gap: f32,
    /// Sorted unique DOF indices affecting this pair.
    pub dof_support: Vec<usize>,
}

/// Scratch, adjoint, and tape buffer sizes derived from model dimensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BufferLayout {
    pub nb: usize,
    pub nq: usize,
    pub nv: usize,
    pub nu: usize,
    pub ngeom: usize,
    pub npair: usize,
    pub maxcon: usize,
    pub max_depth: usize,
    pub ntri: usize,
    pub tape_words_per_substep: usize,
}

/// Model arrays in `CONST_LAYOUT` order plus derived contact & buffer tables.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Layout {
    pub robot: String,
    pub topology: Topology,
    pub nq: usize,
    pub nv: usize,
    pub nu: usize,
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
    /// Actuator index per DOF, or `-1` when unactuated (`DKC int c_act[NV]`).
    pub act: Vec<i32>,
    pub ctrlr: Vec<[f32; 2]>,
    pub dqadr: Vec<u32>,
    pub damp: Vec<f32>,
    pub gcomp: Vec<f32>,
    pub max_depth: usize,
    pub pairs: Vec<ContactPairLayout>,
    pub buffers: BufferLayout,
}

impl Layout {
    pub fn from_model(model: &EngineModel, com_body: &str) -> Result<Self, LayoutError> {
        let parents: Vec<usize> = model.bodies.iter().map(|body| body.parent).collect();
        let topology = Topology::new(&parents)?;
        let nb = model.bodies.len();
        let nq = model.init_qpos.len();
        let nv = model.dofs.len();
        let nu = model.actuators.len();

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
        let mut dqadr = vec![0u32; nv];
        let mut body_dofs = vec![Vec::new(); nb];

        for body in 1..nb {
            let info = &model.bodies[body];
            root[body] = topology.root_of()[body] as u32;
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
            axis[body] = if matches!(joint.kind, JointType::Free | JointType::Ball) {
                [0.0; 3]
            } else {
                joint.axis.map(|x| x as f32)
            };
            jtype[body] = match joint.kind {
                JointType::Free => 0,
                JointType::Hinge => 1,
                JointType::Slide => 2,
                JointType::Ball => 3,
            };
            let dof_width = match joint.kind {
                JointType::Free => 6,
                JointType::Ball => 3,
                JointType::Hinge | JointType::Slide => 1,
            };
            for k in 0..dof_width {
                let d = joint.dofadr + k;
                if d < nv {
                    body_dofs[body].push(d);
                    dqadr[d] = match joint.kind {
                        JointType::Free | JointType::Ball => (joint.qposadr + k) as u32,
                        JointType::Hinge | JointType::Slide => joint.qposadr as u32,
                    };
                }
            }
        }

        let mut kp = vec![0.0; nv];
        let mut kv = vec![0.0; nv];
        let mut kq = vec![0.0; nv];
        let mut frclim = vec![1e30; nv];
        let mut afrc = vec![1e30; nv];
        let mut act = vec![-1i32; nv];
        let mut ctrlr = vec![[-1e30, 1e30]; nv];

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
            act[dof] = a as i32;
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

        let armature: Vec<f32> = model.dofs.iter().map(|d| d.armature as f32).collect();
        let damp: Vec<f32> = model.dofs.iter().map(|d| d.damping as f32).collect();
        let max_depth = *topology.depths().iter().max().unwrap_or(&0);

        // Compute DOF parents & sparse pattern to build contact pair DOF support.
        let dof_parents = compute_dof_parents(&topology, &jtype, &dadr, nv);
        let sparse = SparsePattern::from_dof_parents(&dof_parents);

        let pairs: Vec<ContactPairLayout> = model
            .pairs
            .iter()
            .filter_map(|p| {
                let g1 = model.geoms.get(p.geom1)?;
                let g2 = model.geoms.get(p.geom2)?;
                let dof_support = sparse.pair_dof_support(&body_dofs, g1.body, g2.body);
                Some(ContactPairLayout {
                    geom1: p.geom1,
                    geom2: p.geom2,
                    body1: g1.body,
                    body2: g2.body,
                    kind1: g1.kind,
                    kind2: g2.kind,
                    dim: p.dim,
                    friction: p.friction.map(|x| x as f32),
                    solref: p.solref.map(|x| x as f32),
                    solimp: p.solimp.map(|x| x as f32),
                    margin: p.margin as f32,
                    gap: p.gap as f32,
                    dof_support,
                })
            })
            .collect();

        let maxcon = (pairs.len() * 4).clamp(16, 256);
        let ntri = nv * (nv + 1) / 2;
        let buffers = BufferLayout {
            nb,
            nq,
            nv,
            nu,
            ngeom: model.geoms.len(),
            npair: pairs.len(),
            maxcon,
            max_depth,
            ntri,
            // qpos + qvel + ctrl + qacc + contact records per substep.
            tape_words_per_substep: nq + nv + nu + nv + maxcon * 16,
        };

        Ok(Self {
            robot: model.robot.clone(),
            nq,
            nv,
            nu,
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
            max_depth,
            topology,
            pairs,
            buffers,
        })
    }

    /// DOF parents: each free root's 6 DOFs form a chain, and each hinge or
    /// slide DOF follows the last DOF of its parent body (supporting multi-tree
    /// forests as well as single-tree robots).
    pub fn dof_parents(&self) -> Vec<Option<usize>> {
        compute_dof_parents(&self.topology, &self.jtype, &self.dadr, self.nv)
    }

    /// General mass-matrix sparsity pattern (supports multi-tree and 64+ DOFs).
    pub fn sparse_pattern(&self) -> SparsePattern {
        SparsePattern::from_dof_parents(&self.dof_parents())
    }

    /// Deterministic 128-bit hex hash of the compiled constant words and
    /// contact pair layout, recorded in checkpoints to reject mismatches.
    pub fn layout_hash(&self) -> String {
        let mut h = Fnv128::new();
        h.write_str(&self.robot);
        h.write_u64(self.nq as u64);
        h.write_u64(self.nv as u64);
        h.write_u64(self.nu as u64);
        for w in self.constant_words() {
            h.write_u32(w);
        }
        h.write_u64(self.pairs.len() as u64);
        for p in &self.pairs {
            h.write_u64(p.geom1 as u64);
            h.write_u64(p.geom2 as u64);
            h.write_u64(p.body1 as u64);
            h.write_u64(p.body2 as u64);
            h.write_u32(p.dim as u32);
            for f in p.friction {
                h.write_u32(f.to_bits());
            }
            for s in p.solref {
                h.write_u32(s.to_bits());
            }
            for s in p.solimp {
                h.write_u32(s.to_bits());
            }
            h.write_u32(p.margin.to_bits());
            h.write_u32(p.gap.to_bits());
        }
        h.finish_hex()
    }

    /// The `CONST_LAYOUT` blob, as `u32` words.
    pub fn constant_words(&self) -> Vec<u32> {
        let mut out = Vec::new();
        let ints = |out: &mut Vec<u32>, xs: &[u32]| out.extend_from_slice(xs);
        let floats = |out: &mut Vec<u32>, xs: &[f32]| out.extend(xs.iter().map(|x| x.to_bits()));

        out.extend(self.topology.parents().iter().map(|&x| x as u32));
        out.extend(self.topology.depths().iter().map(|&x| x as u32));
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
        out.extend(self.act.iter().map(|&x| x as u32));
        for value in &self.ctrlr {
            floats(&mut out, value);
        }
        ints(&mut out, &self.dqadr);
        floats(&mut out, &self.damp);
        floats(&mut out, &self.gcomp);
        out
    }
}

/// Deterministic 128-bit hex hash of an [`EngineModel`].
pub fn model_hash(model: &EngineModel) -> String {
    let mut h = Fnv128::new();
    h.write_str(&model.robot);
    h.write_str(&model.com_body);
    h.write_u64(model.bodies.len() as u64);
    for b in &model.bodies {
        h.write_str(&b.name);
        h.write_u64(b.parent as u64);
        for v in b.pos {
            h.write_u64(v.to_bits());
        }
        for v in b.quat {
            h.write_u64(v.to_bits());
        }
        h.write_u64(b.mass.to_bits());
        for v in b.inertia {
            h.write_u64(v.to_bits());
        }
    }
    h.write_u64(model.joints.len() as u64);
    for j in &model.joints {
        h.write_str(&j.name);
        h.write_u32(j.kind as u32);
        h.write_u64(j.body as u64);
        for v in j.axis {
            h.write_u64(v.to_bits());
        }
    }
    h.write_u64(model.options.timestep.to_bits());
    h.write_u64(model.substeps_per_control_step as u64);
    h.finish_hex()
}

fn compute_dof_parents(
    topology: &Topology,
    jtype: &[u32],
    dadr: &[u32],
    nv: usize,
) -> Vec<Option<usize>> {
    let mut parents = vec![None; nv];
    let mut last_dof_of_body: Vec<Option<usize>> = vec![None; topology.body_count()];

    for body in 1..topology.body_count() {
        let start = dadr[body] as usize;
        if jtype[body] == 0 {
            for k in 0..6 {
                if start + k < nv {
                    parents[start + k] = if k > 0 { Some(start + k - 1) } else { None };
                    last_dof_of_body[body] = Some(start + k);
                }
            }
        } else if start < nv {
            let parent_body = topology.parents()[body];
            parents[start] = if parent_body == 0 {
                None
            } else {
                last_dof_of_body[parent_body]
            };
            last_dof_of_body[body] = Some(start);
        }
    }
    parents
}

/// Pure-Rust 128-bit FNV-1a hash for deterministic model/layout fingerprints.
struct Fnv128(u128);

impl Fnv128 {
    const OFFSET: u128 = 0x6c62272e07bb0142_62b821756295c58d;
    const PRIME: u128 = 0x0000000001000000_000000000000013b;

    fn new() -> Self {
        Self(Self::OFFSET)
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u128::from(b);
            self.0 = self.0.wrapping_mul(Self::PRIME);
        }
    }

    fn write_str(&mut self, s: &str) {
        self.write_u64(s.len() as u64);
        self.write_bytes(s.as_bytes());
    }

    fn write_u32(&mut self, v: u32) {
        self.write_bytes(&v.to_le_bytes());
    }

    fn write_u64(&mut self, v: u64) {
        self.write_bytes(&v.to_le_bytes());
    }

    fn finish_hex(self) -> String {
        format!("{:032x}", self.0)
    }
}
