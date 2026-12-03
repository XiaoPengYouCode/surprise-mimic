use crate::{
    State,
    rotation::{cross, matrix, multiply, part, rotate, unit},
};
use anyhow::{Context, ensure};
use candle_core::{Device, Result, Tensor};
use mjcf_rs::{
    Model, Pose,
    body::JointType,
    glam::{DQuat, DVec3},
};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

#[derive(Clone)]
struct Step {
    column: u32,
    q0: f64,
    anchor: DVec3,
    axis: DVec3,
    offset: Pose,
}
impl Step {
    fn fixed(padding: u32, offset: Pose) -> Self {
        Self {
            column: padding,
            q0: 0.,
            anchor: DVec3::ZERO,
            axis: DVec3::ZERO,
            offset,
        }
    }
    fn constants(&self) -> Vec<f32> {
        let q = self.offset.rotation;
        let a = self.axis;
        let turned = q * DQuat::from_xyzw(a.x, a.y, a.z, 0.);
        let mut row = Vec::with_capacity(18);
        for v in [
            self.offset.translation + q * self.anchor,
            q * self.axis,
            -self.anchor,
        ] {
            row.extend(v.to_array());
        }
        for r in [q, turned] {
            row.extend([r.w, r.x, r.y, r.z]);
        }
        row.push(self.q0);
        row.into_iter().map(|x| x as f32).collect()
    }
}

struct Layer {
    columns: Tensor,
    constants: Tensor,
}

pub struct Kinematics {
    layers: Vec<Layer>,
    joints: usize,
    bodies: usize,
}

/// Link-origin poses and twists in world coordinates. Quaternions are wxyz.
#[derive(Clone)]
pub struct Bodies {
    pub position: Tensor,
    pub quaternion: Tensor,
    pub rotation: Tensor,
    pub linear_velocity: Tensor,
    pub angular_velocity: Tensor,
}
impl Kinematics {
    pub fn from_mjcf(
        path: &Path,
        joint_names: &[&str],
        body_names: &[&str],
        device: &Device,
    ) -> anyhow::Result<Self> {
        let model = Model::from_file(path).with_context(|| format!("load {}", path.display()))?;
        Self::from_model(&model, joint_names, body_names, device)
    }

    pub(crate) fn from_model(
        model: &Model,
        joint_names: &[&str],
        body_names: &[&str],
        device: &Device,
    ) -> anyhow::Result<Self> {
        let cols: BTreeMap<_, _> = joint_names
            .iter()
            .copied()
            .enumerate()
            .map(|(i, n)| (n, i))
            .collect();
        ensure!(cols.len() == joint_names.len(), "duplicate joint column");
        let rows = body_names
            .iter()
            .map(|name| {
                model
                    .body_id_by_name(name)
                    .with_context(|| format!("missing tracked body {name}"))
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let root = *rows.first().context("missing root body")?;
        let free = &model.bodies[root];
        ensure!(
            free.parent == Some(0)
                && free.body.joints.len() == 1
                && free.body.joints[0].type_ == JointType::Free,
            "first tracked body must have a free joint under the world"
        );
        let mut needed = BTreeSet::new();
        for &row in &rows {
            let mut id = row;
            while id != root && needed.insert(id) {
                id = model.bodies[id]
                    .parent
                    .context("tracked body outside root tree")?;
                ensure!(id != 0, "tracked body outside root tree");
            }
        }
        let padding = u32::try_from(joint_names.len())?;
        let mut paths = BTreeMap::from([(root, Vec::<Step>::new())]);
        for id in needed {
            let entry = &model.bodies[id];
            let mut path = paths
                .get(&entry.parent.context("missing parent")?)
                .context("disconnected body")?
                .clone();
            let mut offset = entry.body.pose;
            if entry.body.joints.is_empty() {
                path.push(Step::fixed(padding, offset));
            }
            for joint in &entry.body.joints {
                ensure!(
                    joint.type_ == JointType::Hinge,
                    "unsupported non-hinge below free root"
                );
                let name = joint.name.as_deref().context("unnamed hinge")?;
                let col = cols
                    .get(name)
                    .or_else(|| name.strip_suffix("_joint").and_then(|n| cols.get(n)))
                    .with_context(|| format!("no joint column for {name}"))?;
                let axis = DVec3::from_array(joint.axis)
                    .try_normalize()
                    .context("invalid hinge axis")?;
                path.push(Step {
                    column: u32::try_from(*col)?,
                    q0: joint.ref_,
                    axis,
                    anchor: DVec3::from_array(joint.pos),
                    offset,
                });
                offset = Pose::IDENTITY;
            }
            paths.insert(id, path);
        }
        let paths = rows
            .iter()
            .map(|row| paths.get(row).context("missing FK path"))
            .collect::<anyhow::Result<Vec<_>>>()?;
        let depth = paths
            .iter()
            .map(|p| p.len())
            .max()
            .context("empty FK tree")?;
        let identity = Step::fixed(padding, Pose::IDENTITY);
        let bodies = paths.len();
        let mut layers = Vec::with_capacity(depth);
        for i in 0..depth {
            let steps: Vec<_> = paths
                .iter()
                .map(|path| {
                    i.checked_sub(depth - path.len())
                        .map_or(&identity, |j| &path[j])
                })
                .collect();
            let columns =
                Tensor::from_vec(steps.iter().map(|s| s.column).collect(), bodies, device)?;
            let constants = Tensor::from_vec(
                steps.iter().flat_map(|s| s.constants()).collect(),
                (1, bodies, 18),
                device,
            )?;
            layers.push(Layer { columns, constants });
        }
        Ok(Self {
            joints: joint_names.len(),
            bodies,
            layers,
        })
    }

    pub fn world_frame_bodies(&self, state: &State) -> Result<Bodies> {
        let (batch, _) = state.rep.dims2()?;
        if state.aux.dims() != [batch, 7] || state.rep.dim(1)? != 10 + 2 * self.joints {
            candle_core::bail!("incompatible FK state");
        }
        let x = &state.rep;
        let qj = part(x, 10, self.joints)?.pad_with_zeros(1, 0, 1)?;
        let vj = part(x, 10 + self.joints, self.joints)?.pad_with_zeros(1, 0, 1)?;
        let mut position = Tensor::zeros((batch, self.bodies, 3), x.dtype(), x.device())?;
        let mut linear = position.clone();
        let mut angular = position.clone();
        let mut quaternion = Tensor::cat(
            &[position.narrow(2, 0, 1)?.ones_like()?, position.clone()],
            2,
        )?;
        for layer in &self.layers {
            let c = &layer.constants;
            let half = (qj
                .index_select(&layer.columns, 1)?
                .unsqueeze(2)?
                .broadcast_sub(&part(c, 17, 1)?)?
                * 0.5)?;
            let anchor = (&position + rotate(&quaternion, &part(c, 0, 3)?)?)?;
            let twist = rotate(&quaternion, &part(c, 3, 3)?)?
                .broadcast_mul(&vj.index_select(&layer.columns, 1)?.unsqueeze(2)?)?;
            let turn = (half.cos()?.broadcast_mul(&part(c, 9, 4)?)?
                + half.sin()?.broadcast_mul(&part(c, 13, 4)?)?)?;
            quaternion = multiply(&quaternion, &turn)?;
            position = (&anchor + rotate(&quaternion, &part(c, 6, 3)?)?)?;
            angular = (&angular + &twist)?;
            linear = (&linear + cross(&anchor, &twist)?)?;
        }
        let root = unit(&part(&state.aux, 3, 4)?)?.unsqueeze(1)?;
        let delta = rotate(&root, &position)?;
        let root_linear = rotate(&root, &part(x, 4, 3)?.unsqueeze(1)?)?;
        let root_angular = rotate(&root, &part(x, 7, 3)?.unsqueeze(1)?)?;
        let angular_velocity = root_angular.broadcast_add(&rotate(&root, &angular)?)?;
        let linear_velocity = (root_linear.broadcast_add(&rotate(&root, &linear)?)?
            + cross(&angular_velocity, &delta)?)?;
        let quaternion = multiply(&root, &quaternion)?;
        Ok(Bodies {
            position: part(&state.aux, 0, 3)?
                .unsqueeze(1)?
                .broadcast_add(&delta)?,
            rotation: matrix(&quaternion)?,
            quaternion,
            linear_velocity,
            angular_velocity,
        })
    }
}
