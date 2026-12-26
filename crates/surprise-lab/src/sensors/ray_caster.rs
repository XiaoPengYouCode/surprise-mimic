use crate::scene::{RigidObjectCfg, RigidObjectShape};
use crate::sensors::patterns::{
    CompiledRayPattern, RayPatternCfg, compile_pattern, convention_to_opengl_quat,
};
use crate::sensors::sensor_cfg::{
    CameraDataType, DepthClippingBehavior, RayAlignment, RayCasterCameraCfg, RayCasterCfg,
    RayCasterTarget,
};
use crate::terrains::{GeneratedTerrain, TerrainGeometry};
use crate::utils::geometry::{multiply, rotate, yaw};
use crate::{Error, Result};
use burn::tensor::{Bool, Device, Int, Tensor, TensorData};
use std::sync::Arc;
use surprise_engine::{
    RayFilter, RayGeom, RayPose, RenderContext, RenderContextCfg, rays, transform_rays,
};
use surprise_kernel::random::{Key, Keys};
use surprise_model::{GeomType, HFieldData, MeshData};

fn normalize_quat_arr(q: [f32; 4]) -> [f32; 4] {
    let n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if n2 > 1e-12 {
        let inv = n2.sqrt().recip();
        [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
    } else {
        [1.0, 0.0, 0.0, 0.0]
    }
}

pub(crate) fn quat_mul_arr(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

pub(crate) fn match_device<const D: usize>(t: Tensor<D>, target: &Device) -> Tensor<D> {
    if t.device() == *target {
        t
    } else if t.device() == target.clone().without_autodiff() {
        t.autodiff()
    } else if t.device().without_autodiff() == *target {
        t.inner()
    } else {
        t.to_device(target)
    }
}

pub(crate) fn detach_keep_device<const D: usize>(t: &Tensor<D>) -> Tensor<D> {
    let dev = t.device();
    match_device(t.clone().inner(), &dev)
}

fn splice_mask_tensor<const D: usize>(
    mask: &Tensor<D, Bool>,
    reset: &Tensor<D>,
    current: &Tensor<D>,
) -> Tensor<D> {
    current
        .clone()
        .mask_where(mask.clone().expand(current.dims()), reset.clone())
}

fn target_to_filter(target: RayCasterTarget, max_dist: f32, compute_normal: bool) -> RayFilter {
    let geomgroup = match target {
        RayCasterTarget::TerrainAndStatic => Some([true, true, false, false, false, false]),
        RayCasterTarget::All => None,
        RayCasterTarget::StaticOnly => Some([false, true, false, false, false, false]),
        RayCasterTarget::Groups(groups) => Some(groups),
    };
    RayFilter {
        geomgroup,
        flg_static: true,
        max_dist,
        compute_normal,
    }
}

fn validate_pose_inputs(
    body_pos_w: &Tensor<2>,
    body_quat_w: &Tensor<2>,
    drift_w: Option<&Tensor<2>>,
    rot_offset_w: Option<&Tensor<2>>,
    context: &'static str,
) -> Result<usize> {
    let [np, p3] = body_pos_w.dims();
    let [nq, q4] = body_quat_w.dims();
    if np == 0 || p3 != 3 || nq != np || q4 != 4 {
        return Err(Error::ShapeMismatch {
            context,
            expected: "[N>0, 3] and [N>0, 4]".into(),
            actual: format!("pos={:?}, quat={:?}", body_pos_w.dims(), body_quat_w.dims()),
        });
    }
    if let Some(d) = drift_w
        && d.dims() != [np, 3]
    {
        return Err(Error::ShapeMismatch {
            context,
            expected: format!("[{np}, 3]"),
            actual: format!("drift={:?}", d.dims()),
        });
    }
    if let Some(r) = rot_offset_w
        && r.dims() != [np, 4]
    {
        return Err(Error::ShapeMismatch {
            context,
            expected: format!("[{np}, 4]"),
            actual: format!("rot_offset={:?}", r.dims()),
        });
    }
    Ok(np)
}

fn make_bodyexclude(
    exclude_self_body: bool,
    exclude_body: Option<i32>,
    device: &Device,
) -> Option<Tensor<1, Int>> {
    if !exclude_self_body {
        return None;
    }
    let body = exclude_body?;
    if body < 0 {
        return None;
    }
    Some(Tensor::<1, Int>::from_data(
        TensorData::new(vec![body], [1]),
        device,
    ))
}

#[allow(clippy::too_many_arguments)]
fn compute_world_rays(
    body_pos_w: &Tensor<2>,
    body_quat_w: &Tensor<2>,
    drift_w: Option<&Tensor<2>>,
    rot_offset_w: Option<&Tensor<2>>,
    offset_pos: &Tensor<2>,
    offset_quat: &Tensor<2>,
    alignment: RayAlignment,
    pattern: &CompiledRayPattern,
    base_dev: &Device,
) -> Result<(Tensor<2>, Tensor<2>, Tensor<3>, Tensor<3>)> {
    let [n, _] = body_pos_w.dims();
    let bpos = match_device(body_pos_w.clone().inner(), base_dev);
    let bquat_raw = match_device(body_quat_w.clone().inner(), base_dev);
    let bquat = bquat_raw.clone() / bquat_raw.square().sum_dim(1).clamp_min(1e-40).sqrt();
    let mut pos_w = bpos + rotate(&bquat, offset_pos);
    if let Some(drift) = drift_w {
        pos_w = pos_w + match_device(drift.clone().inner(), base_dev);
    }
    let local_quat = match rot_offset_w {
        Some(rot) => {
            let rq_raw = match_device(rot.clone().inner(), base_dev);
            let rq = rq_raw.clone() / rq_raw.square().sum_dim(1).clamp_min(1e-40).sqrt();
            multiply(&rq, offset_quat)
        }
        None => offset_quat.clone(),
    };
    let quat_w = match alignment {
        RayAlignment::Base => multiply(&bquat, &local_quat),
        RayAlignment::Yaw => multiply(&yaw(&bquat), &local_quat),
        RayAlignment::World => {
            if local_quat.dims()[0] == 1 {
                local_quat.repeat_dim(0, n)
            } else {
                local_quat
            }
        }
    };
    let (pnt, vec) = transform_rays(
        &pos_w,
        &quat_w,
        &pattern.ray_starts,
        &pattern.ray_directions,
        pattern.zero_starts,
    )
    .map_err(|err| Error::Backend(Box::new(err)))?;
    Ok((pos_w, quat_w, pnt, vec))
}

fn apply_clipping(
    dist: Tensor<2>,
    invalid: &Tensor<2, Bool>,
    max_distance: f32,
    behavior: DepthClippingBehavior,
) -> Tensor<2> {
    match behavior {
        DepthClippingBehavior::Max => dist.mask_fill(invalid.clone(), max_distance),
        DepthClippingBehavior::Zero => dist.mask_fill(invalid.clone(), 0.0),
        DepthClippingBehavior::None => dist.mask_fill(invalid.clone(), f32::INFINITY),
    }
}

fn finalize_depth(
    raw: Tensor<2>,
    miss: &Tensor<2, Bool>,
    too_close: Option<&Tensor<2, Bool>>,
    noise: Option<&Tensor<2>>,
    dropout: Option<&Tensor<2, Bool>>,
    max_distance: f32,
    behavior: DepthClippingBehavior,
) -> Tensor<2> {
    let noisy = match noise {
        Some(eps) => {
            let d = raw + eps.clone();
            match behavior {
                DepthClippingBehavior::None => d.clamp_min(0.0),
                DepthClippingBehavior::Max | DepthClippingBehavior::Zero => {
                    d.clamp(0.0, max_distance)
                }
            }
        }
        None => raw,
    };
    let clipped = apply_clipping(noisy, miss, max_distance, behavior);
    let near_masked = match too_close {
        Some(mask) => clipped.mask_fill(mask.clone(), 0.0),
        None => clipped,
    };
    match dropout {
        Some(mask) => near_masked.mask_fill(mask.clone(), 0.0),
        None => near_masked,
    }
}

fn merge_subset_tensor<const D: usize>(
    cur: &Tensor<D>,
    sub: &Tensor<D>,
    gather_idx: &Tensor<1, Int>,
) -> Tensor<D> {
    Tensor::cat(vec![cur.clone(), sub.clone()], 0).select(0, gather_idx.clone())
}

#[derive(Clone)]
pub struct RayCasterData {
    pub pos_w: Tensor<2>,
    pub quat_w: Tensor<2>,
    pub ray_hits_w: Tensor<3>,
    pub distances: Tensor<2>,
    pub normals_w: Option<Tensor<3>>,
}

impl RayCasterData {
    #[must_use]
    pub fn detached(&self) -> Self {
        Self {
            pos_w: detach_keep_device(&self.pos_w),
            quat_w: detach_keep_device(&self.quat_w),
            ray_hits_w: detach_keep_device(&self.ray_hits_w),
            distances: detach_keep_device(&self.distances),
            normals_w: self.normals_w.as_ref().map(detach_keep_device),
        }
    }

    #[must_use]
    pub fn splice(&self, mask: &Tensor<1, Bool>, reset: &Self) -> Self {
        let m2 = mask.clone().unsqueeze_dim::<2>(1);
        let m3 = m2.clone().unsqueeze_dim::<3>(2);
        Self {
            pos_w: splice_mask_tensor(&m2, &reset.pos_w, &self.pos_w),
            quat_w: splice_mask_tensor(&m2, &reset.quat_w, &self.quat_w),
            ray_hits_w: splice_mask_tensor(&m3, &reset.ray_hits_w, &self.ray_hits_w),
            distances: splice_mask_tensor(&m2, &reset.distances, &self.distances),
            normals_w: match (&self.normals_w, &reset.normals_w) {
                (Some(cur), Some(res)) => Some(splice_mask_tensor(&m3, res, cur)),
                (cur, _) => cur.clone(),
            },
        }
    }

    #[must_use]
    pub fn merge_subset(&self, sub: &Self, gather_idx: &Tensor<1, Int>) -> Self {
        Self {
            pos_w: merge_subset_tensor(&self.pos_w, &sub.pos_w, gather_idx),
            quat_w: merge_subset_tensor(&self.quat_w, &sub.quat_w, gather_idx),
            ray_hits_w: merge_subset_tensor(&self.ray_hits_w, &sub.ray_hits_w, gather_idx),
            distances: merge_subset_tensor(&self.distances, &sub.distances, gather_idx),
            normals_w: match (&self.normals_w, &sub.normals_w) {
                (Some(cur), Some(res)) => Some(merge_subset_tensor(cur, res, gather_idx)),
                (cur, _) => cur.clone(),
            },
        }
    }
}

#[derive(Clone)]
pub struct RayCasterCameraData {
    pub pos_w: Tensor<2>,
    pub quat_w: Tensor<2>,
    pub distance_to_image_plane: Option<Tensor<3>>,
    pub distance_to_camera: Option<Tensor<3>>,
    pub normals: Option<Tensor<4>>,
    pub ray_hits_w: Tensor<3>,
}

impl RayCasterCameraData {
    #[must_use]
    pub fn detached(&self) -> Self {
        Self {
            pos_w: detach_keep_device(&self.pos_w),
            quat_w: detach_keep_device(&self.quat_w),
            distance_to_image_plane: self
                .distance_to_image_plane
                .as_ref()
                .map(detach_keep_device),
            distance_to_camera: self.distance_to_camera.as_ref().map(detach_keep_device),
            normals: self.normals.as_ref().map(detach_keep_device),
            ray_hits_w: detach_keep_device(&self.ray_hits_w),
        }
    }

    #[must_use]
    pub fn splice(&self, mask: &Tensor<1, Bool>, reset: &Self) -> Self {
        let m2 = mask.clone().unsqueeze_dim::<2>(1);
        let m3 = m2.clone().unsqueeze_dim::<3>(2);
        let m4 = m3.clone().unsqueeze_dim::<4>(3);
        Self {
            pos_w: splice_mask_tensor(&m2, &reset.pos_w, &self.pos_w),
            quat_w: splice_mask_tensor(&m2, &reset.quat_w, &self.quat_w),
            distance_to_image_plane: match (
                &self.distance_to_image_plane,
                &reset.distance_to_image_plane,
            ) {
                (Some(cur), Some(res)) => Some(splice_mask_tensor(&m3, res, cur)),
                (cur, _) => cur.clone(),
            },
            distance_to_camera: match (&self.distance_to_camera, &reset.distance_to_camera) {
                (Some(cur), Some(res)) => Some(splice_mask_tensor(&m3, res, cur)),
                (cur, _) => cur.clone(),
            },
            normals: match (&self.normals, &reset.normals) {
                (Some(cur), Some(res)) => Some(splice_mask_tensor(&m4, res, cur)),
                (cur, _) => cur.clone(),
            },
            ray_hits_w: splice_mask_tensor(&m3, &reset.ray_hits_w, &self.ray_hits_w),
        }
    }

    #[must_use]
    pub fn merge_subset(&self, sub: &Self, gather_idx: &Tensor<1, Int>) -> Self {
        Self {
            pos_w: merge_subset_tensor(&self.pos_w, &sub.pos_w, gather_idx),
            quat_w: merge_subset_tensor(&self.quat_w, &sub.quat_w, gather_idx),
            distance_to_image_plane: match (
                &self.distance_to_image_plane,
                &sub.distance_to_image_plane,
            ) {
                (Some(cur), Some(res)) => Some(merge_subset_tensor(cur, res, gather_idx)),
                (cur, _) => cur.clone(),
            },
            distance_to_camera: match (&self.distance_to_camera, &sub.distance_to_camera) {
                (Some(cur), Some(res)) => Some(merge_subset_tensor(cur, res, gather_idx)),
                (cur, _) => cur.clone(),
            },
            normals: match (&self.normals, &sub.normals) {
                (Some(cur), Some(res)) => Some(merge_subset_tensor(cur, res, gather_idx)),
                (cur, _) => cur.clone(),
            },
            ray_hits_w: merge_subset_tensor(&self.ray_hits_w, &sub.ray_hits_w, gather_idx),
        }
    }

    #[must_use]
    pub fn depth(&self) -> Option<&Tensor<3>> {
        self.distance_to_image_plane
            .as_ref()
            .or(self.distance_to_camera.as_ref())
    }
}

pub fn build_scene_render_context(
    terrain: Option<&GeneratedTerrain>,
    rigid_objects: &[RigidObjectCfg],
    extra_geoms: &[RayGeom],
    device: &Device,
) -> Result<RenderContext> {
    let base_dev = device.clone().without_autodiff();
    let mut geoms = Vec::with_capacity(2 + rigid_objects.len() + extra_geoms.len());
    let mut meshes = Vec::new();
    let mut hfields = Vec::new();
    match terrain {
        Some(t) => match &t.geometry {
            TerrainGeometry::HeightField {
                nrow,
                ncol,
                size,
                pos,
                data,
            } => {
                hfields.push(HFieldData {
                    name: "terrain".into(),
                    nrow: *nrow,
                    ncol: *ncol,
                    size: *size,
                    data: data.iter().map(|&v| f64::from(v)).collect(),
                });
                geoms.push(RayGeom {
                    kind: GeomType::Hfield,
                    body: 0,
                    pos: [pos[0] as f32, pos[1] as f32, pos[2] as f32],
                    quat: [1.0, 0.0, 0.0, 0.0],
                    size: [size[0] as f32, size[1] as f32, size[2] as f32],
                    rbound: 0.0,
                    group: 0,
                    dataid: 0,
                });
            }
            TerrainGeometry::Boxes { boxes, min_z, .. } => {
                if !boxes.is_empty() {
                    let mut vert = Vec::with_capacity(boxes.len() * 8);
                    let mut face = Vec::with_capacity(boxes.len() * 12);
                    for b in boxes {
                        let [x0, y0, z0, x1, y1, z1] = b.to_aabb();
                        let base = vert.len();
                        vert.extend_from_slice(&[
                            [x0, y0, z0],
                            [x1, y0, z0],
                            [x1, y1, z0],
                            [x0, y1, z0],
                            [x0, y0, z1],
                            [x1, y0, z1],
                            [x1, y1, z1],
                            [x0, y1, z1],
                        ]);
                        face.extend_from_slice(&[
                            [base + 4, base + 5, base + 6],
                            [base + 4, base + 6, base + 7],
                            [base, base + 3, base + 2],
                            [base, base + 2, base + 1],
                            [base, base + 1, base + 5],
                            [base, base + 5, base + 4],
                            [base + 3, base + 7, base + 6],
                            [base + 3, base + 6, base + 2],
                            [base, base + 4, base + 7],
                            [base, base + 7, base + 3],
                            [base + 1, base + 2, base + 6],
                            [base + 1, base + 6, base + 5],
                        ]);
                    }
                    meshes.push(MeshData {
                        name: "terrain_boxes".into(),
                        vert,
                        face,
                    });
                    geoms.push(RayGeom {
                        kind: GeomType::Mesh,
                        body: 0,
                        pos: [0.0; 3],
                        quat: [1.0, 0.0, 0.0, 0.0],
                        size: [1.0; 3],
                        rbound: 0.0,
                        group: 0,
                        dataid: 0,
                    });
                }
                geoms.push(RayGeom {
                    kind: GeomType::Plane,
                    body: 0,
                    pos: [0.0, 0.0, (*min_z - 0.5) as f32],
                    quat: [1.0, 0.0, 0.0, 0.0],
                    size: [0.0, 0.0, 1.0],
                    rbound: 0.0,
                    group: 0,
                    dataid: -1,
                });
            }
        },
        None => {
            geoms.push(RayGeom {
                kind: GeomType::Plane,
                body: 0,
                pos: [0.0, 0.0, 0.0],
                quat: [1.0, 0.0, 0.0, 0.0],
                size: [0.0, 0.0, 0.0],
                rbound: 0.0,
                group: 0,
                dataid: -1,
            });
        }
    }
    for obj in rigid_objects {
        if !obj.is_static {
            continue;
        }
        let (kind, size) = match obj.shape {
            RigidObjectShape::Box { half_extents } => (GeomType::Box, half_extents),
            RigidObjectShape::Sphere { radius } => (GeomType::Sphere, [radius, 0.0, 0.0]),
            RigidObjectShape::Cylinder {
                radius,
                half_height,
            } => (GeomType::Cylinder, [radius, half_height, 0.0]),
        };
        geoms.push(RayGeom {
            kind,
            body: 0,
            pos: obj.init_pos,
            quat: obj.init_quat,
            size,
            rbound: 0.0,
            group: 1,
            dataid: -1,
        });
    }
    geoms.extend_from_slice(extra_geoms);
    RenderContext::from_parts(
        geoms,
        meshes,
        hfields,
        Vec::new(),
        RenderContextCfg::default(),
        &base_dev,
    )
    .map_err(|err| Error::Backend(Box::new(err)))
}

#[derive(Clone)]
pub struct RayCaster {
    cfg: RayCasterCfg,
    rc: Arc<RenderContext>,
    pattern: CompiledRayPattern,
    offset_pos: Tensor<2>,
    offset_quat: Tensor<2>,
    base_dev: Device,
    cached_exclude_id: Option<i32>,
    cached_bodyexclude: Option<Tensor<1, Int>>,
    data: Option<RayCasterData>,
}

impl RayCaster {
    pub fn new(cfg: RayCasterCfg, rc: Arc<RenderContext>, device: &Device) -> Result<Self> {
        cfg.validate()?;
        let base_dev = device.clone().without_autodiff();
        let pattern = compile_pattern(&cfg.pattern, &base_dev)?;
        let offset_pos =
            Tensor::from_data(TensorData::new(cfg.offset.pos.to_vec(), [1, 3]), &base_dev);
        let offset_quat = Tensor::from_data(
            TensorData::new(normalize_quat_arr(cfg.offset.rot).to_vec(), [1, 4]),
            &base_dev,
        );
        Ok(Self {
            cfg,
            rc,
            pattern,
            offset_pos,
            offset_quat,
            base_dev,
            cached_exclude_id: None,
            cached_bodyexclude: None,
            data: None,
        })
    }

    #[must_use]
    pub fn with_exclude_body(mut self, exclude_body: Option<i32>) -> Self {
        self.cached_bodyexclude =
            make_bodyexclude(self.cfg.exclude_self_body, exclude_body, &self.base_dev);
        self.cached_exclude_id = self.cached_bodyexclude.as_ref().and(exclude_body);
        self
    }

    pub fn update(
        &mut self,
        body_pos_w: &Tensor<2>,
        body_quat_w: &Tensor<2>,
        pose: Option<&RayPose>,
        drift_w: Option<&Tensor<2>>,
    ) -> Result<&RayCasterData> {
        let next = self.cast_with_bodyexclude(
            body_pos_w,
            body_quat_w,
            pose,
            drift_w,
            self.cached_bodyexclude.as_ref(),
        )?;
        Ok(self.data.insert(next))
    }

    pub fn cast(
        &self,
        body_pos_w: &Tensor<2>,
        body_quat_w: &Tensor<2>,
        pose: Option<&RayPose>,
        drift_w: Option<&Tensor<2>>,
        exclude_body: Option<i32>,
    ) -> Result<RayCasterData> {
        if !self.cfg.exclude_self_body || exclude_body.is_none() {
            return self.cast_with_bodyexclude(body_pos_w, body_quat_w, pose, drift_w, None);
        }
        if exclude_body == self.cached_exclude_id {
            return self.cast_with_bodyexclude(
                body_pos_w,
                body_quat_w,
                pose,
                drift_w,
                self.cached_bodyexclude.as_ref(),
            );
        }
        let bodyexclude =
            make_bodyexclude(self.cfg.exclude_self_body, exclude_body, &self.base_dev);
        self.cast_with_bodyexclude(body_pos_w, body_quat_w, pose, drift_w, bodyexclude.as_ref())
    }

    pub(crate) fn cast_with_bodyexclude(
        &self,
        body_pos_w: &Tensor<2>,
        body_quat_w: &Tensor<2>,
        pose: Option<&RayPose>,
        drift_w: Option<&Tensor<2>>,
        bodyexclude: Option<&Tensor<1, Int>>,
    ) -> Result<RayCasterData> {
        let n = validate_pose_inputs(body_pos_w, body_quat_w, drift_w, None, "RayCaster::cast")?;
        let out_dev = body_pos_w.device();
        let (pos_w, quat_w, pnt, vec) = compute_world_rays(
            body_pos_w,
            body_quat_w,
            drift_w,
            None,
            &self.offset_pos,
            &self.offset_quat,
            self.cfg.ray_alignment,
            &self.pattern,
            &self.base_dev,
        )?;
        let filter = target_to_filter(
            self.cfg.target,
            self.cfg.max_distance,
            self.cfg.compute_normals,
        );
        let raw_pose = pose.map(|p| RayPose {
            xpos: match_device(p.xpos.clone().inner(), &self.base_dev),
            xquat: match_device(p.xquat.clone().inner(), &self.base_dev),
        });
        let out = rays(
            &self.rc,
            raw_pose.as_ref(),
            &pnt,
            &vec,
            &filter,
            bodyexclude,
        )
        .map_err(|err| Error::Backend(Box::new(err)))?;
        let invalid = out.dist.clone().lower_elem(0.0);
        let distances = out.dist.mask_fill(invalid.clone(), self.cfg.max_distance);
        let ray_hits_w = pnt + vec * distances.clone().unsqueeze_dim::<3>(2);
        let r = self.pattern.num_rays;
        let normals_w = if self.cfg.compute_normals {
            let norm_raw = out.normal.ok_or_else(|| {
                Error::Invalid("ray backend omitted normals despite compute_normals=true".into())
            })?;
            let invalid3 = invalid.unsqueeze_dim::<3>(2).expand([n, r, 3]);
            Some(match_device(norm_raw.mask_fill(invalid3, 0.0), &out_dev))
        } else {
            None
        };
        Ok(RayCasterData {
            pos_w: match_device(pos_w, &out_dev),
            quat_w: match_device(quat_w, &out_dev),
            ray_hits_w: match_device(ray_hits_w, &out_dev),
            distances: match_device(distances, &out_dev),
            normals_w,
        })
    }

    #[must_use]
    pub fn data(&self) -> Option<&RayCasterData> {
        self.data.as_ref()
    }

    #[must_use]
    pub fn num_rays(&self) -> usize {
        self.pattern.num_rays
    }

    #[must_use]
    pub fn shape(&self) -> [usize; 2] {
        self.pattern.shape
    }

    #[must_use]
    pub fn cfg(&self) -> &RayCasterCfg {
        &self.cfg
    }
}

#[derive(Clone)]
pub struct RayCasterCamera {
    cfg: RayCasterCameraCfg,
    rc: Arc<RenderContext>,
    pattern: CompiledRayPattern,
    offset_pos: Tensor<2>,
    offset_quat: Tensor<2>,
    base_dev: Device,
    cached_exclude_id: Option<i32>,
    cached_bodyexclude: Option<Tensor<1, Int>>,
    data: Option<RayCasterCameraData>,
}

impl RayCasterCamera {
    pub fn new(cfg: RayCasterCameraCfg, rc: Arc<RenderContext>, device: &Device) -> Result<Self> {
        cfg.validate()?;
        let base_dev = device.clone().without_autodiff();
        let pattern = compile_pattern(
            &RayPatternCfg::PinholeCamera(cfg.pattern.clone()),
            &base_dev,
        )?;
        let offset_pos =
            Tensor::from_data(TensorData::new(cfg.offset.pos.to_vec(), [1, 3]), &base_dev);
        let eff_quat = normalize_quat_arr(quat_mul_arr(
            normalize_quat_arr(cfg.offset.rot),
            convention_to_opengl_quat(cfg.offset.convention),
        ));
        let offset_quat = Tensor::from_data(TensorData::new(eff_quat.to_vec(), [1, 4]), &base_dev);
        Ok(Self {
            cfg,
            rc,
            pattern,
            offset_pos,
            offset_quat,
            base_dev,
            cached_exclude_id: None,
            cached_bodyexclude: None,
            data: None,
        })
    }

    #[must_use]
    pub fn with_exclude_body(mut self, exclude_body: Option<i32>) -> Self {
        self.cached_bodyexclude =
            make_bodyexclude(self.cfg.exclude_self_body, exclude_body, &self.base_dev);
        self.cached_exclude_id = self.cached_bodyexclude.as_ref().and(exclude_body);
        self
    }

    pub fn update(
        &mut self,
        body_pos_w: &Tensor<2>,
        body_quat_w: &Tensor<2>,
        pose: Option<&RayPose>,
        drift_w: Option<&Tensor<2>>,
    ) -> Result<&RayCasterCameraData> {
        let next = self.cast_with_bodyexclude(
            body_pos_w,
            body_quat_w,
            pose,
            drift_w,
            None,
            self.cached_bodyexclude.as_ref(),
            None,
        )?;
        Ok(self.data.insert(next))
    }

    pub fn cast(
        &self,
        body_pos_w: &Tensor<2>,
        body_quat_w: &Tensor<2>,
        pose: Option<&RayPose>,
        drift_w: Option<&Tensor<2>>,
        exclude_body: Option<i32>,
    ) -> Result<RayCasterCameraData> {
        if !self.cfg.exclude_self_body || exclude_body.is_none() {
            return self.cast_with_bodyexclude(
                body_pos_w,
                body_quat_w,
                pose,
                drift_w,
                None,
                None,
                None,
            );
        }
        if exclude_body == self.cached_exclude_id {
            return self.cast_with_bodyexclude(
                body_pos_w,
                body_quat_w,
                pose,
                drift_w,
                None,
                self.cached_bodyexclude.as_ref(),
                None,
            );
        }
        let bodyexclude =
            make_bodyexclude(self.cfg.exclude_self_body, exclude_body, &self.base_dev);
        self.cast_with_bodyexclude(
            body_pos_w,
            body_quat_w,
            pose,
            drift_w,
            None,
            bodyexclude.as_ref(),
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn cast_with_bodyexclude(
        &self,
        body_pos_w: &Tensor<2>,
        body_quat_w: &Tensor<2>,
        pose: Option<&RayPose>,
        drift_w: Option<&Tensor<2>>,
        rot_offset_w: Option<&Tensor<2>>,
        bodyexclude: Option<&Tensor<1, Int>>,
        noise_key: Option<Key>,
    ) -> Result<RayCasterCameraData> {
        let n = validate_pose_inputs(
            body_pos_w,
            body_quat_w,
            drift_w,
            rot_offset_w,
            "RayCasterCamera::cast",
        )?;
        let out_dev = body_pos_w.device();
        let (pos_w, quat_w, pnt, vec) = compute_world_rays(
            body_pos_w,
            body_quat_w,
            drift_w,
            rot_offset_w,
            &self.offset_pos,
            &self.offset_quat,
            RayAlignment::Base,
            &self.pattern,
            &self.base_dev,
        )?;
        let want_plane = self
            .cfg
            .data_types
            .contains(&CameraDataType::DistanceToImagePlane);
        let want_cam = self
            .cfg
            .data_types
            .contains(&CameraDataType::DistanceToCamera);
        let want_normals = self.cfg.data_types.contains(&CameraDataType::Normals);
        let filter = target_to_filter(self.cfg.target, self.cfg.max_distance, want_normals);
        let raw_pose = pose.map(|p| RayPose {
            xpos: match_device(p.xpos.clone().inner(), &self.base_dev),
            xquat: match_device(p.xquat.clone().inner(), &self.base_dev),
        });
        let out = rays(
            &self.rc,
            raw_pose.as_ref(),
            &pnt,
            &vec,
            &filter,
            bodyexclude,
        )
        .map_err(|err| Error::Backend(Box::new(err)))?;
        let miss = out.dist.clone().lower_elem(0.0);
        let too_close = (self.cfg.min_distance > 0.0).then(|| {
            out.dist
                .clone()
                .lower_elem(self.cfg.min_distance)
                .bool_and(miss.clone().bool_not())
        });
        let hit_dist = out
            .dist
            .clone()
            .mask_fill(miss.clone(), self.cfg.max_distance);
        let ray_hits_w = pnt + vec * hit_dist.unsqueeze_dim::<3>(2);
        let raw_cam_dist = out.dist.mask_fill(miss.clone(), 0.0);
        let [h, w] = self.pattern.shape;
        let r = self.pattern.num_rays;

        let noise = if let Some(k) = noise_key
            && self.cfg.depth_noise > 0.0
            && (want_cam || want_plane)
        {
            let keys = Keys::root(k.child(0), &self.base_dev).split(n)?;
            Some(keys.normal(r)? * f64::from(self.cfg.depth_noise))
        } else {
            None
        };
        let dropout = if let Some(k) = noise_key
            && self.cfg.dropout_prob > 0.0
            && (want_cam || want_plane)
        {
            let keys = Keys::root(k.child(1), &self.base_dev).split(n)?;
            Some(keys.uniform(r)?.lower_elem(self.cfg.dropout_prob))
        } else {
            None
        };

        let distance_to_camera = if want_cam {
            let clipped = finalize_depth(
                raw_cam_dist.clone(),
                &miss,
                too_close.as_ref(),
                noise.as_ref(),
                dropout.as_ref(),
                self.cfg.max_distance,
                self.cfg.depth_clipping_behavior,
            );
            Some(match_device(clipped.reshape([n, h, w]), &out_dev))
        } else {
            None
        };

        let distance_to_image_plane = if want_plane {
            let cos_z = self.pattern.optical_axis_cos.as_ref().ok_or_else(|| {
                Error::Invalid("pinhole camera pattern missing optical_axis_cos".into())
            })?;
            let raw_plane_dist = raw_cam_dist * cos_z.clone();
            let clipped = finalize_depth(
                raw_plane_dist,
                &miss,
                too_close.as_ref(),
                noise.as_ref(),
                dropout.as_ref(),
                self.cfg.max_distance,
                self.cfg.depth_clipping_behavior,
            );
            Some(match_device(clipped.reshape([n, h, w]), &out_dev))
        } else {
            None
        };

        let normals = if want_normals {
            let norm_raw = out.normal.ok_or_else(|| {
                Error::Invalid("ray backend omitted normals despite CameraDataType::Normals".into())
            })?;
            let invalid = match too_close {
                Some(tc) => miss.bool_or(tc),
                None => miss,
            };
            let invalid3 = invalid.unsqueeze_dim::<3>(2).expand([n, r, 3]);
            let clean = norm_raw.mask_fill(invalid3, 0.0);
            Some(match_device(clean.reshape([n, h, w, 3]), &out_dev))
        } else {
            None
        };

        Ok(RayCasterCameraData {
            pos_w: match_device(pos_w, &out_dev),
            quat_w: match_device(quat_w, &out_dev),
            distance_to_image_plane,
            distance_to_camera,
            normals,
            ray_hits_w: match_device(ray_hits_w, &out_dev),
        })
    }

    #[must_use]
    pub fn data(&self) -> Option<&RayCasterCameraData> {
        self.data.as_ref()
    }

    #[must_use]
    pub fn image_shape(&self) -> [usize; 2] {
        self.pattern.shape
    }

    #[must_use]
    pub fn cfg(&self) -> &RayCasterCameraCfg {
        &self.cfg
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sensors::patterns::{GridOrdering, GridPatternCfg};
    use crate::sensors::sensor_cfg::OffsetCfg;
    use crate::terrains::TerrainCfg;

    #[test]
    fn box_stairs_render_context_raycasts_top_and_vertical_riser() -> Result<()> {
        let dev = Device::flex();
        let terrain = TerrainCfg::stairs_locomotion()
            .generate()?
            .ok_or_else(|| Error::Invalid("expected stairs terrain".into()))?;
        let rc = Arc::new(build_scene_render_context(Some(&terrain), &[], &[], &dev)?);

        // Downward ray over row 7, col 4 (stairs_down top platform at z = 7 * 0.18 = 1.26).
        let sp_down = terrain.spawns[7 * 10 + 4];
        let caster_down = RayCaster::new(
            RayCasterCfg {
                body_name: None,
                camera_name: None,
                offset: OffsetCfg::default(),
                ray_alignment: RayAlignment::World,
                pattern: RayPatternCfg::Grid(GridPatternCfg {
                    resolution: 1.0,
                    size: [0.01, 0.01],
                    direction: [0.0, 0.0, -1.0],
                    ordering: GridOrdering::Xy,
                }),
                max_distance: 10.0,
                drift_range: [0.0; 2],
                update_period: 0.0,
                exclude_self_body: false,
                compute_normals: true,
                target: RayCasterTarget::TerrainAndStatic,
            },
            Arc::clone(&rc),
            &dev,
        )?;
        let pos_down = Tensor::from_data(
            TensorData::new(vec![sp_down[0] as f32, sp_down[1] as f32, 3.0], [1, 3]),
            &dev,
        );
        let quat_id = Tensor::from_data(TensorData::new(vec![1.0f32, 0.0, 0.0, 0.0], [1, 4]), &dev);
        let hit_down = caster_down.cast(&pos_down, &quat_id, None, None, None)?;
        let d_down: Vec<f32> = hit_down.distances.into_data().try_to_vec::<f32>().unwrap();
        let n_down: Vec<f32> = hit_down
            .normals_w
            .expect("normals")
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let expected_d = 3.0 - (7.0 * 0.18) as f32;
        assert!(
            (d_down[0] - expected_d).abs() < 1e-4,
            "downward dist mismatch: got={}, exp={expected_d}",
            d_down[0]
        );
        assert!(
            (n_down[2] - 1.0).abs() < 1e-4,
            "expected +Z normal, got {n_down:?}"
        );

        // Horizontal ray along -X aimed at the 90° vertical riser at x = sp_down[0] + 1.08, z = 6.5 * 0.18.
        // Grid size [0.02, 0.02] at resolution 0.01 gives 3x3 rays with center ray [4] at exact (0, 0).
        let caster_horiz = RayCaster::new(
            RayCasterCfg {
                body_name: None,
                camera_name: None,
                offset: OffsetCfg::default(),
                ray_alignment: RayAlignment::World,
                pattern: RayPatternCfg::Grid(GridPatternCfg {
                    resolution: 0.01,
                    size: [0.02, 0.02],
                    direction: [-1.0, 0.0, 0.0],
                    ordering: GridOrdering::Xy,
                }),
                max_distance: 10.0,
                drift_range: [0.0; 2],
                update_period: 0.0,
                exclude_self_body: false,
                compute_normals: true,
                target: RayCasterTarget::TerrainAndStatic,
            },
            rc,
            &dev,
        )?;
        let pos_horiz = Tensor::from_data(
            TensorData::new(
                vec![
                    (sp_down[0] + 1.28) as f32,
                    sp_down[1] as f32,
                    (6.5 * 0.18) as f32,
                ],
                [1, 3],
            ),
            &dev,
        );
        let hit_horiz = caster_horiz.cast(&pos_horiz, &quat_id, None, None, None)?;
        let d_horiz: Vec<f32> = hit_horiz.distances.into_data().try_to_vec::<f32>().unwrap();
        let n_horiz: Vec<f32> = hit_horiz
            .normals_w
            .expect("normals")
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert!(
            (d_horiz[4] - 0.20).abs() < 1e-4,
            "riser dist mismatch: got={}, exp=0.20",
            d_horiz[4]
        );
        assert!(
            (n_horiz[4 * 3] - 1.0).abs() < 1e-4 && n_horiz[4 * 3 + 2].abs() < 1e-4,
            "expected +X vertical riser normal, got {:?}",
            &n_horiz[4 * 3..4 * 3 + 3]
        );
        Ok(())
    }
}
