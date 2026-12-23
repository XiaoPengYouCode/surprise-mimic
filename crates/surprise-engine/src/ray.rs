use burn::tensor::{Device, Int, Tensor, TensorData};
use surprise_model::{
    Camera, CameraMode, CameraProjection, EngineModel, GeomType, HFieldData, MeshData,
};

use crate::{Error, Result, ray_burn};

#[derive(Clone, Debug)]
pub struct RayGeom {
    pub kind: GeomType,
    pub body: usize,
    pub pos: [f32; 3],
    pub quat: [f32; 4],
    pub size: [f32; 3],
    pub rbound: f32,
    pub group: i32,
    pub dataid: i32,
}

#[derive(Clone, Debug)]
pub struct RayPose {
    pub xpos: Tensor<3>,
    pub xquat: Tensor<3>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayFilter {
    pub geomgroup: Option<[bool; 6]>,
    pub flg_static: bool,
    pub max_dist: f32,
    pub compute_normal: bool,
}

impl Default for RayFilter {
    fn default() -> Self {
        Self {
            geomgroup: None,
            flg_static: true,
            max_dist: f32::INFINITY,
            compute_normal: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct RayOutput {
    pub dist: Tensor<2>,
    pub geomid: Tensor<2, Int>,
    pub normal: Option<Tensor<3>>,
}

#[derive(Clone, Debug)]
pub struct SingleRayOutput {
    pub dist: Tensor<1>,
    pub geomid: Tensor<1, Int>,
    pub normal: Option<Tensor<2>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RenderContextCfg {
    pub cam_res: Vec<[u32; 2]>,
    pub default_res: [u32; 2],
    pub render_depth: bool,
    pub max_dist: f32,
    pub geomgroup: Option<[bool; 6]>,
    pub flg_static: bool,
    pub exclude_camera_body: bool,
}

impl Default for RenderContextCfg {
    fn default() -> Self {
        Self {
            cam_res: Vec::new(),
            default_res: [64, 48],
            render_depth: true,
            max_dist: 100.0,
            geomgroup: None,
            flg_static: true,
            exclude_camera_body: true,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct CompiledHField {
    pub(crate) nrow: usize,
    pub(crate) ncol: usize,
    pub(crate) size: [f32; 4],
    pub(crate) z_max: f32,
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(crate) data_offset: usize,
    pub(crate) tensor: Tensor<1>,
}

#[derive(Clone, Debug)]
pub(crate) struct CompiledCamera {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) starts: Tensor<2>,
    pub(crate) dirs: Tensor<2>,
    pub(crate) zero_starts: bool,
    pub(crate) cos_z: Tensor<2>,
    pub(crate) cam_pos: Tensor<2>,
    pub(crate) cam_quat: Tensor<2>,
    pub(crate) bodyexclude: Option<Tensor<1, Int>>,
}

pub struct RenderContext {
    pub(crate) geoms: Vec<RayGeom>,
    pub(crate) tri_verts: Vec<f32>,
    pub(crate) mesh_tri_range: Vec<(usize, usize)>,
    pub(crate) mesh_aabb: Vec<[f32; 6]>,
    pub(crate) hfields: Vec<CompiledHField>,
    pub(crate) cameras: Vec<Camera>,
    pub(crate) cam_rays: Vec<CompiledCamera>,
    pub(crate) cfg: RenderContextCfg,
    pub(crate) device: Device,
    pub(crate) cached_geom_pose: Option<(Tensor<3>, Tensor<3>)>,
    pub(crate) cached_body_pose: Option<RayPose>,
    pub(crate) depth_buffers: Vec<Option<Tensor<3>>>,
    #[cfg(target_os = "macos")]
    pub(crate) metal_scene: Option<crate::ray_metal::MetalRayScene>,
}

fn normalize_quat(q: [f32; 4]) -> [f32; 4] {
    let n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if n2 > 1e-12 {
        let inv = n2.sqrt().recip();
        [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
    } else {
        [1.0, 0.0, 0.0, 0.0]
    }
}

struct TriBuild {
    v0: [f32; 3],
    v1: [f32; 3],
    v2: [f32; 3],
    bmin: [f32; 3],
    bmax: [f32; 3],
    centroid: [f32; 3],
}

struct BvhBuilder {
    bounds: Vec<f32>,
    meta: Vec<i32>,
    tri_verts: Vec<f32>,
}

impl BvhBuilder {
    fn build_node(
        &mut self,
        tris: &[TriBuild],
        indices: &mut [usize],
        start: usize,
        end: usize,
        depth: usize,
    ) -> i32 {
        let mut bmin = [f32::INFINITY; 3];
        let mut bmax = [f32::NEG_INFINITY; 3];
        let mut cmin = [f32::INFINITY; 3];
        let mut cmax = [f32::NEG_INFINITY; 3];
        for &idx in &indices[start..end] {
            let t = &tris[idx];
            for k in 0..3 {
                bmin[k] = bmin[k].min(t.bmin[k]);
                bmax[k] = bmax[k].max(t.bmax[k]);
                cmin[k] = cmin[k].min(t.centroid[k]);
                cmax[k] = cmax[k].max(t.centroid[k]);
            }
        }

        let node_id = (self.meta.len() / 4) as i32;
        self.bounds
            .extend_from_slice(&[bmin[0], bmin[1], bmin[2], bmax[0], bmax[1], bmax[2]]);
        self.meta.extend_from_slice(&[-1, -1, 0, 0]);

        let count = end - start;
        if count <= 4 || depth >= 58 {
            let first_tri = (self.tri_verts.len() / 9) as i32;
            for &idx in &indices[start..end] {
                let t = &tris[idx];
                self.tri_verts.extend_from_slice(&t.v0);
                self.tri_verts.extend_from_slice(&t.v1);
                self.tri_verts.extend_from_slice(&t.v2);
            }
            let base = (node_id as usize) * 4;
            self.meta[base + 2] = first_tri;
            self.meta[base + 3] = count as i32;
            return node_id;
        }

        let ext = [cmax[0] - cmin[0], cmax[1] - cmin[1], cmax[2] - cmin[2]];
        let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
            0
        } else if ext[1] >= ext[2] {
            1
        } else {
            2
        };
        let mid_val = 0.5 * (cmin[axis] + cmax[axis]);

        let mut split = start;
        for i in start..end {
            if tris[indices[i]].centroid[axis] < mid_val {
                indices.swap(i, split);
                split += 1;
            }
        }
        if split == start || split == end {
            let mid = start + count / 2;
            indices[start..end].select_nth_unstable_by(mid - start, |&a, &b| {
                tris[a].centroid[axis]
                    .partial_cmp(&tris[b].centroid[axis])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            split = mid;
        }

        let left = self.build_node(tris, indices, start, split, depth + 1);
        let right = self.build_node(tris, indices, split, end, depth + 1);
        let base = (node_id as usize) * 4;
        self.meta[base] = left;
        self.meta[base + 1] = right;
        node_id
    }
}

fn build_camera_rays(
    cam: &Camera,
    width: u32,
    height: u32,
    exclude_camera_body: bool,
    base_device: &Device,
) -> Result<CompiledCamera> {
    if width == 0 || height == 0 {
        return Err(Error::Invalid(format!(
            "camera '{}' resolution must be positive, got [{}, {}]",
            cam.name, width, height
        )));
    }
    let w_usize = width as usize;
    let h_usize = height as usize;
    let nray = w_usize
        .checked_mul(h_usize)
        .ok_or_else(|| Error::Invalid("camera resolution overflow".into()))?;
    let wf = width as f32;
    let hf = height as f32;

    let mut starts = Vec::with_capacity(nray * 3);
    let mut dirs = Vec::with_capacity(nray * 3);
    let mut cos_z = Vec::with_capacity(nray);
    let zero_starts = matches!(cam.projection, CameraProjection::Perspective);

    match cam.projection {
        CameraProjection::Perspective => {
            let fx = cam.intrinsic[0] as f32;
            let fy = cam.intrinsic[1] as f32;
            let sw = cam.sensorsize[0] as f32;
            let sh = cam.sensorsize[1] as f32;
            let use_metric = fx > 0.0 && fy > 0.0 && sw > 0.0 && sh > 0.0;
            let use_pixel = !use_metric && fx > 0.0 && fy > 0.0;
            let cx_metric = cam.intrinsic[2] as f32;
            let cy_metric = cam.intrinsic[3] as f32;
            let cx_pix = if cam.intrinsic[2] > 0.0 {
                cam.intrinsic[2] as f32
            } else {
                0.5 * wf
            };
            let cy_pix = if cam.intrinsic[3] > 0.0 {
                cam.intrinsic[3] as f32
            } else {
                0.5 * hf
            };
            let fovy = if cam.fovy > 0.0 {
                cam.fovy as f32
            } else {
                45.0
            };
            let half_h = (fovy.to_radians() * 0.5).tan();
            let half_w = half_h * (wf / hf);

            for r in 0..h_usize {
                let rf = r as f32 + 0.5;
                for c in 0..w_usize {
                    let cf = c as f32 + 0.5;
                    let (dx, dy) = if use_metric {
                        let u = cf / wf - 0.5;
                        let v = 0.5 - rf / hf;
                        ((u * sw - cx_metric) / fx, (v * sh - cy_metric) / fy)
                    } else if use_pixel {
                        ((cf - cx_pix) / fx, (cy_pix - rf) / fy)
                    } else {
                        (
                            (cf / wf * 2.0 - 1.0) * half_w,
                            (1.0 - rf / hf * 2.0) * half_h,
                        )
                    };
                    let inv_len = (dx * dx + dy * dy + 1.0).sqrt().recip();
                    let nx = dx * inv_len;
                    let ny = dy * inv_len;
                    let nz = -inv_len;
                    starts.extend_from_slice(&[0.0, 0.0, 0.0]);
                    dirs.extend_from_slice(&[nx, ny, nz]);
                    cos_z.push(-nz);
                }
            }
        }
        CameraProjection::Orthographic => {
            let extent_y = if cam.fovy > 0.0 { cam.fovy as f32 } else { 1.0 };
            let half_h = 0.5 * extent_y;
            let half_w = half_h * (wf / hf);
            for r in 0..h_usize {
                let rf = r as f32 + 0.5;
                let sy = (1.0 - rf / hf * 2.0) * half_h;
                for c in 0..w_usize {
                    let cf = c as f32 + 0.5;
                    let sx = (cf / wf * 2.0 - 1.0) * half_w;
                    starts.extend_from_slice(&[sx, sy, 0.0]);
                    dirs.extend_from_slice(&[0.0, 0.0, -1.0]);
                    cos_z.push(1.0);
                }
            }
        }
    }

    let cam_pos = vec![cam.pos[0] as f32, cam.pos[1] as f32, cam.pos[2] as f32];
    let cam_quat = normalize_quat([
        cam.quat[0] as f32,
        cam.quat[1] as f32,
        cam.quat[2] as f32,
        cam.quat[3] as f32,
    ])
    .to_vec();

    let bodyexclude = if exclude_camera_body && cam.body > 0 {
        let b = i32::try_from(cam.body)
            .map_err(|_| Error::Invalid("camera body index exceeds i32".into()))?;
        Some(Tensor::<1, Int>::from_data(
            TensorData::new(vec![b; nray], [nray]),
            base_device,
        ))
    } else {
        None
    };

    Ok(CompiledCamera {
        width,
        height,
        starts: Tensor::from_data(TensorData::new(starts, [nray, 3]), base_device),
        dirs: Tensor::from_data(TensorData::new(dirs, [nray, 3]), base_device),
        zero_starts,
        cos_z: Tensor::from_data(TensorData::new(cos_z, [1, nray]), base_device),
        cam_pos: Tensor::from_data(TensorData::new(cam_pos, [1, 3]), base_device),
        cam_quat: Tensor::from_data(TensorData::new(cam_quat, [1, 4]), base_device),
        bodyexclude,
    })
}

impl RenderContext {
    pub fn from_model(model: &EngineModel, cfg: RenderContextCfg, device: &Device) -> Result<Self> {
        let mut meshes = model.meshes.clone();
        let mut geoms = Vec::with_capacity(model.geoms.len());
        for g in &model.geoms {
            if g.kind == GeomType::BoxTerrain
                && let Ok(bt_id) = usize::try_from(g.dataid)
                && let Some(bt) = model.box_terrains.get(bt_id)
            {
                if !bt.boxes.is_empty() {
                    let mut vert = Vec::with_capacity(bt.boxes.len() * 8);
                    let mut face = Vec::with_capacity(bt.boxes.len() * 12);
                    for aabb in &bt.boxes {
                        let [x0, y0, z0, x1, y1, z1] = *aabb;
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
                            [base, base + 2, base + 1],
                            [base, base + 3, base + 2],
                            [base, base + 1, base + 5],
                            [base, base + 5, base + 4],
                            [base + 2, base + 3, base + 7],
                            [base + 2, base + 7, base + 6],
                            [base, base + 4, base + 7],
                            [base, base + 7, base + 3],
                            [base + 1, base + 2, base + 6],
                            [base + 1, base + 6, base + 5],
                        ]);
                    }
                    let mesh_id = i32::try_from(meshes.len())
                        .map_err(|_| Error::Invalid("too many meshes for i32 dataid".into()))?;
                    meshes.push(MeshData {
                        name: bt.name.clone(),
                        vert,
                        face,
                    });
                    geoms.push(RayGeom {
                        kind: GeomType::Mesh,
                        body: g.body,
                        pos: [0.0; 3],
                        quat: [1.0, 0.0, 0.0, 0.0],
                        size: [1.0; 3],
                        rbound: 0.0,
                        group: g.group,
                        dataid: mesh_id,
                    });
                }
                geoms.push(RayGeom {
                    kind: GeomType::Plane,
                    body: g.body,
                    pos: [0.0, 0.0, bt.base_z as f32],
                    quat: [1.0, 0.0, 0.0, 0.0],
                    size: [0.0, 0.0, 1.0],
                    rbound: 0.0,
                    group: g.group,
                    dataid: -1,
                });
                continue;
            }
            geoms.push(RayGeom {
                kind: g.kind,
                body: g.body,
                pos: [g.pos[0] as f32, g.pos[1] as f32, g.pos[2] as f32],
                quat: [
                    g.quat[0] as f32,
                    g.quat[1] as f32,
                    g.quat[2] as f32,
                    g.quat[3] as f32,
                ],
                size: [g.size[0] as f32, g.size[1] as f32, g.size[2] as f32],
                rbound: g.rbound as f32,
                group: g.group,
                dataid: g.dataid,
            });
        }
        Self::from_parts(
            geoms,
            meshes,
            model.hfields.clone(),
            model.cameras.clone(),
            cfg,
            device,
        )
    }

    pub fn from_parts(
        mut geoms: Vec<RayGeom>,
        meshes: Vec<MeshData>,
        hfields: Vec<HFieldData>,
        cameras: Vec<Camera>,
        cfg: RenderContextCfg,
        device: &Device,
    ) -> Result<Self> {
        let base_device = device.clone().without_autodiff();

        let mut mesh_bvh_root = Vec::with_capacity(meshes.len());
        let mut bvh = BvhBuilder {
            bounds: Vec::new(),
            meta: Vec::new(),
            tri_verts: Vec::new(),
        };
        let mut mesh_tri_range = Vec::with_capacity(meshes.len());
        let mut mesh_aabb = Vec::with_capacity(meshes.len());
        let mut mesh_rbound = Vec::with_capacity(meshes.len());

        for mesh in &meshes {
            let tri_start = bvh.tri_verts.len() / 9;
            let mut tris = Vec::with_capacity(mesh.face.len());
            let mut mmin = [f32::INFINITY; 3];
            let mut mmax = [f32::NEG_INFINITY; 3];
            let mut max_r2 = 0.0f32;

            for v in &mesh.vert {
                let vf = [v[0] as f32, v[1] as f32, v[2] as f32];
                let r2 = vf[0] * vf[0] + vf[1] * vf[1] + vf[2] * vf[2];
                if r2 > max_r2 {
                    max_r2 = r2;
                }
            }

            for f in &mesh.face {
                if f[0] >= mesh.vert.len() || f[1] >= mesh.vert.len() || f[2] >= mesh.vert.len() {
                    return Err(Error::Invalid(format!(
                        "mesh '{}' face index out of bounds",
                        mesh.name
                    )));
                }
                let v0 = [
                    mesh.vert[f[0]][0] as f32,
                    mesh.vert[f[0]][1] as f32,
                    mesh.vert[f[0]][2] as f32,
                ];
                let v1 = [
                    mesh.vert[f[1]][0] as f32,
                    mesh.vert[f[1]][1] as f32,
                    mesh.vert[f[1]][2] as f32,
                ];
                let v2 = [
                    mesh.vert[f[2]][0] as f32,
                    mesh.vert[f[2]][1] as f32,
                    mesh.vert[f[2]][2] as f32,
                ];
                let bmin = [
                    v0[0].min(v1[0]).min(v2[0]),
                    v0[1].min(v1[1]).min(v2[1]),
                    v0[2].min(v1[2]).min(v2[2]),
                ];
                let bmax = [
                    v0[0].max(v1[0]).max(v2[0]),
                    v0[1].max(v1[1]).max(v2[1]),
                    v0[2].max(v1[2]).max(v2[2]),
                ];
                for k in 0..3 {
                    mmin[k] = mmin[k].min(bmin[k]);
                    mmax[k] = mmax[k].max(bmax[k]);
                }
                let centroid = [
                    (v0[0] + v1[0] + v2[0]) * (1.0 / 3.0),
                    (v0[1] + v1[1] + v2[1]) * (1.0 / 3.0),
                    (v0[2] + v1[2] + v2[2]) * (1.0 / 3.0),
                ];
                tris.push(TriBuild {
                    v0,
                    v1,
                    v2,
                    bmin,
                    bmax,
                    centroid,
                });
            }

            if tris.is_empty() {
                mesh_bvh_root.push(-1);
                mesh_tri_range.push((tri_start, 0));
                mesh_aabb.push([0.0; 6]);
                mesh_rbound.push(0.0);
            } else {
                let ntris = tris.len();
                let mut indices: Vec<usize> = (0..ntris).collect();
                let root = bvh.build_node(&tris, &mut indices, 0, ntris, 0);
                let tri_count = (bvh.tri_verts.len() / 9) - tri_start;
                mesh_bvh_root.push(root);
                mesh_tri_range.push((tri_start, tri_count));
                mesh_aabb.push([mmin[0], mmin[1], mmin[2], mmax[0], mmax[1], mmax[2]]);
                mesh_rbound.push(max_r2.sqrt());
            }
        }

        let mut compiled_hfields = Vec::with_capacity(hfields.len());
        let mut hfield_data_flat = Vec::new();
        let mut hf_rbound = Vec::with_capacity(hfields.len());

        for hf in &hfields {
            if hf.nrow < 2 || hf.ncol < 2 || hf.size[0] <= 0.0 || hf.size[1] <= 0.0 {
                return Err(Error::Invalid(format!(
                    "hfield '{}' requires nrow >= 2, ncol >= 2, size[0] > 0, size[1] > 0",
                    hf.name
                )));
            }
            let expected = hf
                .nrow
                .checked_mul(hf.ncol)
                .ok_or_else(|| Error::Invalid("hfield dimensions overflow".into()))?;
            if hf.data.len() != expected {
                return Err(Error::Invalid(format!(
                    "hfield '{}' data length {} != {}x{}",
                    hf.name,
                    hf.data.len(),
                    hf.nrow,
                    hf.ncol
                )));
            }
            let size = [
                hf.size[0] as f32,
                hf.size[1] as f32,
                hf.size[2] as f32,
                hf.size[3] as f32,
            ];
            let data_offset = hfield_data_flat.len();
            let mut max_h = 0.0f32;
            let mut data = Vec::with_capacity(expected);
            for &v in &hf.data {
                let vf = v as f32;
                let z = vf * size[2];
                if z > max_h {
                    max_h = z;
                }
                data.push(vf);
                hfield_data_flat.push(vf);
            }
            let z_max = max_h.max(size[2]);
            let z_ext = z_max.abs().max(size[3].abs());
            hf_rbound.push((size[0] * size[0] + size[1] * size[1] + z_ext * z_ext).sqrt());
            let tensor = Tensor::<1>::from_data(TensorData::new(data, [expected]), &base_device);
            compiled_hfields.push(CompiledHField {
                nrow: hf.nrow,
                ncol: hf.ncol,
                size,
                z_max,
                data_offset,
                tensor,
            });
        }

        for (gi, g) in geoms.iter_mut().enumerate() {
            match g.kind {
                GeomType::Mesh if g.dataid < 0 || (g.dataid as usize) >= meshes.len() => {
                    return Err(Error::Invalid(format!(
                        "mesh geom {} has invalid dataid {} (meshes.len() = {})",
                        gi,
                        g.dataid,
                        meshes.len()
                    )));
                }
                GeomType::Hfield
                    if g.dataid < 0 || (g.dataid as usize) >= compiled_hfields.len() =>
                {
                    return Err(Error::Invalid(format!(
                        "hfield geom {} has invalid dataid {} (hfields.len() = {})",
                        gi,
                        g.dataid,
                        compiled_hfields.len()
                    )));
                }
                _ => {}
            }
            g.quat = normalize_quat(g.quat);
            if g.kind == GeomType::Plane {
                if g.size[0] <= 0.0 || g.size[1] <= 0.0 {
                    g.rbound = 0.0;
                } else if g.rbound <= 0.0 {
                    g.rbound = (g.size[0] * g.size[0] + g.size[1] * g.size[1]).sqrt();
                }
            } else if g.rbound <= 0.0 {
                g.rbound = match g.kind {
                    GeomType::Plane | GeomType::Sdf | GeomType::BoxTerrain => 0.0,
                    GeomType::Sphere => g.size[0].max(0.0),
                    GeomType::Capsule => (g.size[0] + g.size[1]).max(0.0),
                    GeomType::Cylinder => (g.size[0] * g.size[0] + g.size[1] * g.size[1]).sqrt(),
                    GeomType::Box => {
                        (g.size[0] * g.size[0] + g.size[1] * g.size[1] + g.size[2] * g.size[2])
                            .sqrt()
                    }
                    GeomType::Ellipsoid => g.size[0].max(g.size[1]).max(g.size[2]).max(0.0),
                    GeomType::Mesh => mesh_rbound[g.dataid as usize],
                    GeomType::Hfield => hf_rbound[g.dataid as usize],
                };
            }
        }

        let mut cam_rays = Vec::with_capacity(cameras.len());
        for (i, cam) in cameras.iter().enumerate() {
            let res = if let Some(&r) = cfg.cam_res.get(i) {
                r
            } else if cam.resolution[0] > 0 && cam.resolution[1] > 0 && cam.resolution != [1, 1] {
                cam.resolution
            } else {
                cfg.default_res
            };
            cam_rays.push(build_camera_rays(
                cam,
                res[0],
                res[1],
                cfg.exclude_camera_body,
                &base_device,
            )?);
        }

        let depth_buffers = vec![None; cameras.len()];

        #[cfg(target_os = "macos")]
        let metal_scene = crate::ray_metal::MetalRayScene::try_upload(
            &base_device,
            &geoms,
            &mesh_bvh_root,
            &bvh.bounds,
            &bvh.meta,
            &bvh.tri_verts,
            &compiled_hfields,
            &hfield_data_flat,
        );

        #[cfg(not(target_os = "macos"))]
        let _ = (&mesh_bvh_root, &bvh.bounds, &bvh.meta, &hfield_data_flat);

        Ok(Self {
            geoms,
            tri_verts: bvh.tri_verts,
            mesh_tri_range,
            mesh_aabb,
            hfields: compiled_hfields,
            cameras,
            cam_rays,
            cfg,
            device: base_device,
            cached_geom_pose: None,
            cached_body_pose: None,
            depth_buffers,
            #[cfg(target_os = "macos")]
            metal_scene,
        })
    }

    pub fn ngeom(&self) -> usize {
        self.geoms.len()
    }

    pub fn ncam(&self) -> usize {
        self.cameras.len()
    }

    pub fn cameras(&self) -> &[Camera] {
        &self.cameras
    }

    pub fn camera_resolution(&self, camera_index: usize) -> Result<[u32; 2]> {
        let cam = self.cam_rays.get(camera_index).ok_or_else(|| {
            Error::Invalid(format!(
                "camera_index {} out of range (ncam = {})",
                camera_index,
                self.cameras.len()
            ))
        })?;
        Ok([cam.width, cam.height])
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn refit_bvh(&mut self, pose: Option<&RayPose>) -> Result<()> {
        match pose {
            Some(p) => {
                let clean = RayPose {
                    xpos: p.xpos.clone().without_autodiff(),
                    xquat: p.xquat.clone().without_autodiff(),
                };
                let (gpos, gquat) = geom_poses(self, &clean)?;
                self.cached_geom_pose = Some((gpos, gquat));
                self.cached_body_pose = Some(clean);
            }
            None => {
                self.cached_geom_pose = None;
                self.cached_body_pose = None;
            }
        }
        Ok(())
    }

    pub fn render(&mut self, pose: Option<&RayPose>) -> Result<()> {
        if let Some(p) = pose {
            self.refit_bvh(Some(p))?;
        }
        if !self.cfg.render_depth {
            return Ok(());
        }

        let body_pose = self.cached_body_pose.as_ref();
        let filter = RayFilter {
            geomgroup: self.cfg.geomgroup,
            flg_static: self.cfg.flg_static,
            max_dist: self.cfg.max_dist,
            compute_normal: false,
        };

        let mut new_depths = Vec::with_capacity(self.cameras.len());
        for cam_idx in 0..self.cameras.len() {
            let cam = &self.cameras[cam_idx];
            let cr = &self.cam_rays[cam_idx];

            let (world_starts, world_dirs) = if cam.body > 0
                && let Some(bp) = body_pose
            {
                let [n, nb, p3] = bp.xpos.dims();
                let [nq, nbq, q4] = bp.xquat.dims();
                if p3 != 3 || q4 != 4 || n != nq || nb != nbq || cam.body >= nb {
                    return Err(Error::ShapeMismatch {
                        context: "render camera body pose",
                        expected: format!("[N, >{}, 3/4]", cam.body),
                        actual: format!("xpos={:?}, xquat={:?}", bp.xpos.dims(), bp.xquat.dims()),
                    });
                }
                let bpos = bp.xpos.clone().slice([0..n, cam.body..cam.body + 1, 0..3]);
                let bquat = bp.xquat.clone().slice([0..n, cam.body..cam.body + 1, 0..4]);
                let cpos_3 = cr.cam_pos.clone().unsqueeze_dim::<3>(1);
                let cquat_3 = cr.cam_quat.clone().unsqueeze_dim::<3>(1);
                let (w_cpos, w_cquat) = match cam.mode {
                    CameraMode::Track | CameraMode::TrackCom => (
                        (bpos + cpos_3).squeeze_dim::<2>(1),
                        cr.cam_quat.clone().repeat_dim(0, n),
                    ),
                    _ => {
                        let rot_cpos = ray_burn::quat_rotate_tensor3(&bquat, &cpos_3);
                        let wq = ray_burn::quat_mul_tensor3(&bquat, &cquat_3);
                        (
                            (bpos + rot_cpos).squeeze_dim::<2>(1),
                            wq.squeeze_dim::<2>(1),
                        )
                    }
                };
                transform_rays(&w_cpos, &w_cquat, &cr.starts, &cr.dirs, cr.zero_starts)?
            } else {
                transform_rays(
                    &cr.cam_pos,
                    &cr.cam_quat,
                    &cr.starts,
                    &cr.dirs,
                    cr.zero_starts,
                )?
            };

            let out = rays(
                self,
                None,
                &world_starts,
                &world_dirs,
                &filter,
                cr.bodyexclude.as_ref(),
            )?;
            let [n_out, _] = out.dist.dims();
            let depth_flat = out.dist.clamp_min(0.0) * cr.cos_z.clone();
            let depth = depth_flat.reshape([n_out, cr.height as usize, cr.width as usize]);
            new_depths.push(Some(depth));
        }
        self.depth_buffers = new_depths;
        Ok(())
    }

    pub fn get_depth(&self, camera_index: usize, depth_scale: f32) -> Result<Tensor<3>> {
        let slot = self.depth_buffers.get(camera_index).ok_or_else(|| {
            Error::Invalid(format!(
                "camera_index {} out of range (ncam = {})",
                camera_index,
                self.cameras.len()
            ))
        })?;
        let raw = slot.as_ref().ok_or_else(|| {
            Error::Invalid(format!(
                "depth buffer for camera {} is empty; call render first",
                camera_index
            ))
        })?;
        if depth_scale > 0.0 && depth_scale.is_finite() {
            Ok(raw.clone().div_scalar(depth_scale).clamp(0.0, 1.0))
        } else {
            Ok(raw.clone())
        }
    }
}

pub fn create_render_context(
    model: &EngineModel,
    cfg: RenderContextCfg,
    device: &Device,
) -> Result<RenderContext> {
    RenderContext::from_model(model, cfg, device)
}

pub fn refit_bvh(rc: &mut RenderContext, pose: Option<&RayPose>) -> Result<()> {
    rc.refit_bvh(pose)
}

pub fn render(rc: &mut RenderContext, pose: Option<&RayPose>) -> Result<()> {
    rc.render(pose)
}

pub fn get_depth(rc: &RenderContext, camera_index: usize, depth_scale: f32) -> Result<Tensor<3>> {
    rc.get_depth(camera_index, depth_scale)
}

pub fn transform_rays(
    pos_w: &Tensor<2>,
    quat_w: &Tensor<2>,
    local_starts: &Tensor<2>,
    local_dirs: &Tensor<2>,
    zero_starts: bool,
) -> Result<(Tensor<3>, Tensor<3>)> {
    let [np, p3] = pos_w.dims();
    let [nq, q4] = quat_w.dims();
    let [ls_r, ls3] = local_starts.dims();
    let [ld_r, ld3] = local_dirs.dims();
    if p3 != 3 || q4 != 4 || ls3 != 3 || ld3 != 3 || np == 0 || nq == 0 || ld_r == 0 {
        return Err(Error::ShapeMismatch {
            context: "transform_rays",
            expected: "pos_w=[N|1,3], quat_w=[N|1,4], local_starts=[R,3], local_dirs=[R,3]".into(),
            actual: format!(
                "pos_w={:?}, quat_w={:?}, local_starts={:?}, local_dirs={:?}",
                pos_w.dims(),
                quat_w.dims(),
                local_starts.dims(),
                local_dirs.dims()
            ),
        });
    }
    if !zero_starts && ls_r != ld_r {
        return Err(Error::ShapeMismatch {
            context: "transform_rays local_starts",
            expected: format!("[{}, 3]", ld_r),
            actual: format!("[{}, 3]", ls_r),
        });
    }
    let n = if np == nq {
        np
    } else if np == 1 {
        nq
    } else if nq == 1 {
        np
    } else {
        return Err(Error::ShapeMismatch {
            context: "transform_rays world broadcast",
            expected: "matching world count or 1".into(),
            actual: format!("pos_w={}, quat_w={}", np, nq),
        });
    };

    #[cfg(target_os = "macos")]
    if let Some(res) = crate::ray_metal::transform_rays_metal(
        n,
        pos_w,
        quat_w,
        local_starts,
        local_dirs,
        zero_starts,
    ) {
        return Ok(res);
    }

    Ok(ray_burn::transform_rays_burn(
        n,
        pos_w,
        quat_w,
        local_starts,
        local_dirs,
        zero_starts,
    ))
}

pub fn geom_poses(rc: &RenderContext, pose: &RayPose) -> Result<(Tensor<3>, Tensor<3>)> {
    let [n, nb, p3] = pose.xpos.dims();
    let [nq, nbq, q4] = pose.xquat.dims();
    if n == 0 || p3 != 3 || q4 != 4 || n != nq || nb != nbq {
        return Err(Error::ShapeMismatch {
            context: "geom_poses",
            expected: "[N>0, nb, 3] and [N>0, nb, 4]".into(),
            actual: format!("xpos={:?}, xquat={:?}", pose.xpos.dims(), pose.xquat.dims()),
        });
    }
    for (gi, g) in rc.geoms.iter().enumerate() {
        if g.body >= nb {
            return Err(Error::Invalid(format!(
                "geom {} references body {} >= nb ({})",
                gi, g.body, nb
            )));
        }
    }
    if rc.geoms.is_empty() {
        let dev = pose.xpos.device();
        return Ok((
            Tensor::zeros([n, 0, 3], &dev),
            Tensor::zeros([n, 0, 4], &dev),
        ));
    }

    #[cfg(target_os = "macos")]
    if let Some(scene) = rc.metal_scene.as_ref()
        && let Some(res) = scene.geom_poses(pose)
    {
        return Ok(res);
    }

    Ok(ray_burn::geom_poses_burn(&rc.geoms, pose))
}

pub fn rays(
    rc: &RenderContext,
    pose: Option<&RayPose>,
    pnt: &Tensor<3>,
    vec: &Tensor<3>,
    filter: &RayFilter,
    bodyexclude: Option<&Tensor<1, Int>>,
) -> Result<RayOutput> {
    let [np, rp, p3] = pnt.dims();
    let [nv, rv, v3] = vec.dims();
    if p3 != 3 || v3 != 3 || rp != rv {
        return Err(Error::ShapeMismatch {
            context: "rays",
            expected: "[N|1, R, 3] for pnt and vec".into(),
            actual: format!("pnt={:?}, vec={:?}", pnt.dims(), vec.dims()),
        });
    }
    if np == 0 || nv == 0 || rp == 0 {
        return Err(Error::Invalid(
            "rays requires non-empty batch and ray dims".into(),
        ));
    }
    if let Some(excl) = bodyexclude {
        let [el] = excl.dims();
        if el != rp && el != 1 {
            return Err(Error::ShapeMismatch {
                context: "rays bodyexclude",
                expected: format!("[{}] or [1]", rp),
                actual: format!("[{}]", el),
            });
        }
    }

    let computed_pose = match pose {
        Some(p) => Some(geom_poses(rc, p)?),
        None => None,
    };
    let gpose_ref: Option<(&Tensor<3>, &Tensor<3>)> = match computed_pose.as_ref() {
        Some((gp, gq)) => Some((gp, gq)),
        None => rc.cached_geom_pose.as_ref().map(|(gp, gq)| (gp, gq)),
    };

    let ng_worlds = gpose_ref.map_or(1, |(gp, _)| gp.dims()[0]);
    let mut n = 1usize;
    for cand in [np, nv, ng_worlds] {
        if cand != 1 {
            if n == 1 {
                n = cand;
            } else if n != cand {
                return Err(Error::ShapeMismatch {
                    context: "rays world broadcast",
                    expected: format!("matching world count {} or 1", n),
                    actual: format!("pnt={}, vec={}, pose={}", np, nv, ng_worlds),
                });
            }
        }
    }

    if rc.geoms.is_empty() {
        let dev = pnt.device();
        let dist = Tensor::<2>::full([n, rp], -1.0f32, &dev);
        let geomid = Tensor::<2, Int>::full([n, rp], -1i32, &dev);
        let normal = filter
            .compute_normal
            .then(|| Tensor::<3>::zeros([n, rp, 3], &dev));
        return Ok(RayOutput {
            dist,
            geomid,
            normal,
        });
    }

    #[cfg(target_os = "macos")]
    if let Some(scene) = rc.metal_scene.as_ref()
        && let Some(out) = scene.rays(n, pnt, vec, gpose_ref, filter, bodyexclude)
    {
        return Ok(out);
    }

    ray_burn::rays_burn(rc, n, pnt, vec, gpose_ref, filter, bodyexclude)
}

pub fn ray(
    rc: &RenderContext,
    pose: Option<&RayPose>,
    pnt: &Tensor<2>,
    vec: &Tensor<2>,
    filter: &RayFilter,
    bodyexclude: i32,
) -> Result<SingleRayOutput> {
    let [_, p3] = pnt.dims();
    let [_, v3] = vec.dims();
    if p3 != 3 || v3 != 3 {
        return Err(Error::ShapeMismatch {
            context: "ray",
            expected: "[N|1, 3] for pnt and vec".into(),
            actual: format!("pnt={:?}, vec={:?}", pnt.dims(), vec.dims()),
        });
    }
    let pnt3 = pnt.clone().unsqueeze_dim::<3>(1);
    let vec3 = vec.clone().unsqueeze_dim::<3>(1);
    let excl = (bodyexclude >= 0).then(|| {
        Tensor::<1, Int>::from_data(TensorData::new(vec![bodyexclude], [1]), &pnt.device())
    });
    let out = rays(rc, pose, &pnt3, &vec3, filter, excl.as_ref())?;
    Ok(SingleRayOutput {
        dist: out.dist.squeeze_dim::<1>(1),
        geomid: out.geomid.squeeze_dim::<1>(1),
        normal: out.normal.map(|n| n.squeeze_dim::<2>(1)),
    })
}
