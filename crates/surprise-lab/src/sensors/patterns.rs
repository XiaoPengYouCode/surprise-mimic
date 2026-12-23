use crate::{Error, Result};
use burn::tensor::{Device, Tensor, TensorData};
use serde::{Deserialize, Serialize};

fn default_down_dir() -> [f32; 3] {
    [0.0, 0.0, -1.0]
}

fn default_focal_length() -> f32 {
    24.0
}

fn default_horizontal_aperture() -> f32 {
    20.955
}

fn default_bpearl_hfov() -> f32 {
    360.0
}

fn default_bpearl_hres() -> f32 {
    10.0
}

fn default_bpearl_vangles() -> Vec<f32> {
    vec![
        89.5, 86.6875, 83.875, 81.0625, 78.25, 75.4375, 72.625, 69.8125, 67.0, 64.1875, 61.375,
        58.5625, 55.75, 52.9375, 50.125, 47.3125, 44.5, 41.6875, 38.875, 36.0625, 33.25, 30.4375,
        27.625, 24.8125, 22.0, 19.1875, 16.375, 13.5625, 10.75, 7.9375, 5.125, 2.3125,
    ]
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GridOrdering {
    #[default]
    Xy,
    Yx,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GridPatternCfg {
    pub resolution: f32,
    pub size: [f32; 2],
    #[serde(default = "default_down_dir")]
    pub direction: [f32; 3],
    #[serde(default)]
    pub ordering: GridOrdering,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PinholeCameraPatternCfg {
    #[serde(default = "default_focal_length")]
    pub focal_length: f32,
    #[serde(default = "default_horizontal_aperture")]
    pub horizontal_aperture: f32,
    #[serde(default)]
    pub vertical_aperture: Option<f32>,
    #[serde(default)]
    pub horizontal_aperture_offset: f32,
    #[serde(default)]
    pub vertical_aperture_offset: f32,
    pub height: usize,
    pub width: usize,
}

impl PinholeCameraPatternCfg {
    pub fn from_intrinsic_matrix(
        intrinsic_matrix: [f32; 9],
        height: usize,
        width: usize,
        focal_length: f32,
    ) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(Error::InvalidConfig {
                field: "ray_pattern.pinhole_camera",
                reason: format!("width and height must be > 0, got ({width}, {height})"),
            });
        }
        if !focal_length.is_finite() || focal_length <= 0.0 {
            return Err(Error::InvalidConfig {
                field: "ray_pattern.pinhole_camera.focal_length",
                reason: format!("focal_length must be finite and > 0, got {focal_length}"),
            });
        }
        if !intrinsic_matrix.iter().all(|v| v.is_finite()) {
            return Err(Error::InvalidConfig {
                field: "ray_pattern.pinhole_camera.intrinsic_matrix",
                reason: "intrinsic_matrix entries must be finite".into(),
            });
        }
        let fx = intrinsic_matrix[0];
        let cx = intrinsic_matrix[2];
        let fy = intrinsic_matrix[4];
        let cy = intrinsic_matrix[5];
        if fx <= 0.0 || fy <= 0.0 {
            return Err(Error::InvalidConfig {
                field: "ray_pattern.pinhole_camera.intrinsic_matrix",
                reason: format!("focal lengths fx={fx}, fy={fy} must be > 0"),
            });
        }
        let w = width as f32;
        let h = height as f32;
        let horizontal_aperture = w * focal_length / fx;
        let vertical_aperture = h * focal_length / fy;
        let horizontal_aperture_offset = (0.5 * w - cx) * focal_length / fx;
        let vertical_aperture_offset = (cy - 0.5 * h) * focal_length / fy;
        Ok(Self {
            focal_length,
            horizontal_aperture,
            vertical_aperture: Some(vertical_aperture),
            horizontal_aperture_offset,
            vertical_aperture_offset,
            height,
            width,
        })
    }

    pub fn from_model_camera(
        cam: &surprise_model::Camera,
        fallback_width: usize,
        fallback_height: usize,
    ) -> Result<Self> {
        let (width, height) =
            if cam.resolution[0] > 0 && cam.resolution[1] > 0 && cam.resolution != [1, 1] {
                (cam.resolution[0] as usize, cam.resolution[1] as usize)
            } else {
                (fallback_width, fallback_height)
            };
        if width == 0 || height == 0 {
            return Err(Error::InvalidConfig {
                field: "ray_pattern.pinhole_camera",
                reason: format!("width and height must be > 0, got ({width}, {height})"),
            });
        }
        if !cam.sensorsize.iter().all(|v| v.is_finite())
            || cam.sensorsize[0] < 0.0
            || cam.sensorsize[1] < 0.0
        {
            return Err(Error::InvalidConfig {
                field: "ray_pattern.pinhole_camera.sensorsize",
                reason: format!(
                    "camera `{}` sensorsize must be finite and >= 0, got {:?}",
                    cam.name, cam.sensorsize
                ),
            });
        }
        if !cam.intrinsic.iter().all(|v| v.is_finite()) {
            return Err(Error::InvalidConfig {
                field: "ray_pattern.pinhole_camera.intrinsic",
                reason: format!(
                    "camera `{}` intrinsic must be finite, got {:?}",
                    cam.name, cam.intrinsic
                ),
            });
        }
        if cam.intrinsic[0] > 0.0 && cam.sensorsize[0] > 0.0 {
            if cam.intrinsic[1] < 0.0 {
                return Err(Error::InvalidConfig {
                    field: "ray_pattern.pinhole_camera.intrinsic",
                    reason: format!(
                        "camera `{}` fy must be >= 0, got {}",
                        cam.name, cam.intrinsic[1]
                    ),
                });
            }
            let sx = cam.sensorsize[0];
            let sy = if cam.sensorsize[1] > 0.0 {
                cam.sensorsize[1]
            } else {
                sx * (height as f64) / (width as f64)
            };
            let fx = cam.intrinsic[0];
            let fy = if cam.intrinsic[1] > 0.0 {
                cam.intrinsic[1]
            } else {
                fx
            };
            let cx = cam.intrinsic[2];
            let cy = cam.intrinsic[3];
            let ratio = fx / fy;
            return Ok(Self {
                focal_length: fx as f32,
                horizontal_aperture: sx as f32,
                vertical_aperture: Some((sy * ratio) as f32),
                horizontal_aperture_offset: -(cx as f32),
                vertical_aperture_offset: -((cy * ratio) as f32),
                height,
                width,
            });
        }
        if cam.intrinsic[0] > 0.0 {
            if cam.intrinsic[1] < 0.0 {
                return Err(Error::InvalidConfig {
                    field: "ray_pattern.pinhole_camera.intrinsic",
                    reason: format!(
                        "camera `{}` fy must be >= 0, got {}",
                        cam.name, cam.intrinsic[1]
                    ),
                });
            }
            let fx = cam.intrinsic[0] as f32;
            let fy = if cam.intrinsic[1] > 0.0 {
                cam.intrinsic[1] as f32
            } else {
                fx
            };
            let cx = (0.5 * (width as f64) + cam.intrinsic[2]) as f32;
            let cy = (0.5 * (height as f64) + cam.intrinsic[3]) as f32;
            return Self::from_intrinsic_matrix(
                [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0],
                height,
                width,
                default_focal_length(),
            );
        }
        if !cam.fovy.is_finite() || cam.fovy <= 0.0 || cam.fovy >= 180.0 {
            return Err(Error::InvalidConfig {
                field: "ray_pattern.pinhole_camera.fovy",
                reason: format!(
                    "camera `{}` fovy must be in (0, 180), got {}",
                    cam.name, cam.fovy
                ),
            });
        }
        let focal_length = default_focal_length();
        let v_ap = 2.0 * f64::from(focal_length) * (cam.fovy.to_radians() * 0.5).tan();
        let h_ap = v_ap * (width as f64) / (height as f64);
        Ok(Self {
            focal_length,
            horizontal_aperture: h_ap as f32,
            vertical_aperture: Some(v_ap as f32),
            horizontal_aperture_offset: 0.0,
            vertical_aperture_offset: 0.0,
            height,
            width,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LidarPatternCfg {
    pub channels: usize,
    pub vertical_fov_range: [f32; 2],
    pub horizontal_fov_range: [f32; 2],
    pub horizontal_res: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BpearlPatternCfg {
    #[serde(default = "default_bpearl_hfov")]
    pub horizontal_fov: f32,
    #[serde(default = "default_bpearl_hres")]
    pub horizontal_res: f32,
    #[serde(default = "default_bpearl_vangles")]
    pub vertical_ray_angles: Vec<f32>,
}

impl Default for BpearlPatternCfg {
    fn default() -> Self {
        Self {
            horizontal_fov: default_bpearl_hfov(),
            horizontal_res: default_bpearl_hres(),
            vertical_ray_angles: default_bpearl_vangles(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum RayPatternCfg {
    Grid(GridPatternCfg),
    PinholeCamera(PinholeCameraPatternCfg),
    Lidar(LidarPatternCfg),
    Bpearl(BpearlPatternCfg),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CameraConvention {
    #[default]
    World,
    Ros,
    OpenGl,
}

#[must_use]
pub fn convention_to_opengl_quat(convention: CameraConvention) -> [f32; 4] {
    match convention {
        CameraConvention::OpenGl => [1.0, 0.0, 0.0, 0.0],
        CameraConvention::Ros => [0.0, 1.0, 0.0, 0.0],
        CameraConvention::World => [0.5, 0.5, -0.5, -0.5],
    }
}

#[derive(Clone)]
pub struct CompiledRayPattern {
    pub ray_starts: Tensor<2>,
    pub ray_directions: Tensor<2>,
    pub optical_axis_cos: Option<Tensor<2>>,
    pub shape: [usize; 2],
    pub num_rays: usize,
    pub zero_starts: bool,
}

fn grid_axis_count(length: f32, resolution: f32) -> usize {
    ((f64::from(length) / f64::from(resolution)) + 1e-6).floor() as usize + 1
}

fn horizontal_sweep_angles(range_deg: [f32; 2], res_deg: f32) -> Vec<f64> {
    let start = f64::from(range_deg[0]);
    let end = f64::from(range_deg[1]);
    let step = f64::from(res_deg);
    let span = (end - start).max(0.0);
    let steps = ((span / step) + 1e-6).floor() as usize;
    let mut angles: Vec<f64> = (0..=steps).map(|i| start + (i as f64) * step).collect();
    if angles.len() > 1
        && let Some(&last) = angles.last()
        && (last - start - 360.0).abs() < 1e-4
    {
        angles.pop();
    }
    angles
}

fn compile_spherical(
    v_angles_deg: &[f64],
    h_angles_deg: &[f64],
    device: &Device,
) -> Result<CompiledRayPattern> {
    let n_v = v_angles_deg.len();
    let n_h = h_angles_deg.len();
    let num_rays = n_v.checked_mul(n_h).ok_or_else(|| Error::InvalidConfig {
        field: "ray_pattern",
        reason: "ray count overflow".into(),
    })?;
    let mut dirs = Vec::with_capacity(num_rays * 3);
    for &v_deg in v_angles_deg {
        let v = v_deg.to_radians();
        let cos_v = v.cos();
        let sin_v = v.sin();
        for &h_deg in h_angles_deg {
            let h = h_deg.to_radians();
            let dx = cos_v * h.cos();
            let dy = cos_v * h.sin();
            let dz = sin_v;
            let inv_norm = 1.0 / (dx * dx + dy * dy + dz * dz).sqrt();
            dirs.push((dx * inv_norm) as f32);
            dirs.push((dy * inv_norm) as f32);
            dirs.push((dz * inv_norm) as f32);
        }
    }
    Ok(CompiledRayPattern {
        ray_starts: Tensor::zeros([num_rays, 3], device),
        ray_directions: Tensor::from_data(TensorData::new(dirs, [num_rays, 3]), device),
        optical_axis_cos: None,
        shape: [n_v, n_h],
        num_rays,
        zero_starts: true,
    })
}

impl RayPatternCfg {
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Grid(cfg) => {
                if !cfg.resolution.is_finite() || cfg.resolution <= 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "ray_pattern.grid.resolution",
                        reason: format!(
                            "resolution must be finite and > 0, got {}",
                            cfg.resolution
                        ),
                    });
                }
                if !cfg.size[0].is_finite()
                    || !cfg.size[1].is_finite()
                    || cfg.size[0] <= 0.0
                    || cfg.size[1] <= 0.0
                {
                    return Err(Error::InvalidConfig {
                        field: "ray_pattern.grid.size",
                        reason: format!("size must be finite and > 0, got {:?}", cfg.size),
                    });
                }
                if !cfg.direction.iter().all(|v| v.is_finite()) {
                    return Err(Error::InvalidConfig {
                        field: "ray_pattern.grid.direction",
                        reason: format!("direction must be finite, got {:?}", cfg.direction),
                    });
                }
                let norm = (cfg.direction[0] * cfg.direction[0]
                    + cfg.direction[1] * cfg.direction[1]
                    + cfg.direction[2] * cfg.direction[2])
                    .sqrt();
                if norm <= 1e-6 {
                    return Err(Error::InvalidConfig {
                        field: "ray_pattern.grid.direction",
                        reason: "direction must have non-zero length".into(),
                    });
                }
                let nx = grid_axis_count(cfg.size[0], cfg.resolution);
                let ny = grid_axis_count(cfg.size[1], cfg.resolution);
                if nx.checked_mul(ny).is_none() {
                    return Err(Error::InvalidConfig {
                        field: "ray_pattern.grid",
                        reason: "grid ray count overflow".into(),
                    });
                }
            }
            Self::PinholeCamera(cfg) => {
                if cfg.width == 0 || cfg.height == 0 {
                    return Err(Error::InvalidConfig {
                        field: "ray_pattern.pinhole_camera",
                        reason: format!(
                            "width and height must be > 0, got ({}, {})",
                            cfg.width, cfg.height
                        ),
                    });
                }
                if !cfg.focal_length.is_finite() || cfg.focal_length <= 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "ray_pattern.pinhole_camera.focal_length",
                        reason: format!(
                            "focal_length must be finite and > 0, got {}",
                            cfg.focal_length
                        ),
                    });
                }
                if !cfg.horizontal_aperture.is_finite() || cfg.horizontal_aperture <= 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "ray_pattern.pinhole_camera.horizontal_aperture",
                        reason: format!(
                            "horizontal_aperture must be finite and > 0, got {}",
                            cfg.horizontal_aperture
                        ),
                    });
                }
                if let Some(va) = cfg.vertical_aperture
                    && (!va.is_finite() || va <= 0.0)
                {
                    return Err(Error::InvalidConfig {
                        field: "ray_pattern.pinhole_camera.vertical_aperture",
                        reason: format!("vertical_aperture must be finite and > 0, got {va}"),
                    });
                }
                if !cfg.horizontal_aperture_offset.is_finite()
                    || !cfg.vertical_aperture_offset.is_finite()
                {
                    return Err(Error::InvalidConfig {
                        field: "ray_pattern.pinhole_camera.aperture_offset",
                        reason: "aperture offsets must be finite".into(),
                    });
                }
                if cfg.height.checked_mul(cfg.width).is_none() {
                    return Err(Error::InvalidConfig {
                        field: "ray_pattern.pinhole_camera",
                        reason: "pixel count overflow".into(),
                    });
                }
            }
            Self::Lidar(cfg) => {
                if cfg.channels == 0 {
                    return Err(Error::InvalidConfig {
                        field: "ray_pattern.lidar.channels",
                        reason: "channels must be > 0".into(),
                    });
                }
                if !cfg.vertical_fov_range[0].is_finite()
                    || !cfg.vertical_fov_range[1].is_finite()
                    || cfg.vertical_fov_range[0] > cfg.vertical_fov_range[1]
                {
                    return Err(Error::InvalidConfig {
                        field: "ray_pattern.lidar.vertical_fov_range",
                        reason: format!("invalid vertical_fov_range {:?}", cfg.vertical_fov_range),
                    });
                }
                if !cfg.horizontal_fov_range[0].is_finite()
                    || !cfg.horizontal_fov_range[1].is_finite()
                    || cfg.horizontal_fov_range[0] > cfg.horizontal_fov_range[1]
                    || (cfg.horizontal_fov_range[1] - cfg.horizontal_fov_range[0]) > 360.0 + 1e-4
                {
                    return Err(Error::InvalidConfig {
                        field: "ray_pattern.lidar.horizontal_fov_range",
                        reason: format!(
                            "invalid horizontal_fov_range {:?}",
                            cfg.horizontal_fov_range
                        ),
                    });
                }
                if !cfg.horizontal_res.is_finite() || cfg.horizontal_res <= 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "ray_pattern.lidar.horizontal_res",
                        reason: format!(
                            "horizontal_res must be finite and > 0, got {}",
                            cfg.horizontal_res
                        ),
                    });
                }
                let n_h =
                    horizontal_sweep_angles(cfg.horizontal_fov_range, cfg.horizontal_res).len();
                if cfg.channels.checked_mul(n_h).is_none() {
                    return Err(Error::InvalidConfig {
                        field: "ray_pattern.lidar",
                        reason: "lidar ray count overflow".into(),
                    });
                }
            }
            Self::Bpearl(cfg) => {
                if !cfg.horizontal_fov.is_finite()
                    || cfg.horizontal_fov <= 0.0
                    || cfg.horizontal_fov > 360.0
                {
                    return Err(Error::InvalidConfig {
                        field: "ray_pattern.bpearl.horizontal_fov",
                        reason: format!(
                            "horizontal_fov must be in (0, 360], got {}",
                            cfg.horizontal_fov
                        ),
                    });
                }
                if !cfg.horizontal_res.is_finite() || cfg.horizontal_res <= 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "ray_pattern.bpearl.horizontal_res",
                        reason: format!(
                            "horizontal_res must be finite and > 0, got {}",
                            cfg.horizontal_res
                        ),
                    });
                }
                if cfg.vertical_ray_angles.is_empty()
                    || !cfg.vertical_ray_angles.iter().all(|v| v.is_finite())
                {
                    return Err(Error::InvalidConfig {
                        field: "ray_pattern.bpearl.vertical_ray_angles",
                        reason: "vertical_ray_angles must be non-empty and finite".into(),
                    });
                }
                let half = 0.5 * cfg.horizontal_fov;
                let n_h = horizontal_sweep_angles([-half, half], cfg.horizontal_res).len();
                if cfg.vertical_ray_angles.len().checked_mul(n_h).is_none() {
                    return Err(Error::InvalidConfig {
                        field: "ray_pattern.bpearl",
                        reason: "bpearl ray count overflow".into(),
                    });
                }
            }
        }
        Ok(())
    }

    pub fn grid_shape(&self) -> Result<[usize; 2]> {
        self.validate()?;
        Ok(match self {
            Self::Grid(cfg) => {
                let nx = grid_axis_count(cfg.size[0], cfg.resolution);
                let ny = grid_axis_count(cfg.size[1], cfg.resolution);
                match cfg.ordering {
                    GridOrdering::Xy => [ny, nx],
                    GridOrdering::Yx => [nx, ny],
                }
            }
            Self::PinholeCamera(cfg) => [cfg.height, cfg.width],
            Self::Lidar(cfg) => [
                cfg.channels,
                horizontal_sweep_angles(cfg.horizontal_fov_range, cfg.horizontal_res).len(),
            ],
            Self::Bpearl(cfg) => {
                let half = 0.5 * cfg.horizontal_fov;
                [
                    cfg.vertical_ray_angles.len(),
                    horizontal_sweep_angles([-half, half], cfg.horizontal_res).len(),
                ]
            }
        })
    }

    pub fn num_rays(&self) -> Result<usize> {
        let [a, b] = self.grid_shape()?;
        a.checked_mul(b).ok_or_else(|| Error::InvalidConfig {
            field: "ray_pattern",
            reason: "ray count overflow".into(),
        })
    }
}

pub fn compile_pattern(pattern: &RayPatternCfg, device: &Device) -> Result<CompiledRayPattern> {
    pattern.validate()?;
    match pattern {
        RayPatternCfg::Grid(cfg) => {
            let nx = grid_axis_count(cfg.size[0], cfg.resolution);
            let ny = grid_axis_count(cfg.size[1], cfg.resolution);
            let num_rays = nx.checked_mul(ny).ok_or_else(|| Error::InvalidConfig {
                field: "ray_pattern.grid",
                reason: "grid ray count overflow".into(),
            })?;
            let dir_norm = (cfg.direction[0] * cfg.direction[0]
                + cfg.direction[1] * cfg.direction[1]
                + cfg.direction[2] * cfg.direction[2])
                .sqrt();
            let unit_dir = [
                cfg.direction[0] / dir_norm,
                cfg.direction[1] / dir_norm,
                cfg.direction[2] / dir_norm,
            ];
            let xs: Vec<f32> = (0..nx)
                .map(|i| {
                    (-0.5 * f64::from(cfg.size[0]) + (i as f64) * f64::from(cfg.resolution)) as f32
                })
                .collect();
            let ys: Vec<f32> = (0..ny)
                .map(|i| {
                    (-0.5 * f64::from(cfg.size[1]) + (i as f64) * f64::from(cfg.resolution)) as f32
                })
                .collect();
            let mut starts = Vec::with_capacity(num_rays * 3);
            match cfg.ordering {
                GridOrdering::Xy => {
                    for &y in &ys {
                        for &x in &xs {
                            starts.push(x);
                            starts.push(y);
                            starts.push(0.0);
                        }
                    }
                }
                GridOrdering::Yx => {
                    for &x in &xs {
                        for &y in &ys {
                            starts.push(x);
                            starts.push(y);
                            starts.push(0.0);
                        }
                    }
                }
            }
            let mut dirs = Vec::with_capacity(num_rays * 3);
            for _ in 0..num_rays {
                dirs.extend_from_slice(&unit_dir);
            }
            Ok(CompiledRayPattern {
                ray_starts: Tensor::from_data(TensorData::new(starts, [num_rays, 3]), device),
                ray_directions: Tensor::from_data(TensorData::new(dirs, [num_rays, 3]), device),
                optical_axis_cos: None,
                shape: match cfg.ordering {
                    GridOrdering::Xy => [ny, nx],
                    GridOrdering::Yx => [nx, ny],
                },
                num_rays,
                zero_starts: false,
            })
        }
        RayPatternCfg::PinholeCamera(cfg) => {
            let num_rays =
                cfg.height
                    .checked_mul(cfg.width)
                    .ok_or_else(|| Error::InvalidConfig {
                        field: "ray_pattern.pinhole_camera",
                        reason: "pixel count overflow".into(),
                    })?;
            let v_ap = cfg
                .vertical_aperture
                .unwrap_or(cfg.horizontal_aperture * (cfg.height as f32) / (cfg.width as f32));
            let w_f = cfg.width as f32;
            let h_f = cfg.height as f32;
            let mut dirs = Vec::with_capacity(num_rays * 3);
            let mut cos_vals = Vec::with_capacity(num_rays);
            for r in 0..cfg.height {
                let v = 0.5 - (r as f32 + 0.5) / h_f;
                let dy = v * v_ap + cfg.vertical_aperture_offset;
                for c in 0..cfg.width {
                    let u = (c as f32 + 0.5) / w_f - 0.5;
                    let dx = u * cfg.horizontal_aperture + cfg.horizontal_aperture_offset;
                    let dz = -cfg.focal_length;
                    let inv_norm = 1.0 / (dx * dx + dy * dy + dz * dz).sqrt();
                    let nx = dx * inv_norm;
                    let ny = dy * inv_norm;
                    let nz = dz * inv_norm;
                    dirs.push(nx);
                    dirs.push(ny);
                    dirs.push(nz);
                    cos_vals.push(-nz);
                }
            }
            Ok(CompiledRayPattern {
                ray_starts: Tensor::zeros([num_rays, 3], device),
                ray_directions: Tensor::from_data(TensorData::new(dirs, [num_rays, 3]), device),
                optical_axis_cos: Some(Tensor::from_data(
                    TensorData::new(cos_vals, [1, num_rays]),
                    device,
                )),
                shape: [cfg.height, cfg.width],
                num_rays,
                zero_starts: true,
            })
        }
        RayPatternCfg::Lidar(cfg) => {
            let v_min = f64::from(cfg.vertical_fov_range[0]);
            let v_max = f64::from(cfg.vertical_fov_range[1]);
            let v_angles: Vec<f64> = if cfg.channels == 1 {
                vec![0.5 * (v_min + v_max)]
            } else {
                let denom = (cfg.channels - 1) as f64;
                (0..cfg.channels)
                    .map(|i| v_min + (v_max - v_min) * (i as f64) / denom)
                    .collect()
            };
            let h_angles = horizontal_sweep_angles(cfg.horizontal_fov_range, cfg.horizontal_res);
            compile_spherical(&v_angles, &h_angles, device)
        }
        RayPatternCfg::Bpearl(cfg) => {
            let v_angles: Vec<f64> = cfg
                .vertical_ray_angles
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            let half = 0.5 * cfg.horizontal_fov;
            let h_angles = horizontal_sweep_angles([-half, half], cfg.horizontal_res);
            compile_spherical(&v_angles, &h_angles, device)
        }
    }
}
