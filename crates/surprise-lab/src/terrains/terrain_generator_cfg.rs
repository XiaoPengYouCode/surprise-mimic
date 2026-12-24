//! Isaac Lab-aligned procedural terrain generator (`TerrainCfg`, `TerrainGeneratorCfg`,
//! `SubTerrainCfg`).
//!
//! Generates either multi-tile curriculum heightfields (`Flat`, `RandomUniform`, `Wave`,
//! `PyramidSloped`, `DiscreteObstacles`) or exact 90° box-based stair terrains
//! (`MeshPyramidStairs`, `MeshInvertedPyramidStairs`, `Flat`) that plug into physics engines,
//! differentiable `TerrainSampler`, and BVH ray casting.

use crate::{Error, Result};
use serde::{Deserialize, Serialize};

const DEFAULT_BASE_THICKNESS: f64 = 0.25;

fn default_platform_width() -> f32 {
    1.0
}

/// Exact 90° concentric box pyramid stairs rising to a central landing
/// (`MeshPyramidStairsTerrainCfg`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeshPyramidStairsTerrainCfg {
    #[serde(default)]
    pub border_width: f32,
    pub step_height_range: [f32; 2],
    pub step_width: f32,
    #[serde(default = "default_platform_width")]
    pub platform_width: f32,
    #[serde(default)]
    pub holes: bool,
}

/// Exact 90° concentric box inverted pyramid stairs descending to a central pit
/// (`MeshInvertedPyramidStairsTerrainCfg`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeshInvertedPyramidStairsTerrainCfg {
    #[serde(default)]
    pub border_width: f32,
    pub step_height_range: [f32; 2],
    pub step_width: f32,
    #[serde(default = "default_platform_width")]
    pub platform_width: f32,
    #[serde(default)]
    pub holes: bool,
}

/// Individual procedural sub-terrain blueprint (mirrors Isaac Lab `Hf*` / `Mesh*` terrain configs).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum SubTerrainCfg {
    /// Level flat tile (`z = 0`).
    Flat,
    /// Smoothly interpolated uniform height noise (`HfRandomUniformTerrainCfg`).
    RandomUniform {
        min_height: f32,
        max_height: f32,
        step: f32,
        downsampled_scale: f32,
    },
    /// Smooth dual-axis sinusoidal waves (`HfWaveTerrainCfg`).
    Wave { amplitude: f32, num_waves: f32 },
    /// Four-sided pyramid ramp with a flat central spawn platform (`HfPyramidSlopedTerrainCfg`).
    PyramidSloped {
        slope_range: [f32; 2],
        platform_width: f32,
        inverted: bool,
    },
    /// Discrete raised/recessed rectangular boxes around a flat spawn platform
    /// (`HfDiscreteObstaclesTerrainCfg`).
    DiscreteObstacles {
        max_height: f32,
        obstacle_size: [f32; 2],
        num_obstacles: usize,
        platform_width: f32,
    },
    /// Exact 90° concentric box pyramid stairs (`MeshPyramidStairsTerrainCfg`).
    MeshPyramidStairs(MeshPyramidStairsTerrainCfg),
    /// Exact 90° concentric box inverted pyramid stairs (`MeshInvertedPyramidStairsTerrainCfg`).
    MeshInvertedPyramidStairs(MeshInvertedPyramidStairsTerrainCfg),
}

impl SubTerrainCfg {
    #[must_use]
    pub fn is_mesh(&self) -> bool {
        matches!(
            self,
            Self::MeshPyramidStairs(_) | Self::MeshInvertedPyramidStairs(_)
        )
    }

    #[must_use]
    pub fn is_hfield_only(&self) -> bool {
        matches!(
            self,
            Self::RandomUniform { .. }
                | Self::Wave { .. }
                | Self::PyramidSloped { .. }
                | Self::DiscreteObstacles { .. }
        )
    }
}

/// Named sub-terrain entry with sampling proportion inside [`TerrainGeneratorCfg`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SubTerrainEntry {
    pub name: String,
    pub proportion: f32,
    pub cfg: SubTerrainCfg,
}

/// Multi-tile curriculum terrain generator configuration (`TerrainGeneratorCfg`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TerrainGeneratorCfg {
    pub seed: u64,
    /// Number of difficulty rows (`0..num_rows`).
    pub num_rows: usize,
    /// Number of terrain columns partitioned across `sub_terrains` by `proportion`.
    pub num_cols: usize,
    /// Physical `[size_x, size_y]` meters of each sub-terrain tile.
    pub tile_size: [f32; 2],
    /// Grid cell spacing in meters (hfield resolution or box sampler raster resolution).
    pub horizontal_scale: f32,
    /// Flat safety border width in meters around the entire terrain grid.
    pub border_width: f32,
    /// When `true`, row `r` scales difficulty linearly as `(r + 1) / num_rows`.
    pub curriculum: bool,
    pub sub_terrains: Vec<SubTerrainEntry>,
}

/// Scene terrain configuration (`TerrainImporterCfg` + `TerrainGeneratorCfg`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[non_exhaustive]
pub enum TerrainCfg {
    /// Infinite flat ground plane at `z = 0` (zero terrain overhead).
    #[default]
    Plane,
    /// Procedurally generated multi-tile terrain grid (`HeightField` or `Boxes`).
    Generator(TerrainGeneratorCfg),
}

impl TerrainCfg {
    /// Standard Isaac Lab-style rough locomotion mix (humanoids / general legged robots).
    #[must_use]
    pub fn rough_locomotion() -> Self {
        Self::Generator(TerrainGeneratorCfg {
            seed: 42,
            num_rows: 4,
            num_cols: 4,
            tile_size: [8.0, 8.0],
            horizontal_scale: 0.10,
            border_width: 2.0,
            curriculum: true,
            sub_terrains: vec![
                SubTerrainEntry {
                    name: "random_rough".into(),
                    proportion: 0.30,
                    cfg: SubTerrainCfg::RandomUniform {
                        min_height: -0.045,
                        max_height: 0.045,
                        step: 0.005,
                        downsampled_scale: 0.35,
                    },
                },
                SubTerrainEntry {
                    name: "wave".into(),
                    proportion: 0.25,
                    cfg: SubTerrainCfg::Wave {
                        amplitude: 0.075,
                        num_waves: 2.0,
                    },
                },
                SubTerrainEntry {
                    name: "pyramid_slope".into(),
                    proportion: 0.25,
                    cfg: SubTerrainCfg::PyramidSloped {
                        slope_range: [0.05, 0.22],
                        platform_width: 2.0,
                        inverted: false,
                    },
                },
                SubTerrainEntry {
                    name: "discrete_boxes".into(),
                    proportion: 0.20,
                    cfg: SubTerrainCfg::DiscreteObstacles {
                        max_height: 0.055,
                        obstacle_size: [0.5, 1.2],
                        num_obstacles: 28,
                        platform_width: 2.0,
                    },
                },
            ],
        })
    }

    /// Isaac Lab-aligned 90° box-based curriculum stairs mix (`stairs_up`, `stairs_down`, `flat`).
    #[must_use]
    pub fn stairs_locomotion() -> Self {
        Self::Generator(TerrainGeneratorCfg {
            seed: 42,
            num_rows: 5,
            num_cols: 5,
            tile_size: [8.0, 8.0],
            horizontal_scale: 0.02,
            border_width: 2.0,
            curriculum: true,
            sub_terrains: vec![
                SubTerrainEntry {
                    name: "stairs_up".into(),
                    proportion: 0.20,
                    cfg: SubTerrainCfg::MeshInvertedPyramidStairs(
                        MeshInvertedPyramidStairsTerrainCfg {
                            border_width: 1.0,
                            step_height_range: [0.00, 0.16],
                            step_width: 0.32,
                            platform_width: 2.0,
                            holes: false,
                        },
                    ),
                },
                SubTerrainEntry {
                    name: "stairs_up_wide".into(),
                    proportion: 0.20,
                    cfg: SubTerrainCfg::MeshInvertedPyramidStairs(
                        MeshInvertedPyramidStairsTerrainCfg {
                            border_width: 1.0,
                            step_height_range: [0.00, 0.16],
                            step_width: 0.50,
                            platform_width: 2.0,
                            holes: false,
                        },
                    ),
                },
                SubTerrainEntry {
                    name: "stairs_down".into(),
                    proportion: 0.20,
                    cfg: SubTerrainCfg::MeshPyramidStairs(MeshPyramidStairsTerrainCfg {
                        border_width: 1.0,
                        step_height_range: [0.00, 0.16],
                        step_width: 0.32,
                        platform_width: 2.0,
                        holes: false,
                    }),
                },
                SubTerrainEntry {
                    name: "stairs_down_wide".into(),
                    proportion: 0.20,
                    cfg: SubTerrainCfg::MeshPyramidStairs(MeshPyramidStairsTerrainCfg {
                        border_width: 1.0,
                        step_height_range: [0.00, 0.16],
                        step_width: 0.50,
                        platform_width: 2.0,
                        holes: false,
                    }),
                },
                SubTerrainEntry {
                    name: "flat".into(),
                    proportion: 0.20,
                    cfg: SubTerrainCfg::Flat,
                },
            ],
        })
    }

    /// Rough terrain mix tuned for SE3 SerialLeg's 6 cm wheels and 22 cm standing height:
    /// pronounced rolling hills, random cobbles, 14° pyramid ramps, and crisp discrete step blocks.
    #[must_use]
    pub fn serialleg_rough() -> Self {
        Self::Generator(TerrainGeneratorCfg {
            seed: 42,
            num_rows: 4,
            num_cols: 4,
            tile_size: [8.0, 8.0],
            horizontal_scale: 0.08,
            border_width: 2.0,
            curriculum: true,
            sub_terrains: vec![
                SubTerrainEntry {
                    name: "random_rough".into(),
                    proportion: 0.25,
                    cfg: SubTerrainCfg::RandomUniform {
                        min_height: -0.038,
                        max_height: 0.038,
                        step: 0.004,
                        downsampled_scale: 0.28,
                    },
                },
                SubTerrainEntry {
                    name: "wave".into(),
                    proportion: 0.25,
                    cfg: SubTerrainCfg::Wave {
                        amplitude: 0.115,
                        num_waves: 3.5,
                    },
                },
                SubTerrainEntry {
                    name: "pyramid_slope".into(),
                    proportion: 0.25,
                    cfg: SubTerrainCfg::PyramidSloped {
                        slope_range: [0.08, 0.24],
                        platform_width: 1.6,
                        inverted: false,
                    },
                },
                SubTerrainEntry {
                    name: "discrete_boxes".into(),
                    proportion: 0.25,
                    cfg: SubTerrainCfg::DiscreteObstacles {
                        max_height: 0.048,
                        obstacle_size: [0.40, 1.00],
                        num_obstacles: 36,
                        platform_width: 1.6,
                    },
                },
            ],
        })
    }

    #[must_use]
    pub fn is_plane(&self) -> bool {
        matches!(self, Self::Plane)
    }

    pub fn validate(&self) -> Result<()> {
        let Self::Generator(cfg) = self else {
            return Ok(());
        };
        if cfg.num_rows == 0 || cfg.num_cols == 0 {
            return Err(Error::InvalidConfig {
                field: "terrain.num_rows/num_cols",
                reason: "must be >= 1".into(),
            });
        }
        if !cfg.tile_size[0].is_finite()
            || !cfg.tile_size[1].is_finite()
            || cfg.tile_size[0] <= 0.0
            || cfg.tile_size[1] <= 0.0
        {
            return Err(Error::InvalidConfig {
                field: "terrain.tile_size",
                reason: format!("expected positive tile_size, got {:?}", cfg.tile_size),
            });
        }
        if !cfg.horizontal_scale.is_finite() || cfg.horizontal_scale <= 0.0 {
            return Err(Error::InvalidConfig {
                field: "terrain.horizontal_scale",
                reason: format!(
                    "expected finite positive horizontal_scale, got {}",
                    cfg.horizontal_scale
                ),
            });
        }
        if !cfg.border_width.is_finite() || cfg.border_width < 0.0 {
            return Err(Error::InvalidConfig {
                field: "terrain.border_width",
                reason: format!(
                    "expected finite border_width >= 0, got {}",
                    cfg.border_width
                ),
            });
        }
        if cfg.sub_terrains.is_empty() {
            return Err(Error::InvalidConfig {
                field: "terrain.sub_terrains",
                reason: "must specify at least one SubTerrainEntry".into(),
            });
        }
        let min_tile = cfg.tile_size[0].min(cfg.tile_size[1]);
        let mut has_hf = false;
        let mut has_mesh = false;
        let mut prop_sum = 0.0f32;
        for entry in &cfg.sub_terrains {
            if entry.name.trim().is_empty() {
                return Err(Error::InvalidConfig {
                    field: "terrain.sub_terrains.name",
                    reason: "sub-terrain name must be non-empty".into(),
                });
            }
            if !entry.proportion.is_finite() || entry.proportion <= 0.0 {
                return Err(Error::InvalidConfig {
                    field: "terrain.sub_terrains.proportion",
                    reason: format!("proportion must be > 0 for `{}`", entry.name),
                });
            }
            match entry.cfg {
                SubTerrainCfg::Flat => {}
                SubTerrainCfg::RandomUniform { .. }
                | SubTerrainCfg::Wave { .. }
                | SubTerrainCfg::PyramidSloped { .. }
                | SubTerrainCfg::DiscreteObstacles { .. } => {
                    has_hf = true;
                }
                SubTerrainCfg::MeshPyramidStairs(m) => {
                    has_mesh = true;
                    validate_mesh_stairs(
                        &entry.name,
                        m.border_width,
                        m.step_height_range,
                        m.step_width,
                        m.platform_width,
                        min_tile,
                        false,
                    )?;
                }
                SubTerrainCfg::MeshInvertedPyramidStairs(m) => {
                    has_mesh = true;
                    validate_mesh_stairs(
                        &entry.name,
                        m.border_width,
                        m.step_height_range,
                        m.step_width,
                        m.platform_width,
                        min_tile,
                        true,
                    )?;
                }
            }
            prop_sum += entry.proportion;
        }
        if has_hf && has_mesh {
            return Err(Error::InvalidConfig {
                field: "terrain.sub_terrains",
                reason: "cannot mix heightfield (Hf*) and box-mesh (Mesh*) sub-terrains in one generator"
                    .into(),
            });
        }
        if prop_sum <= 0.0 {
            return Err(Error::InvalidConfig {
                field: "terrain.sub_terrains.proportion",
                reason: "sum of proportions must be > 0".into(),
            });
        }
        Ok(())
    }

    /// Generates a materialized [`GeneratedTerrain`] (`None` for [`TerrainCfg::Plane`]).
    pub fn generate(&self) -> Result<Option<GeneratedTerrain>> {
        self.validate()?;
        match self {
            Self::Plane => Ok(None),
            Self::Generator(cfg) => Ok(Some(GeneratedTerrain::generate(cfg))),
        }
    }
}

fn validate_mesh_stairs(
    name: &str,
    border_width: f32,
    step_height_range: [f32; 2],
    step_width: f32,
    platform_width: f32,
    min_tile: f32,
    inverted: bool,
) -> Result<()> {
    if !border_width.is_finite() || border_width < 0.0 {
        return Err(Error::InvalidConfig {
            field: "terrain.sub_terrains.border_width",
            reason: format!("expected finite border_width >= 0 for `{name}`, got {border_width}"),
        });
    }
    let [min_h, max_h] = step_height_range;
    if !min_h.is_finite() || !max_h.is_finite() || min_h < 0.0 || min_h > max_h || max_h <= 0.0 {
        return Err(Error::InvalidConfig {
            field: "terrain.sub_terrains.step_height_range",
            reason: format!(
                "expected 0 <= min_h <= max_h and max_h > 0 for `{name}`, got {step_height_range:?}"
            ),
        });
    }
    if !step_width.is_finite() || step_width <= 0.0 {
        return Err(Error::InvalidConfig {
            field: "terrain.sub_terrains.step_width",
            reason: format!("expected finite step_width > 0 for `{name}`, got {step_width}"),
        });
    }
    if !platform_width.is_finite() || platform_width <= 0.0 {
        return Err(Error::InvalidConfig {
            field: "terrain.sub_terrains.platform_width",
            reason: format!(
                "expected finite platform_width > 0 for `{name}`, got {platform_width}"
            ),
        });
    }
    if 2.0 * border_width + platform_width >= min_tile {
        return Err(Error::InvalidConfig {
            field: "terrain.sub_terrains.platform_width",
            reason: format!(
                "expected 2*border_width + platform_width < min(tile_size) for `{name}`, got {} >= {}",
                2.0 * border_width + platform_width,
                min_tile
            ),
        });
    }
    if inverted && border_width <= 1e-6 && platform_width + 2.0 * step_width > min_tile {
        return Err(Error::InvalidConfig {
            field: "terrain.sub_terrains.step_width",
            reason: format!(
                "inverted mesh stairs with border_width == 0 require platform_width + 2*step_width <= min(tile_size) for `{name}`, got {} > {}",
                platform_width + 2.0 * step_width,
                min_tile
            ),
        });
    }
    Ok(())
}

/// Axis-aligned world-space box primitive (`pos` = center, `half_extents` = half-widths).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TerrainBox {
    pub pos: [f64; 3],
    pub half_extents: [f64; 3],
}

impl TerrainBox {
    /// Returns `[min_x, min_y, min_z, max_x, max_y, max_z]`.
    #[must_use]
    pub fn to_aabb(&self) -> [f64; 6] {
        [
            self.pos[0] - self.half_extents[0],
            self.pos[1] - self.half_extents[1],
            self.pos[2] - self.half_extents[2],
            self.pos[0] + self.half_extents[0],
            self.pos[1] + self.half_extents[1],
            self.pos[2] + self.half_extents[2],
        ]
    }
}

/// Materialized terrain geometry representation.
#[derive(Clone, Debug)]
pub enum TerrainGeometry {
    HeightField {
        nrow: usize,
        ncol: usize,
        /// MuJoCo `hfield_size = [radius_x, radius_y, elevation_z, base_z]`.
        size: [f64; 4],
        /// World origin `[0, 0, min_z]` (`z_world = pos[2] + data[r,c] * size[2]`).
        pos: [f64; 3],
        /// Row-major (`nrow * ncol`) normalized elevations in `[0.0, 1.0]`.
        data: Vec<f32>,
    },
    Boxes {
        boxes: Vec<TerrainBox>,
        half_extents_xy: [f64; 2],
        min_z: f64,
        max_z: f64,
        sampler_resolution: f64,
    },
}

/// Materialized terrain ready for physics engines, differentiable `TerrainSampler`,
/// and BVH ray casting.
#[derive(Clone, Debug)]
pub struct GeneratedTerrain {
    pub geometry: TerrainGeometry,
    /// Tile-center spawn locations `[x, y, z_ground]` in world meters (`num_rows * num_cols`).
    pub spawns: Vec<[f64; 3]>,
}

/// Fast deterministic SplitMix64 PRNG for reproducible terrain generation.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn uniform(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }

    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + self.uniform() * (hi - lo)
    }
}

fn assign_col_types(cfg: &TerrainGeneratorCfg) -> Vec<usize> {
    let total_prop: f32 = cfg.sub_terrains.iter().map(|s| s.proportion).sum();
    let mut col_types = Vec::with_capacity(cfg.num_cols);
    for c in 0..cfg.num_cols {
        let frac = (c as f32 + 0.5) / (cfg.num_cols as f32);
        let mut acc = 0.0f32;
        let mut picked = 0usize;
        for (idx, entry) in cfg.sub_terrains.iter().enumerate() {
            acc += entry.proportion / total_prop;
            if frac <= acc + 1e-6 {
                picked = idx;
                break;
            }
        }
        col_types.push(picked);
    }
    col_types
}

fn box_from_bounds(x0: f64, x1: f64, y0: f64, y1: f64, z0: f64, z1: f64) -> Option<TerrainBox> {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let dz = z1 - z0;
    if dx <= 1e-9 || dy <= 1e-9 || dz <= 1e-9 {
        return None;
    }
    Some(TerrainBox {
        pos: [0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)],
        half_extents: [0.5 * dx, 0.5 * dy, 0.5 * dz],
    })
}

fn push_box(boxes: &mut Vec<TerrainBox>, x0: f64, x1: f64, y0: f64, y1: f64, z0: f64, z1: f64) {
    if let Some(b) = box_from_bounds(x0, x1, y0, y1, z0, z1) {
        boxes.push(b);
    }
}

fn compute_num_steps(sx: f64, sy: f64, bw: f64, pw: f64, sw: f64) -> usize {
    let steps_x = ((sx - 2.0 * bw - pw) / (2.0 * sw)).floor().max(0.0) as usize;
    let steps_y = ((sy - 2.0 * bw - pw) / (2.0 * sw)).floor().max(0.0) as usize;
    steps_x.min(steps_y) + 1
}

#[allow(clippy::too_many_arguments)]
fn push_hollow_ring(
    boxes: &mut Vec<TerrainBox>,
    ox0: f64,
    ox1: f64,
    oy0: f64,
    oy1: f64,
    ix0: f64,
    ix1: f64,
    iy0: f64,
    iy1: f64,
    z0: f64,
    z1: f64,
) {
    push_box(boxes, ox0, ox1, iy1, oy1, z0, z1);
    push_box(boxes, ox0, ox1, oy0, iy0, z0, z1);
    push_box(boxes, ox0, ix0, iy0, iy1, z0, z1);
    push_box(boxes, ix1, ox1, iy0, iy1, z0, z1);
}

#[allow(clippy::too_many_arguments)]
fn generate_pyramid_stairs_boxes(
    boxes: &mut Vec<TerrainBox>,
    m: MeshPyramidStairsTerrainCfg,
    tx0: f64,
    tx1: f64,
    ty0: f64,
    ty1: f64,
    difficulty: f64,
    z_bot_global: f64,
) -> [f64; 3] {
    let sx = tx1 - tx0;
    let sy = ty1 - ty0;
    let cx = 0.5 * (tx0 + tx1);
    let cy = 0.5 * (ty0 + ty1);
    let bw = f64::from(m.border_width);
    let sw = f64::from(m.step_width);
    let pw = f64::from(m.platform_width);
    let sh = f64::from(m.step_height_range[0])
        + difficulty * (f64::from(m.step_height_range[1]) - f64::from(m.step_height_range[0]));

    push_box(boxes, tx0, tx1, ty0, ty1, z_bot_global, 0.0);
    if sh <= 1e-6 {
        return [cx, cy, 0.0];
    }

    let num_steps = compute_num_steps(sx, sy, bw, pw, sw);
    for k in 0..num_steps {
        let lx = sx - 2.0 * bw - 2.0 * (k as f64) * sw;
        let ly = sy - 2.0 * bw - 2.0 * (k as f64) * sw;
        let z0 = (k as f64) * sh;
        let z1 = ((k + 1) as f64) * sh;
        if m.holes {
            let arm_x = pw.min(lx);
            let arm_y = pw.min(ly);
            push_box(
                boxes,
                cx - 0.5 * lx,
                cx + 0.5 * lx,
                cy - 0.5 * arm_y,
                cy + 0.5 * arm_y,
                z0,
                z1,
            );
            push_box(
                boxes,
                cx - 0.5 * arm_x,
                cx + 0.5 * arm_x,
                cy + 0.5 * arm_y,
                cy + 0.5 * ly,
                z0,
                z1,
            );
            push_box(
                boxes,
                cx - 0.5 * arm_x,
                cx + 0.5 * arm_x,
                cy - 0.5 * ly,
                cy - 0.5 * arm_y,
                z0,
                z1,
            );
        } else {
            push_box(
                boxes,
                cx - 0.5 * lx,
                cx + 0.5 * lx,
                cy - 0.5 * ly,
                cy + 0.5 * ly,
                z0,
                z1,
            );
        }
    }

    [cx, cy, (num_steps as f64) * sh]
}

#[allow(clippy::too_many_arguments)]
fn generate_inverted_pyramid_stairs_boxes(
    boxes: &mut Vec<TerrainBox>,
    m: MeshInvertedPyramidStairsTerrainCfg,
    tx0: f64,
    tx1: f64,
    ty0: f64,
    ty1: f64,
    difficulty: f64,
    z_bot_flat: f64,
) -> [f64; 3] {
    let sx = tx1 - tx0;
    let sy = ty1 - ty0;
    let cx = 0.5 * (tx0 + tx1);
    let cy = 0.5 * (ty0 + ty1);
    let bw = f64::from(m.border_width);
    let sw = f64::from(m.step_width);
    let pw = f64::from(m.platform_width);
    let sh = f64::from(m.step_height_range[0])
        + difficulty * (f64::from(m.step_height_range[1]) - f64::from(m.step_height_range[0]));

    if sh <= 1e-6 {
        push_box(boxes, tx0, tx1, ty0, ty1, z_bot_flat, 0.0);
        return [cx, cy, 0.0];
    }

    let num_steps = compute_num_steps(sx, sy, bw, pw, sw);
    let z_bot = z_bot_flat;
    let has_border = bw > 1e-9;

    if has_border {
        push_hollow_ring(
            boxes,
            tx0,
            tx1,
            ty0,
            ty1,
            tx0 + bw,
            tx1 - bw,
            ty0 + bw,
            ty1 - bw,
            z_bot,
            0.0,
        );
    }

    for k in 0..num_steps.saturating_sub(1) {
        let ox0 = tx0 + bw + (k as f64) * sw;
        let ox1 = tx1 - bw - (k as f64) * sw;
        let oy0 = ty0 + bw + (k as f64) * sw;
        let oy1 = ty1 - bw - (k as f64) * sw;
        let ix0 = ox0 + sw;
        let ix1 = ox1 - sw;
        let iy0 = oy0 + sw;
        let iy1 = oy1 - sw;
        let z_top = if has_border {
            -((k + 1) as f64) * sh
        } else {
            -(k as f64) * sh
        };
        if m.holes {
            let arm_x = pw.min(ix1 - ix0);
            let arm_y = pw.min(iy1 - iy0);
            push_box(
                boxes,
                cx - 0.5 * arm_x,
                cx + 0.5 * arm_x,
                iy1,
                oy1,
                z_bot,
                z_top,
            );
            push_box(
                boxes,
                cx - 0.5 * arm_x,
                cx + 0.5 * arm_x,
                oy0,
                iy0,
                z_bot,
                z_top,
            );
            push_box(
                boxes,
                ox0,
                ix0,
                cy - 0.5 * arm_y,
                cy + 0.5 * arm_y,
                z_bot,
                z_top,
            );
            push_box(
                boxes,
                ix1,
                ox1,
                cy - 0.5 * arm_y,
                cy + 0.5 * arm_y,
                z_bot,
                z_top,
            );
        } else {
            push_hollow_ring(boxes, ox0, ox1, oy0, oy1, ix0, ix1, iy0, iy1, z_bot, z_top);
        }
    }

    let inset = bw + ((num_steps - 1) as f64) * sw;
    let center_z = if has_border {
        -(num_steps as f64) * sh
    } else {
        -((num_steps - 1) as f64) * sh
    };
    push_box(
        boxes,
        tx0 + inset,
        tx1 - inset,
        ty0 + inset,
        ty1 - inset,
        z_bot,
        center_z,
    );

    [cx, cy, center_z]
}

impl GeneratedTerrain {
    #[must_use]
    pub fn generate(cfg: &TerrainGeneratorCfg) -> Self {
        if cfg.sub_terrains.iter().any(|entry| entry.cfg.is_mesh()) {
            Self::generate_boxes(cfg)
        } else {
            Self::generate_heightfield(cfg)
        }
    }

    fn generate_boxes(cfg: &TerrainGeneratorCfg) -> Self {
        let sx = f64::from(cfg.tile_size[0]);
        let sy = f64::from(cfg.tile_size[1]);
        let grid_bw = f64::from(cfg.border_width);
        let grid_x = (cfg.num_cols as f64) * sx;
        let grid_y = (cfg.num_rows as f64) * sy;
        let half_gx = 0.5 * grid_x;
        let half_gy = 0.5 * grid_y;
        let rx = half_gx + grid_bw;
        let ry = half_gy + grid_bw;

        let col_types = assign_col_types(cfg);

        let mut z_bot_global = -DEFAULT_BASE_THICKNESS;
        for tr in 0..cfg.num_rows {
            let difficulty = if cfg.curriculum {
                (tr as f64 + 1.0) / (cfg.num_rows as f64)
            } else {
                1.0
            };
            for &col_idx in &col_types {
                if let SubTerrainCfg::MeshInvertedPyramidStairs(m) = cfg.sub_terrains[col_idx].cfg {
                    let sh = f64::from(m.step_height_range[0])
                        + difficulty
                            * (f64::from(m.step_height_range[1])
                                - f64::from(m.step_height_range[0]));
                    if sh > 1e-6 {
                        let num_steps = compute_num_steps(
                            sx,
                            sy,
                            f64::from(m.border_width),
                            f64::from(m.platform_width),
                            f64::from(m.step_width),
                        );
                        let z_bot = -(num_steps as f64) * sh - DEFAULT_BASE_THICKNESS;
                        z_bot_global = z_bot_global.min(z_bot);
                    }
                }
            }
        }

        let mut boxes = Vec::new();
        let mut spawns = Vec::with_capacity(cfg.num_rows * cfg.num_cols);

        for tr in 0..cfg.num_rows {
            let difficulty = if cfg.curriculum {
                (tr as f64 + 1.0) / (cfg.num_rows as f64)
            } else {
                1.0
            };
            let ty0 = -half_gy + (tr as f64) * sy;
            let ty1 = ty0 + sy;
            for (tc, &col_idx) in col_types.iter().enumerate() {
                let tx0 = -half_gx + (tc as f64) * sx;
                let tx1 = tx0 + sx;
                let spawn = match cfg.sub_terrains[col_idx].cfg {
                    SubTerrainCfg::MeshPyramidStairs(m) => generate_pyramid_stairs_boxes(
                        &mut boxes,
                        m,
                        tx0,
                        tx1,
                        ty0,
                        ty1,
                        difficulty,
                        z_bot_global,
                    ),
                    SubTerrainCfg::MeshInvertedPyramidStairs(m) => {
                        generate_inverted_pyramid_stairs_boxes(
                            &mut boxes,
                            m,
                            tx0,
                            tx1,
                            ty0,
                            ty1,
                            difficulty,
                            z_bot_global,
                        )
                    }
                    SubTerrainCfg::Flat => {
                        push_box(&mut boxes, tx0, tx1, ty0, ty1, z_bot_global, 0.0);
                        [0.5 * (tx0 + tx1), 0.5 * (ty0 + ty1), 0.0]
                    }
                    SubTerrainCfg::RandomUniform { .. }
                    | SubTerrainCfg::Wave { .. }
                    | SubTerrainCfg::PyramidSloped { .. }
                    | SubTerrainCfg::DiscreteObstacles { .. } => {
                        push_box(&mut boxes, tx0, tx1, ty0, ty1, z_bot_global, 0.0);
                        [0.5 * (tx0 + tx1), 0.5 * (ty0 + ty1), 0.0]
                    }
                };
                spawns.push(spawn);
            }
        }

        if grid_bw > 1e-9 {
            push_hollow_ring(
                &mut boxes,
                -rx,
                rx,
                -ry,
                ry,
                -half_gx,
                half_gx,
                -half_gy,
                half_gy,
                z_bot_global,
                0.0,
            );
        }

        let min_z = boxes
            .iter()
            .map(|b| b.pos[2] - b.half_extents[2])
            .fold(f64::INFINITY, f64::min)
            .min(0.0);
        let max_z = boxes
            .iter()
            .map(|b| b.pos[2] + b.half_extents[2])
            .fold(f64::NEG_INFINITY, f64::max)
            .max(0.0);

        Self {
            geometry: TerrainGeometry::Boxes {
                boxes,
                half_extents_xy: [rx, ry],
                min_z,
                max_z,
                sampler_resolution: f64::from(cfg.horizontal_scale),
            },
            spawns,
        }
    }

    fn generate_heightfield(cfg: &TerrainGeneratorCfg) -> Self {
        let hs = f64::from(cfg.horizontal_scale);
        let tile_nx = ((f64::from(cfg.tile_size[0]) / hs).round() as usize).max(4);
        let tile_ny = ((f64::from(cfg.tile_size[1]) / hs).round() as usize).max(4);
        let border_cells = ((f64::from(cfg.border_width) / hs).round() as usize).max(1);

        let ncol = cfg.num_cols * tile_nx + 2 * border_cells + 1;
        let nrow = cfg.num_rows * tile_ny + 2 * border_cells + 1;
        let rx = 0.5 * ((ncol - 1) as f64) * hs;
        let ry = 0.5 * ((nrow - 1) as f64) * hs;

        let mut heights = vec![0.0f64; nrow * ncol];
        let col_types = assign_col_types(cfg);

        let mut rng = Rng::new(cfg.seed);
        let mut spawns = Vec::with_capacity(cfg.num_rows * cfg.num_cols);

        for tr in 0..cfg.num_rows {
            let difficulty = if cfg.curriculum {
                (tr as f32 + 1.0) / (cfg.num_rows as f32)
            } else {
                1.0
            };
            let r0 = border_cells + tr * tile_ny;
            for (tc, &col_idx) in col_types.iter().enumerate() {
                let c0 = border_cells + tc * tile_nx;
                let sub = cfg.sub_terrains[col_idx].cfg;
                let tile =
                    generate_sub_terrain(sub, tile_ny, tile_nx, hs as f32, difficulty, &mut rng);
                for dr in 0..tile_ny {
                    for dc in 0..tile_nx {
                        let edge_r = dr.min(tile_ny - 1 - dr);
                        let edge_c = dc.min(tile_nx - 1 - dc);
                        let blend = ((edge_r.min(edge_c) as f64) / 3.0).min(1.0);
                        let r = r0 + dr;
                        let c = c0 + dc;
                        heights[r * ncol + c] = f64::from(tile[dr * tile_nx + dc]) * blend;
                    }
                }
                let cx = -rx + ((c0 as f64) + 0.5 * (tile_nx as f64)) * hs;
                let cy = -ry + ((r0 as f64) + 0.5 * (tile_ny as f64)) * hs;
                spawns.push([cx, cy, 0.0]);
            }
        }

        let min_z = heights
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
            .min(0.0);
        let max_z = heights
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
            .max(min_z + 1e-3);
        let elev_z = (max_z - min_z).max(1e-3);
        let data: Vec<f32> = heights
            .iter()
            .map(|&z| ((z - min_z) / elev_z).clamp(0.0, 1.0) as f32)
            .collect();

        let mut terrain = Self {
            geometry: TerrainGeometry::HeightField {
                nrow,
                ncol,
                size: [rx, ry, elev_z, DEFAULT_BASE_THICKNESS],
                pos: [0.0, 0.0, min_z],
                data,
            },
            spawns,
        };
        for i in 0..terrain.spawns.len() {
            let (x, y) = (terrain.spawns[i][0], terrain.spawns[i][1]);
            terrain.spawns[i][2] = terrain.sample_height(x, y);
        }
        terrain
    }

    /// Returns borrowed heightfield components if this terrain is a heightfield.
    #[must_use]
    pub fn as_hfield(&self) -> Option<(usize, usize, [f64; 4], [f64; 3], &[f32])> {
        match &self.geometry {
            TerrainGeometry::HeightField {
                nrow,
                ncol,
                size,
                pos,
                data,
            } => Some((*nrow, *ncol, *size, *pos, data.as_slice())),
            TerrainGeometry::Boxes { .. } => None,
        }
    }

    /// Returns the world-space boxes if this terrain is box-based.
    #[must_use]
    pub fn as_boxes(&self) -> Option<&[TerrainBox]> {
        match &self.geometry {
            TerrainGeometry::Boxes { boxes, .. } => Some(boxes.as_slice()),
            TerrainGeometry::HeightField { .. } => None,
        }
    }

    /// Exact world surface height at `(x, y)`:
    /// triangle-interpolated for heightfields (matching `sample_hfield` / `sample_hfield_gpu`),
    /// or maximum top face among boxes covering `(x, y)` for box terrains.
    #[must_use]
    pub fn sample_height(&self, x: f64, y: f64) -> f64 {
        match &self.geometry {
            TerrainGeometry::HeightField {
                nrow,
                ncol,
                size,
                pos,
                data,
            } => {
                let rx = size[0].max(1e-12);
                let ry = size[1].max(1e-12);
                let elev_z = size[2];
                if *nrow < 2 || *ncol < 2 {
                    return pos[2];
                }
                let lx = x.clamp(-rx, rx);
                let ly = y.clamp(-ry, ry);
                let dx = (2.0 * rx) / ((*ncol - 1) as f64);
                let dy = (2.0 * ry) / ((*nrow - 1) as f64);
                let fx = ((lx + rx) / dx).clamp(0.0, (*ncol - 1) as f64 - 1e-9);
                let fy = ((ly + ry) / dy).clamp(0.0, (*nrow - 1) as f64 - 1e-9);
                let c = (fx as usize).min(*ncol - 2);
                let r = (fy as usize).min(*nrow - 2);
                let u = fx - (c as f64);
                let v = fy - (r as f64);
                let z00 = f64::from(data[r * *ncol + c]) * elev_z;
                let z10 = f64::from(data[r * *ncol + c + 1]) * elev_z;
                let z01 = f64::from(data[(r + 1) * *ncol + c]) * elev_z;
                let z11 = f64::from(data[(r + 1) * *ncol + c + 1]) * elev_z;
                let z_loc = if u >= v {
                    z00 + u * (z10 - z00) + v * (z11 - z10)
                } else {
                    z00 + u * (z11 - z01) + v * (z01 - z00)
                };
                pos[2] + z_loc
            }
            TerrainGeometry::Boxes { boxes, min_z, .. } => {
                let mut best: Option<f64> = None;
                for b in boxes {
                    let [x0, y0, _, x1, y1, z1] = b.to_aabb();
                    if x >= x0 && x <= x1 && y >= y0 && y <= y1 {
                        best = Some(best.map_or(z1, |cur| cur.max(z1)));
                    }
                }
                best.unwrap_or(*min_z)
            }
        }
    }
}

fn generate_sub_terrain(
    cfg: SubTerrainCfg,
    ny: usize,
    nx: usize,
    hs: f32,
    difficulty: f32,
    rng: &mut Rng,
) -> Vec<f32> {
    let mut out = vec![0.0f32; ny * nx];
    let sx = (nx as f32) * hs;
    let sy = (ny as f32) * hs;
    match cfg {
        SubTerrainCfg::Flat
        | SubTerrainCfg::MeshPyramidStairs(_)
        | SubTerrainCfg::MeshInvertedPyramidStairs(_) => {}
        SubTerrainCfg::RandomUniform {
            min_height,
            max_height,
            step,
            downsampled_scale,
        } => {
            let scale = downsampled_scale.max(hs);
            let cnx = ((sx / scale).ceil() as usize).max(2) + 1;
            let cny = ((sy / scale).ceil() as usize).max(2) + 1;
            let lo = min_height * difficulty;
            let hi = max_height * difficulty;
            let mut coarse = vec![0.0f32; cny * cnx];
            for v in &mut coarse {
                let raw = rng.range(lo, hi);
                *v = if step > 1e-6 {
                    (raw / step).round() * step
                } else {
                    raw
                };
            }
            for r in 0..ny {
                let fy = (r as f32) / ((ny - 1).max(1) as f32) * ((cny - 2) as f32);
                let iy = (fy as usize).min(cny - 2);
                let ty = fy - (iy as f32);
                for c in 0..nx {
                    let fx = (c as f32) / ((nx - 1).max(1) as f32) * ((cnx - 2) as f32);
                    let ix = (fx as usize).min(cnx - 2);
                    let tx = fx - (ix as f32);
                    let h00 = coarse[iy * cnx + ix];
                    let h10 = coarse[iy * cnx + ix + 1];
                    let h01 = coarse[(iy + 1) * cnx + ix];
                    let h11 = coarse[(iy + 1) * cnx + ix + 1];
                    let hx0 = h00 + tx * (h10 - h00);
                    let hx1 = h01 + tx * (h11 - h01);
                    out[r * nx + c] = hx0 + ty * (hx1 - hx0);
                }
            }
        }
        SubTerrainCfg::Wave {
            amplitude,
            num_waves,
        } => {
            let amp = amplitude * difficulty;
            let kx = std::f32::consts::TAU * num_waves / sx.max(1e-3);
            let ky = std::f32::consts::TAU * num_waves / sy.max(1e-3);
            for r in 0..ny {
                let y = (r as f32) * hs - 0.5 * sy;
                for c in 0..nx {
                    let x = (c as f32) * hs - 0.5 * sx;
                    out[r * nx + c] = 0.5 * amp * ((kx * x).sin() + (ky * y).cos());
                }
            }
        }
        SubTerrainCfg::PyramidSloped {
            slope_range,
            platform_width,
            inverted,
        } => {
            let slope = slope_range[0] + difficulty * (slope_range[1] - slope_range[0]);
            let sign = if inverted { -1.0 } else { 1.0 };
            let half_p = 0.5 * platform_width;
            let half_x = 0.5 * sx;
            let half_y = 0.5 * sy;
            let max_span = (half_x.min(half_y) - half_p).max(1e-3);
            for r in 0..ny {
                let y = ((r as f32) * hs - half_y).abs();
                for c in 0..nx {
                    let x = ((c as f32) * hs - half_x).abs();
                    let dist = (x.max(y) - half_p).max(0.0);
                    let h = (max_span - dist).max(0.0) * slope * sign;
                    out[r * nx + c] = h;
                }
            }
        }
        SubTerrainCfg::DiscreteObstacles {
            max_height,
            obstacle_size,
            num_obstacles,
            platform_width,
        } => {
            let max_h = max_height * difficulty;
            let half_p = 0.5 * platform_width;
            let half_x = 0.5 * sx;
            let half_y = 0.5 * sy;
            for _ in 0..num_obstacles {
                let w = rng.range(obstacle_size[0], obstacle_size[1]);
                let l = rng.range(obstacle_size[0], obstacle_size[1]);
                let cx = rng.range(0.5 * w, (sx - 0.5 * w).max(0.5 * w));
                let cy = rng.range(0.5 * l, (sy - 0.5 * l).max(0.5 * l));
                let h = rng.range(-max_h, max_h);
                let c_lo = (((cx - 0.5 * w) / hs).floor().max(0.0) as usize).min(nx - 1);
                let c_hi = (((cx + 0.5 * w) / hs).ceil().max(0.0) as usize).min(nx - 1);
                let r_lo = (((cy - 0.5 * l) / hs).floor().max(0.0) as usize).min(ny - 1);
                let r_hi = (((cy + 0.5 * l) / hs).ceil().max(0.0) as usize).min(ny - 1);
                for r in r_lo..=r_hi {
                    let y = ((r as f32) * hs - half_y).abs();
                    for c in c_lo..=c_hi {
                        let x = ((c as f32) * hs - half_x).abs();
                        if x > half_p || y > half_p {
                            out[r * nx + c] = h;
                        }
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_boxes_non_overlapping(boxes: &[TerrainBox]) {
        for (i, a) in boxes.iter().enumerate() {
            assert!(
                a.half_extents.iter().all(|&h| h.is_finite() && h > 0.0),
                "invalid half_extents on box {i}: {a:?}"
            );
            assert!(
                a.pos.iter().all(|&p| p.is_finite()),
                "invalid pos on box {i}: {a:?}"
            );
            let aa = a.to_aabb();
            for (j, b) in boxes.iter().enumerate().skip(i + 1) {
                let bb = b.to_aabb();
                let ox = aa[3].min(bb[3]) - aa[0].max(bb[0]);
                let oy = aa[4].min(bb[4]) - aa[1].max(bb[1]);
                let oz = aa[5].min(bb[5]) - aa[2].max(bb[2]);
                assert!(
                    ox <= 1e-9 || oy <= 1e-9 || oz <= 1e-9,
                    "boxes {i} and {j} overlap: a={aa:?}, b={bb:?}, overlap=({ox}, {oy}, {oz})"
                );
            }
        }
    }

    #[test]
    fn rough_terrain_presets_generate_valid_reproducible_heightfields() -> Result<()> {
        for preset in [
            TerrainCfg::rough_locomotion(),
            TerrainCfg::serialleg_rough(),
        ] {
            let t1 = preset.generate()?.expect("generator produces heightfield");
            let t2 = preset.generate()?.expect("generator produces heightfield");
            let (nr1, nc1, s1, _, d1) = t1.as_hfield().expect("expected heightfield");
            let (nr2, nc2, _, _, d2) = t2.as_hfield().expect("expected heightfield");
            assert_eq!(nr1, nr2);
            assert_eq!(nc1, nc2);
            assert_eq!(d1, d2);
            assert_eq!(t1.spawns.len(), 16);
            assert!(s1[2] > 0.05, "expected non-trivial elevation range");
            assert!(d1.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
            for sp in &t1.spawns {
                let sampled = t1.sample_height(sp[0], sp[1]);
                assert!((sampled - sp[2]).abs() < 1e-12);
            }
        }
        Ok(())
    }

    #[test]
    fn stairs_locomotion_generates_watertight_non_overlapping_boxes() -> Result<()> {
        let terrain = TerrainCfg::stairs_locomotion()
            .generate()?
            .expect("stairs_locomotion produces boxes");
        let TerrainGeometry::Boxes {
            ref boxes,
            half_extents_xy,
            min_z,
            max_z,
            sampler_resolution,
        } = terrain.geometry
        else {
            panic!("expected TerrainGeometry::Boxes");
        };
        // 5 stairs_up * 29 + 5 stairs_up_wide * 21 + 5 stairs_down * 8 + 5 stairs_down_wide * 6 + 5 flat * 1 + 4 outer border = 329
        assert_eq!(boxes.len(), 329);
        assert_eq!(terrain.spawns.len(), 25);
        assert_eq!(half_extents_xy, [22.0, 22.0]);
        assert!((sampler_resolution - 0.02).abs() < 1e-9);
        let max_sh = f64::from(0.16f32);
        assert!((max_z - 7.0 * max_sh).abs() < 1e-9);
        assert!((min_z - (-7.0 * max_sh - DEFAULT_BASE_THICKNESS)).abs() < 1e-9);

        assert_boxes_non_overlapping(boxes);

        for (idx, sp) in terrain.spawns.iter().enumerate() {
            let tr = idx / 5;
            let tc = idx % 5;
            let diff = (tr as f64 + 1.0) / 5.0;
            let sh = diff * max_sh;
            let expected_z = match tc {
                0 => -7.0 * sh,
                1 => -5.0 * sh,
                2 => 7.0 * sh,
                3 => 5.0 * sh,
                4 => 0.0,
                _ => unreachable!(),
            };
            assert!(
                (sp[2] - expected_z).abs() < 1e-12,
                "row={tr} col={tc}: spawn z {} != expected {expected_z}",
                sp[2]
            );
            let sampled = terrain.sample_height(sp[0], sp[1]);
            assert!(
                (sampled - sp[2]).abs() < 1e-12,
                "row={tr} col={tc}: sampled {sampled} != spawn {}",
                sp[2]
            );
        }

        // Verify sharp 90° step drop on row 4, col 2 (stairs_down, sh = 0.16, top half-width = 1.08).
        let sp_down = terrain.spawns[4 * 5 + 2];
        let z_inner = terrain.sample_height(sp_down[0] + 1.07, sp_down[1]);
        let z_outer = terrain.sample_height(sp_down[0] + 1.09, sp_down[1]);
        assert!((z_inner - 7.0 * max_sh).abs() < 1e-12);
        assert!((z_outer - 6.0 * max_sh).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn mesh_stairs_variants_holes_zero_border_and_validation() -> Result<()> {
        // Zero border inverted stairs + holes enabled for both types.
        let cfg = TerrainCfg::Generator(TerrainGeneratorCfg {
            seed: 7,
            num_rows: 1,
            num_cols: 2,
            tile_size: [6.0, 6.0],
            horizontal_scale: 0.02,
            border_width: 0.0,
            curriculum: false,
            sub_terrains: vec![
                SubTerrainEntry {
                    name: "up_holes".into(),
                    proportion: 0.5,
                    cfg: SubTerrainCfg::MeshInvertedPyramidStairs(
                        MeshInvertedPyramidStairsTerrainCfg {
                            border_width: 0.0,
                            step_height_range: [0.10, 0.15],
                            step_width: 0.40,
                            platform_width: 1.6,
                            holes: true,
                        },
                    ),
                },
                SubTerrainEntry {
                    name: "down_holes".into(),
                    proportion: 0.5,
                    cfg: SubTerrainCfg::MeshPyramidStairs(MeshPyramidStairsTerrainCfg {
                        border_width: 0.5,
                        step_height_range: [0.10, 0.15],
                        step_width: 0.40,
                        platform_width: 1.6,
                        holes: true,
                    }),
                },
            ],
        });
        let terrain = cfg.generate()?.expect("boxes");
        let boxes = terrain.as_boxes().expect("expected boxes");
        assert_boxes_non_overlapping(boxes);
        for sp in &terrain.spawns {
            assert!((terrain.sample_height(sp[0], sp[1]) - sp[2]).abs() < 1e-12);
        }
        // With border_width = 0.0, outer edge of inverted stairs tile (col 0: x in [-6, 0]) is at z = 0.
        assert!((terrain.sample_height(-5.9, 0.0) - 0.0).abs() < 1e-12);

        // Mixing Hf* and Mesh* must be rejected.
        let mixed = TerrainCfg::Generator(TerrainGeneratorCfg {
            seed: 1,
            num_rows: 1,
            num_cols: 2,
            tile_size: [8.0, 8.0],
            horizontal_scale: 0.05,
            border_width: 1.0,
            curriculum: false,
            sub_terrains: vec![
                SubTerrainEntry {
                    name: "wave".into(),
                    proportion: 0.5,
                    cfg: SubTerrainCfg::Wave {
                        amplitude: 0.05,
                        num_waves: 2.0,
                    },
                },
                SubTerrainEntry {
                    name: "stairs".into(),
                    proportion: 0.5,
                    cfg: SubTerrainCfg::MeshPyramidStairs(MeshPyramidStairsTerrainCfg {
                        border_width: 1.0,
                        step_height_range: [0.05, 0.15],
                        step_width: 0.30,
                        platform_width: 2.0,
                        holes: false,
                    }),
                },
            ],
        });
        assert!(mixed.validate().is_err());

        // Invalid platform + border exceeding tile_size must be rejected.
        let bad_width = TerrainCfg::Generator(TerrainGeneratorCfg {
            seed: 1,
            num_rows: 1,
            num_cols: 1,
            tile_size: [4.0, 4.0],
            horizontal_scale: 0.05,
            border_width: 1.0,
            curriculum: false,
            sub_terrains: vec![SubTerrainEntry {
                name: "too_wide".into(),
                proportion: 1.0,
                cfg: SubTerrainCfg::MeshPyramidStairs(MeshPyramidStairsTerrainCfg {
                    border_width: 1.0,
                    step_height_range: [0.05, 0.15],
                    step_width: 0.30,
                    platform_width: 2.0,
                    holes: false,
                }),
            }],
        });
        assert!(bad_width.validate().is_err());
        Ok(())
    }
}
