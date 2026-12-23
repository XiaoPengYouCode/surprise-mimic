//! Isaac Lab-aligned procedural heightfield terrain generator (`TerrainCfg`,
//! `TerrainGeneratorCfg`, `SubTerrainCfg`).
//!
//! Generates multi-tile curriculum heightfields (`Flat`, `RandomUniform`, `Wave`,
//! `PyramidSloped`, `DiscreteObstacles`, `PyramidStairs`) that plug directly into
//! `surprise_model::EngineModel::hfields` (Metal `ForestEngine` + CPU `surprise-sim`) and
//! `ManagerBasedTask`'s terrain-aware reset, relative-height reward, and `HeightScan` sensor.

use crate::{Error, Result};
use serde::{Deserialize, Serialize};

/// Individual procedural sub-terrain blueprint (mirrors Isaac Lab `Hf*TerrainCfg`).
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
    /// Stepped pyramid stairs with a flat central landing (`HfPyramidStairsTerrainCfg`).
    PyramidStairs {
        step_height: f32,
        step_width: f32,
        platform_width: f32,
        inverted: bool,
    },
}

/// Named sub-terrain entry with sampling proportion inside [`TerrainGeneratorCfg`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SubTerrainEntry {
    pub name: String,
    pub proportion: f32,
    pub cfg: SubTerrainCfg,
}

/// Multi-tile curriculum heightfield generator configuration (`TerrainGeneratorCfg`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TerrainGeneratorCfg {
    pub seed: u64,
    /// Number of difficulty rows (`0..num_rows`).
    pub num_rows: usize,
    /// Number of terrain columns partitioned across `sub_terrains` by `proportion`.
    pub num_cols: usize,
    /// Physical `[size_x, size_y]` meters of each sub-terrain tile.
    pub tile_size: [f32; 2],
    /// Grid cell spacing in meters (e.g., `0.08`–`0.10` m).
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
    /// Infinite flat ground plane at `z = 0` (zero heightfield overhead).
    #[default]
    Plane,
    /// Procedurally generated multi-tile heightfield grid (`HField`).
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

    #[must_use]
    pub fn stairs_locomotion() -> Self {
        Self::Generator(TerrainGeneratorCfg {
            seed: 42,
            num_rows: 5,
            num_cols: 4,
            tile_size: [8.0, 8.0],
            horizontal_scale: 0.08,
            border_width: 2.0,
            curriculum: true,
            sub_terrains: vec![
                SubTerrainEntry {
                    name: "stairs_up".into(),
                    proportion: 0.50,
                    cfg: SubTerrainCfg::PyramidStairs {
                        step_height: 0.16,
                        step_width: 0.32,
                        platform_width: 2.0,
                        inverted: true,
                    },
                },
                SubTerrainEntry {
                    name: "stairs_down".into(),
                    proportion: 0.35,
                    cfg: SubTerrainCfg::PyramidStairs {
                        step_height: 0.16,
                        step_width: 0.32,
                        platform_width: 2.0,
                        inverted: false,
                    },
                },
                SubTerrainEntry {
                    name: "flat".into(),
                    proportion: 0.15,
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
            prop_sum += entry.proportion;
        }
        if prop_sum <= 0.0 {
            return Err(Error::InvalidConfig {
                field: "terrain.sub_terrains.proportion",
                reason: "sum of proportions must be > 0".into(),
            });
        }
        Ok(())
    }

    /// Generates a materialized [`GeneratedTerrain`] heightfield (`None` for [`TerrainCfg::Plane`]).
    pub fn generate(&self) -> Result<Option<GeneratedTerrain>> {
        self.validate()?;
        match self {
            Self::Plane => Ok(None),
            Self::Generator(cfg) => Ok(Some(GeneratedTerrain::generate(cfg))),
        }
    }
}

/// Materialized heightfield grid ready for both MuJoCo/`ForestEngine` (`HFieldData`)
/// and differentiable `ManagerBasedTask` / `ObsManager` queries.
#[derive(Clone, Debug)]
pub struct GeneratedTerrain {
    pub nrow: usize,
    pub ncol: usize,
    /// MuJoCo `hfield_size = [radius_x, radius_y, elevation_z, base_z]`.
    pub size: [f64; 4],
    /// World origin `[0, 0, min_z]` of the hfield geom (`z_world = pos[2] + data[r,c] * size[2]`).
    pub pos: [f64; 3],
    /// Row-major (`nrow * ncol`) normalized elevations in `[0.0, 1.0]`.
    pub data: Vec<f32>,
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

impl GeneratedTerrain {
    #[must_use]
    pub fn generate(cfg: &TerrainGeneratorCfg) -> Self {
        let hs = f64::from(cfg.horizontal_scale);
        let tile_nx = ((f64::from(cfg.tile_size[0]) / hs).round() as usize).max(4);
        let tile_ny = ((f64::from(cfg.tile_size[1]) / hs).round() as usize).max(4);
        let border_cells = ((f64::from(cfg.border_width) / hs).round() as usize).max(1);

        let ncol = cfg.num_cols * tile_nx + 2 * border_cells + 1;
        let nrow = cfg.num_rows * tile_ny + 2 * border_cells + 1;
        let rx = 0.5 * ((ncol - 1) as f64) * hs;
        let ry = 0.5 * ((nrow - 1) as f64) * hs;

        let mut heights = vec![0.0f64; nrow * ncol];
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

        let mut rng = Rng::new(cfg.seed);
        let mut spawns = Vec::with_capacity(cfg.num_rows * cfg.num_cols);

        for tr in 0..cfg.num_rows {
            let difficulty = if cfg.curriculum {
                (tr as f32 + 1.0) / (cfg.num_rows as f32)
            } else {
                1.0
            };
            let r0 = border_cells + tr * tile_ny;
            for tc in 0..cfg.num_cols {
                let c0 = border_cells + tc * tile_nx;
                let sub = cfg.sub_terrains[col_types[tc]].cfg;
                let tile =
                    generate_sub_terrain(sub, tile_ny, tile_nx, hs as f32, difficulty, &mut rng);
                // Smoothly blend 2 cells at tile boundaries to prevent sharp cliff seams between tiles.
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
            nrow,
            ncol,
            size: [rx, ry, elev_z, 0.25],
            pos: [0.0, 0.0, min_z],
            data,
            spawns,
        };
        for i in 0..terrain.spawns.len() {
            let (x, y) = (terrain.spawns[i][0], terrain.spawns[i][1]);
            terrain.spawns[i][2] = terrain.sample_height(x, y);
        }
        terrain
    }

    /// Exact triangle-interpolated world surface height at `(x, y)`, matching
    /// `surprise-sim::collision::sample_hfield` and Metal `sample_hfield_gpu`.
    #[must_use]
    pub fn sample_height(&self, x: f64, y: f64) -> f64 {
        let rx = self.size[0].max(1e-12);
        let ry = self.size[1].max(1e-12);
        let elev_z = self.size[2];
        if self.nrow < 2 || self.ncol < 2 {
            return self.pos[2];
        }
        let lx = x.clamp(-rx, rx);
        let ly = y.clamp(-ry, ry);
        let dx = (2.0 * rx) / ((self.ncol - 1) as f64);
        let dy = (2.0 * ry) / ((self.nrow - 1) as f64);
        let fx = ((lx + rx) / dx).clamp(0.0, (self.ncol - 1) as f64 - 1e-9);
        let fy = ((ly + ry) / dy).clamp(0.0, (self.nrow - 1) as f64 - 1e-9);
        let c = (fx as usize).min(self.ncol - 2);
        let r = (fy as usize).min(self.nrow - 2);
        let u = fx - (c as f64);
        let v = fy - (r as f64);
        let z00 = f64::from(self.data[r * self.ncol + c]) * elev_z;
        let z10 = f64::from(self.data[r * self.ncol + c + 1]) * elev_z;
        let z01 = f64::from(self.data[(r + 1) * self.ncol + c]) * elev_z;
        let z11 = f64::from(self.data[(r + 1) * self.ncol + c + 1]) * elev_z;
        let z_loc = if u >= v {
            z00 + u * (z10 - z00) + v * (z11 - z10)
        } else {
            z00 + u * (z11 - z01) + v * (z01 - z00)
        };
        self.pos[2] + z_loc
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
        SubTerrainCfg::Flat => {}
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
        SubTerrainCfg::PyramidStairs {
            step_height,
            step_width,
            platform_width,
            inverted,
        } => {
            let sh = step_height * difficulty;
            let sw = step_width.max(hs);
            let sign = if inverted { -1.0 } else { 1.0 };
            let half_p = 0.5 * platform_width;
            let half_x = 0.5 * sx;
            let half_y = 0.5 * sy;
            let max_steps = (((half_x.min(half_y) - half_p).max(0.0)) / sw).floor();
            for r in 0..ny {
                let y = ((r as f32) * hs - half_y).abs();
                for c in 0..nx {
                    let x = ((c as f32) * hs - half_x).abs();
                    let dist = (x.max(y) - half_p).max(0.0);
                    let step_idx = (dist / sw).floor().min(max_steps);
                    out[r * nx + c] = (max_steps - step_idx) * sh * sign;
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rough_terrain_presets_generate_valid_reproducible_heightfields() -> Result<()> {
        for preset in [
            TerrainCfg::rough_locomotion(),
            TerrainCfg::serialleg_rough(),
        ] {
            let t1 = preset.generate()?.expect("generator produces heightfield");
            let t2 = preset.generate()?.expect("generator produces heightfield");
            assert_eq!(t1.nrow, t2.nrow);
            assert_eq!(t1.ncol, t2.ncol);
            assert_eq!(t1.data, t2.data);
            assert_eq!(t1.spawns.len(), 16);
            assert!(t1.size[2] > 0.05, "expected non-trivial elevation range");
            assert!(
                t1.data
                    .iter()
                    .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
            );
            for sp in &t1.spawns {
                let sampled = t1.sample_height(sp[0], sp[1]);
                assert!((sampled - sp[2]).abs() < 1e-12);
            }
        }
        Ok(())
    }
}
