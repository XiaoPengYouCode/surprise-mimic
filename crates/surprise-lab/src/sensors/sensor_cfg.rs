//! Declarative physics-only sensor suite (`SensorManagerCfg`).
//!
//! Mirrors `mjlab` / Isaac Lab non-visual perception sensors:
//! - [`SensorKind::Contact`]: per-foot/body normal contact forces, binary contact mask,
//!   continuous `air_time`, and `contact_time`.
//! - [`SensorKind::Imu`]: virtual body-frame IMU with configurable bias, Gaussian/uniform
//!   noise, and step delay.
//! - [`SensorKind::HeightScan`]: body-heading-aligned terrain elevation ray-cast grid.
//!
//! RGB cameras are intentionally excluded to preserve native GPU physics throughput.

use crate::sensors::patterns::{CameraConvention, PinholeCameraPatternCfg, RayPatternCfg};
use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

fn default_identity_quat() -> [f32; 4] {
    [1.0, 0.0, 0.0, 0.0]
}

fn default_max_distance() -> f32 {
    100.0
}

fn default_true() -> bool {
    true
}

fn default_camera_data_types() -> Vec<CameraDataType> {
    vec![CameraDataType::DistanceToImagePlane]
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OffsetCfg {
    #[serde(default)]
    pub pos: [f32; 3],
    #[serde(default = "default_identity_quat")]
    pub rot: [f32; 4],
}

impl Default for OffsetCfg {
    fn default() -> Self {
        Self {
            pos: [0.0, 0.0, 0.0],
            rot: default_identity_quat(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CameraOffsetCfg {
    #[serde(default)]
    pub pos: [f32; 3],
    #[serde(default = "default_identity_quat")]
    pub rot: [f32; 4],
    #[serde(default)]
    pub convention: CameraConvention,
}

impl Default for CameraOffsetCfg {
    fn default() -> Self {
        Self {
            pos: [0.0, 0.0, 0.0],
            rot: default_identity_quat(),
            convention: CameraConvention::World,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RayAlignment {
    #[default]
    Base,
    Yaw,
    World,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CameraDataType {
    #[default]
    DistanceToImagePlane,
    DistanceToCamera,
    Normals,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DepthClippingBehavior {
    #[default]
    Max,
    Zero,
    None,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RayCasterTarget {
    #[default]
    TerrainAndStatic,
    All,
    StaticOnly,
    Groups([bool; 6]),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RayCasterCfg {
    #[serde(default)]
    pub body_name: Option<String>,
    #[serde(default)]
    pub camera_name: Option<String>,
    #[serde(default)]
    pub offset: OffsetCfg,
    #[serde(default)]
    pub ray_alignment: RayAlignment,
    pub pattern: RayPatternCfg,
    #[serde(default = "default_max_distance")]
    pub max_distance: f32,
    #[serde(default)]
    pub drift_range: [f32; 2],
    #[serde(default)]
    pub update_period: f32,
    #[serde(default = "default_true")]
    pub exclude_self_body: bool,
    #[serde(default)]
    pub compute_normals: bool,
    #[serde(default)]
    pub target: RayCasterTarget,
}

impl RayCasterCfg {
    pub fn validate(&self) -> Result<()> {
        self.pattern.validate()?;
        validate_ray_common(
            self.offset.pos,
            self.offset.rot,
            self.max_distance,
            self.drift_range,
            self.update_period,
            self.body_name.as_deref(),
            self.camera_name.as_deref(),
            "sensors.ray_caster",
        )
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RayCasterCameraCfg {
    #[serde(default)]
    pub body_name: Option<String>,
    #[serde(default)]
    pub camera_name: Option<String>,
    #[serde(default)]
    pub offset: CameraOffsetCfg,
    pub pattern: PinholeCameraPatternCfg,
    #[serde(default = "default_camera_data_types")]
    pub data_types: Vec<CameraDataType>,
    #[serde(default)]
    pub min_distance: f32,
    #[serde(default = "default_max_distance")]
    pub max_distance: f32,
    #[serde(default)]
    pub depth_clipping_behavior: DepthClippingBehavior,
    #[serde(default)]
    pub drift_range: [f32; 2],
    #[serde(default)]
    pub rot_noise_deg: [f32; 3],
    #[serde(default)]
    pub depth_noise: f32,
    #[serde(default)]
    pub dropout_prob: f32,
    #[serde(default)]
    pub delay_steps: u32,
    #[serde(default)]
    pub update_period: f32,
    #[serde(default = "default_true")]
    pub exclude_self_body: bool,
    #[serde(default)]
    pub target: RayCasterTarget,
}

impl RayCasterCameraCfg {
    pub fn validate(&self) -> Result<()> {
        RayPatternCfg::PinholeCamera(self.pattern.clone()).validate()?;
        validate_ray_common(
            self.offset.pos,
            self.offset.rot,
            self.max_distance,
            self.drift_range,
            self.update_period,
            self.body_name.as_deref(),
            self.camera_name.as_deref(),
            "sensors.ray_caster_camera",
        )?;
        if !self.min_distance.is_finite()
            || self.min_distance < 0.0
            || self.min_distance >= self.max_distance
        {
            return Err(Error::InvalidConfig {
                field: "sensors.ray_caster_camera.min_distance",
                reason: format!(
                    "min_distance must be finite and in [0, max_distance), got {}",
                    self.min_distance
                ),
            });
        }
        if self.delay_steps > 4 {
            return Err(Error::InvalidConfig {
                field: "sensors.ray_caster_camera.delay_steps",
                reason: format!("delay_steps ({}) exceeds max 4", self.delay_steps),
            });
        }
        if !self
            .rot_noise_deg
            .iter()
            .all(|v| v.is_finite() && *v >= 0.0)
        {
            return Err(Error::InvalidConfig {
                field: "sensors.ray_caster_camera.rot_noise_deg",
                reason: format!(
                    "rot_noise_deg must be finite and >= 0, got {:?}",
                    self.rot_noise_deg
                ),
            });
        }
        if !self.depth_noise.is_finite() || self.depth_noise < 0.0 {
            return Err(Error::InvalidConfig {
                field: "sensors.ray_caster_camera.depth_noise",
                reason: format!(
                    "depth_noise must be finite and >= 0, got {}",
                    self.depth_noise
                ),
            });
        }
        if !self.dropout_prob.is_finite() || !(0.0..=1.0).contains(&self.dropout_prob) {
            return Err(Error::InvalidConfig {
                field: "sensors.ray_caster_camera.dropout_prob",
                reason: format!(
                    "dropout_prob must be finite and in [0, 1], got {}",
                    self.dropout_prob
                ),
            });
        }
        if self.data_types.is_empty() {
            return Err(Error::InvalidConfig {
                field: "sensors.ray_caster_camera.data_types",
                reason: "data_types must be non-empty".into(),
            });
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_ray_common(
    pos: [f32; 3],
    rot: [f32; 4],
    max_distance: f32,
    drift_range: [f32; 2],
    update_period: f32,
    body_name: Option<&str>,
    camera_name: Option<&str>,
    field: &'static str,
) -> Result<()> {
    if !pos.iter().all(|v| v.is_finite()) {
        return Err(Error::InvalidConfig {
            field,
            reason: format!("offset.pos must be finite, got {pos:?}"),
        });
    }
    let norm_sq: f32 = rot.iter().map(|v| v * v).sum();
    if !rot.iter().all(|v| v.is_finite()) || !norm_sq.is_finite() || norm_sq <= 1e-12 {
        return Err(Error::InvalidConfig {
            field,
            reason: format!("offset.rot must be finite and non-zero, got {rot:?}"),
        });
    }
    if !max_distance.is_finite() || max_distance <= 0.0 {
        return Err(Error::InvalidConfig {
            field,
            reason: format!("max_distance must be finite and > 0, got {max_distance}"),
        });
    }
    if !drift_range[0].is_finite() || !drift_range[1].is_finite() || drift_range[0] > drift_range[1]
    {
        return Err(Error::InvalidConfig {
            field,
            reason: format!("invalid drift_range {drift_range:?}"),
        });
    }
    if !update_period.is_finite() || update_period < 0.0 {
        return Err(Error::InvalidConfig {
            field,
            reason: format!("update_period must be finite and >= 0, got {update_period}"),
        });
    }
    if let Some(name) = body_name
        && name.trim().is_empty()
    {
        return Err(Error::InvalidConfig {
            field,
            reason: "body_name must be non-empty when specified".into(),
        });
    }
    if let Some(name) = camera_name
        && name.trim().is_empty()
    {
        return Err(Error::InvalidConfig {
            field,
            reason: "camera_name must be non-empty when specified".into(),
        });
    }
    Ok(())
}

/// Body selection scope for [`SensorKind::Contact`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ContactBodyFilter {
    /// Track all configured foot / wheel bodies (`Model::feet()`).
    #[default]
    Feet,
    /// Track all non-world bodies that are NOT present in `Model::feet()`.
    NonFeet,
    /// Track all non-world bodies in the articulation.
    AllBodies,
    /// Track explicit body name substrings (case-insensitive).
    BodyNames(Vec<String>),
    /// Track bodies selected by a [`crate::scene::SceneEntityCfg`] pattern selector.
    Entity(crate::scene::SceneEntityCfg),
}

/// Supported physics sensor modalities.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum SensorKind {
    /// Tracks normal contact force magnitude, boolean contact state, continuous air time,
    /// and continuous contact time across selected bodies.
    Contact {
        bodies: ContactBodyFilter,
        /// Normal force threshold (N) or kinematic clearance threshold used to declare contact.
        force_threshold: f32,
        /// Track continuous `air_time` and `contact_time` accumulators across steps.
        track_air_time: bool,
    },
    /// Virtual Inertial Measurement Unit mounted on `body_name` (`None` = root / torso).
    Imu {
        body_name: Option<String>,
        /// Linear acceleration noise amplitude (m/s²).
        lin_acc_noise: f32,
        /// Angular velocity noise amplitude (rad/s).
        ang_vel_noise: f32,
        /// Constant per-episode linear acceleration bias range (m/s²).
        lin_acc_bias: f32,
        /// Constant per-episode angular velocity bias range (rad/s).
        ang_vel_bias: f32,
        /// Sensor readout delay in control steps (`0..=4`).
        delay_steps: u32,
    },
    /// Body-heading-aligned terrain height scan grid (`[-size[0]/2, +size[0]/2] × [-size[1]/2, +size[1]/2]`).
    HeightScan {
        size: [f32; 2],
        resolution: f32,
        offset: f32,
    },
    RayCaster(RayCasterCfg),
    RayCasterCamera(RayCasterCameraCfg),
}

/// Named sensor configuration entry inside [`SensorManagerCfg`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SensorTermCfg {
    pub name: String,
    pub kind: SensorKind,
}

/// Collection of physics sensors attached to an environment (`SensorManagerCfg`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SensorManagerCfg {
    #[serde(default)]
    pub sensors: Vec<SensorTermCfg>,
}

impl SensorManagerCfg {
    /// Standard locomotion sensor suite: foot/wheel contact sensor + root IMU.
    #[must_use]
    pub fn standard_locomotion() -> Self {
        Self {
            sensors: vec![
                SensorTermCfg {
                    name: "contact_feet".into(),
                    kind: SensorKind::Contact {
                        bodies: ContactBodyFilter::Feet,
                        force_threshold: 1.0,
                        track_air_time: true,
                    },
                },
                SensorTermCfg {
                    name: "imu".into(),
                    kind: SensorKind::Imu {
                        body_name: None,
                        lin_acc_noise: 0.20,
                        ang_vel_noise: 0.05,
                        lin_acc_bias: 0.05,
                        ang_vel_bias: 0.01,
                        delay_steps: 0,
                    },
                },
            ],
        }
    }

    /// Upserts a `"contact_illegal"` contact sensor tracking all non-foot bodies.
    #[must_use]
    pub fn with_illegal_contact(mut self, force_threshold: f32) -> Self {
        self.upsert(SensorTermCfg {
            name: "contact_illegal".into(),
            kind: SensorKind::Contact {
                bodies: ContactBodyFilter::NonFeet,
                force_threshold,
                track_air_time: false,
            },
        });
        self
    }

    #[must_use]
    pub fn ray_caster(mut self, name: impl Into<String>, cfg: RayCasterCfg) -> Self {
        self.upsert(SensorTermCfg {
            name: name.into(),
            kind: SensorKind::RayCaster(cfg),
        });
        self
    }

    #[must_use]
    pub fn ray_caster_camera(mut self, name: impl Into<String>, cfg: RayCasterCameraCfg) -> Self {
        self.upsert(SensorTermCfg {
            name: name.into(),
            kind: SensorKind::RayCasterCamera(cfg),
        });
        self
    }

    pub fn upsert(&mut self, entry: SensorTermCfg) {
        if let Some(slot) = self.sensors.iter_mut().find(|s| s.name == entry.name) {
            *slot = entry;
        } else {
            self.sensors.push(entry);
        }
    }

    #[must_use]
    pub fn get(&self, name: &str) -> Option<&SensorTermCfg> {
        self.sensors.iter().find(|s| s.name == name)
    }

    pub fn validate(&self) -> Result<()> {
        let mut seen = BTreeSet::new();
        for entry in &self.sensors {
            if entry.name.trim().is_empty() {
                return Err(Error::InvalidConfig {
                    field: "sensors.name",
                    reason: "sensor name must be non-empty".into(),
                });
            }
            if !seen.insert(entry.name.as_str()) {
                return Err(Error::DuplicateName {
                    kind: "sensor",
                    name: entry.name.clone(),
                });
            }
            match &entry.kind {
                SensorKind::Contact {
                    bodies,
                    force_threshold,
                    ..
                } => {
                    if !force_threshold.is_finite() || *force_threshold < 0.0 {
                        return Err(Error::InvalidConfig {
                            field: "sensors.contact.force_threshold",
                            reason: format!(
                                "force_threshold must be finite and >= 0, got {force_threshold}"
                            ),
                        });
                    }
                    match bodies {
                        ContactBodyFilter::BodyNames(names) if names.is_empty() => {
                            return Err(Error::InvalidConfig {
                                field: "sensors.contact.bodies",
                                reason: "BodyNames filter must be non-empty".into(),
                            });
                        }
                        ContactBodyFilter::Entity(entity) => {
                            entity.validate()?;
                        }
                        ContactBodyFilter::Feet
                        | ContactBodyFilter::NonFeet
                        | ContactBodyFilter::AllBodies
                        | ContactBodyFilter::BodyNames(_) => {}
                    }
                }
                SensorKind::Imu {
                    lin_acc_noise,
                    ang_vel_noise,
                    lin_acc_bias,
                    ang_vel_bias,
                    delay_steps,
                    ..
                } => {
                    for (field, val) in [
                        ("sensors.imu.lin_acc_noise", *lin_acc_noise),
                        ("sensors.imu.ang_vel_noise", *ang_vel_noise),
                        ("sensors.imu.lin_acc_bias", *lin_acc_bias),
                        ("sensors.imu.ang_vel_bias", *ang_vel_bias),
                    ] {
                        if !val.is_finite() || val < 0.0 {
                            return Err(Error::InvalidConfig {
                                field,
                                reason: format!("expected finite value >= 0, got {val}"),
                            });
                        }
                    }
                    if *delay_steps > 4 {
                        return Err(Error::InvalidConfig {
                            field: "sensors.imu.delay_steps",
                            reason: format!("delay_steps ({delay_steps}) exceeds max 4"),
                        });
                    }
                }
                SensorKind::HeightScan {
                    size,
                    resolution,
                    offset,
                } => {
                    if !size[0].is_finite()
                        || !size[1].is_finite()
                        || size[0] <= 0.0
                        || size[1] <= 0.0
                    {
                        return Err(Error::InvalidConfig {
                            field: "sensors.height_scan.size",
                            reason: format!("size must be finite and > 0, got {size:?}"),
                        });
                    }
                    if !resolution.is_finite() || *resolution <= 0.0 {
                        return Err(Error::InvalidConfig {
                            field: "sensors.height_scan.resolution",
                            reason: format!("resolution must be finite and > 0, got {resolution}"),
                        });
                    }
                    if !offset.is_finite() {
                        return Err(Error::InvalidConfig {
                            field: "sensors.height_scan.offset",
                            reason: format!("offset must be finite, got {offset}"),
                        });
                    }
                }
                SensorKind::RayCaster(cfg) => cfg.validate()?,
                SensorKind::RayCasterCamera(cfg) => cfg.validate()?,
            }
        }
        Ok(())
    }
}
