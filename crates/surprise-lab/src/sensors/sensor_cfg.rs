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

use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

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
            }
        }
        Ok(())
    }
}
