//! Declarative action manager configuration (`ActionManagerCfg`).
//!
//! Mirrors Isaac Lab / `mjlab` `ActionManager` + composable `ActionTerm` slices:
//! policy outputs are partitioned in registration order across one or more
//! position, velocity, or direct-effort action terms, with optional sim-to-real
//! step delay and exponential low-pass filtering.

use crate::envs::JointMask;
use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Sim-to-real actuator communication delay (FIFO ring buffer of control steps).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActionDelayCfg {
    /// Minimum delay in control steps (`0` = no delay).
    pub min_steps: u32,
    /// Maximum delay in control steps (`>= min_steps`; randomized per-episode when `max > min`).
    pub max_steps: u32,
}

impl ActionDelayCfg {
    #[must_use]
    pub const fn fixed(steps: u32) -> Self {
        Self {
            min_steps: steps,
            max_steps: steps,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.min_steps > self.max_steps {
            return Err(Error::InvalidConfig {
                field: "actions.delay",
                reason: format!(
                    "min_steps ({}) must be <= max_steps ({})",
                    self.min_steps, self.max_steps
                ),
            });
        }
        if self.max_steps > 8 {
            return Err(Error::InvalidConfig {
                field: "actions.delay",
                reason: format!("max_steps ({}) exceeds supported limit 8", self.max_steps),
            });
        }
        Ok(())
    }
}

/// Optional exponential low-pass filter on processed actions:
/// `u_filt[t] = alpha * u_raw[t] + (1 - alpha) * u_filt[t - 1]`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ActionFilterCfg {
    /// Blending coefficient in `(0.0, 1.0]` (`1.0` = pass-through / no filtering).
    pub alpha: f32,
}

impl Default for ActionFilterCfg {
    fn default() -> Self {
        Self { alpha: 1.0 }
    }
}

impl ActionFilterCfg {
    pub fn validate(&self) -> Result<()> {
        if !self.alpha.is_finite() || self.alpha <= 0.0 || self.alpha > 1.0 {
            return Err(Error::InvalidConfig {
                field: "actions.filter.alpha",
                reason: format!("alpha must be finite in (0, 1], got {}", self.alpha),
            });
        }
        Ok(())
    }
}

/// Composable action term mapping a slice of the policy output vector to actuator controls.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum ActionTerm {
    /// Target joint position offset: `q_target = q_default + action * scale` (when `scale` is
    /// `None`, uses the per-joint model `action_scale` from `configs/robots/<id>.toml`).
    JointPosition {
        mask: JointMask,
        scale: Option<f32>,
        use_default_offset: bool,
        clip: Option<[f32; 2]>,
    },
    /// Target joint velocity servo: `qd_target = action * scale`.
    JointVelocity {
        mask: JointMask,
        scale: Option<f32>,
        clip: Option<[f32; 2]>,
    },
    /// Direct actuator effort / torque command: `tau = action * scale`.
    JointEffort {
        mask: JointMask,
        scale: f32,
        clip: Option<[f32; 2]>,
    },
}

/// Named action term entry inside [`ActionManagerCfg`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ActionTermCfg {
    pub name: String,
    pub term: ActionTerm,
}

/// Top-level action manager configuration (`ActionManagerCfg`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ActionManagerCfg {
    /// Ordered action terms; when empty, `ActionManager` auto-derives a default mapping from
    /// the robot `Model` (position joints + velocity wheels) for backwards compatibility.
    #[serde(default)]
    pub terms: Vec<ActionTermCfg>,
    /// Optional sim-to-real action communication delay.
    #[serde(default)]
    pub delay: ActionDelayCfg,
    /// Optional first-order exponential low-pass action filter.
    #[serde(default)]
    pub filter: ActionFilterCfg,
}

impl ActionManagerCfg {
    /// Default auto-derived action manager matching the robot's actuator profile with zero delay.
    #[must_use]
    pub fn model_default() -> Self {
        Self::default()
    }

    /// Standard wheel-legged split: position-controlled legs + velocity-controlled wheels.
    #[must_use]
    pub fn wheel_legged() -> Self {
        Self {
            terms: vec![
                ActionTermCfg {
                    name: "leg_pos".into(),
                    term: ActionTerm::JointPosition {
                        mask: JointMask::ActuatedPositionOnly,
                        scale: None,
                        use_default_offset: true,
                        clip: None,
                    },
                },
                ActionTermCfg {
                    name: "wheel_vel".into(),
                    term: ActionTerm::JointVelocity {
                        mask: JointMask::VelocityOnly,
                        scale: None,
                        clip: None,
                    },
                },
            ],
            delay: ActionDelayCfg::default(),
            filter: ActionFilterCfg::default(),
        }
    }

    /// Standard humanoid full-body joint position control.
    #[must_use]
    pub fn humanoid_position() -> Self {
        Self {
            terms: vec![ActionTermCfg {
                name: "joint_pos".into(),
                term: ActionTerm::JointPosition {
                    mask: JointMask::ActuatedPositionOnly,
                    scale: None,
                    use_default_offset: true,
                    clip: None,
                },
            }],
            delay: ActionDelayCfg::default(),
            filter: ActionFilterCfg::default(),
        }
    }

    pub fn upsert(&mut self, entry: ActionTermCfg) {
        if let Some(slot) = self.terms.iter_mut().find(|t| t.name == entry.name) {
            *slot = entry;
        } else {
            self.terms.push(entry);
        }
    }

    pub fn validate(&self) -> Result<()> {
        self.delay.validate()?;
        self.filter.validate()?;
        let mut seen = BTreeSet::new();
        for entry in &self.terms {
            if entry.name.trim().is_empty() {
                return Err(Error::InvalidConfig {
                    field: "actions.name",
                    reason: "action term name must be non-empty".into(),
                });
            }
            if !seen.insert(entry.name.as_str()) {
                return Err(Error::DuplicateName {
                    kind: "action term",
                    name: entry.name.clone(),
                });
            }
            let (mask, clip) = match &entry.term {
                ActionTerm::JointPosition {
                    mask, scale, clip, ..
                }
                | ActionTerm::JointVelocity {
                    mask, scale, clip, ..
                } => {
                    if let Some(s) = *scale
                        && (!s.is_finite() || s <= 0.0)
                    {
                        return Err(Error::InvalidConfig {
                            field: "actions.scale",
                            reason: format!("scale must be finite and > 0 for `{}`", entry.name),
                        });
                    }
                    (mask, *clip)
                }
                ActionTerm::JointEffort {
                    mask, scale, clip, ..
                } => {
                    if !scale.is_finite() || *scale <= 0.0 {
                        return Err(Error::InvalidConfig {
                            field: "actions.scale",
                            reason: format!(
                                "effort scale must be finite and > 0 for `{}`",
                                entry.name
                            ),
                        });
                    }
                    (mask, *clip)
                }
            };
            if let JointMask::Entity(entity) = mask {
                entity.validate()?;
            }
            validate_clip("actions.clip", clip)?;
        }
        Ok(())
    }
}

fn validate_clip(field: &'static str, clip: Option<[f32; 2]>) -> Result<()> {
    if let Some([lo, hi]) = clip
        && (!lo.is_finite() || !hi.is_finite() || lo >= hi)
    {
        return Err(Error::InvalidConfig {
            field,
            reason: format!("clip [{lo}, {hi}] must be finite with lo < hi"),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn action_manager_validate_rejects_duplicate_term_names() {
        let mut cfg = ActionManagerCfg::humanoid_position();
        cfg.terms.push(cfg.terms[0].clone());
        assert!(matches!(
            cfg.validate(),
            Err(Error::DuplicateName {
                kind: "action term",
                ..
            })
        ));
    }
}
