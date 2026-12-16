//! Declarative interactive scene and entity selector configuration (`InteractiveSceneCfg`,
//! `SceneEntityCfg`, `ArticulationCfg`, `RigidObjectCfg`).
//!
//! Mirrors Isaac Lab / `mjlab` `InteractiveSceneCfg` and `SceneEntityCfg`:
//! - [`SceneEntityCfg`] selects an articulation or rigid object by name plus optional
//!   joint-name and body-name glob / regex patterns (`*`, `.*`, `?`), resolving once
//!   against a robot [`crate::assets::Model`] into concrete indices ([`ResolvedSceneEntity`]).
//! - [`InteractiveSceneCfg`] declares parallel environment count, spacing, articulations,
//!   and auxiliary rigid objects in the scene.

use crate::assets::Model;
use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::BTreeSet;

enum PatToken {
    Star,
    Any,
    Literal(char),
}

fn tokenize_pattern(pattern: &str) -> Vec<PatToken> {
    let chars: Vec<char> = pattern.chars().flat_map(char::to_lowercase).collect();
    let mut tokens = Vec::with_capacity(chars.len());
    let mut i = 0;
    while i < chars.len() {
        let token = match (chars[i], chars.get(i + 1).copied()) {
            ('.', Some('*')) => {
                i += 2;
                PatToken::Star
            }
            ('*', _) => {
                i += 1;
                PatToken::Star
            }
            ('?', _) => {
                i += 1;
                PatToken::Any
            }
            (c, _) => {
                i += 1;
                PatToken::Literal(c)
            }
        };
        if matches!(token, PatToken::Star) && matches!(tokens.last(), Some(PatToken::Star)) {
            continue;
        }
        tokens.push(token);
    }
    tokens
}

fn matches_tokens(tokens: &[PatToken], text: &[char]) -> bool {
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti: usize = 0;

    while ti < text.len() {
        match tokens.get(pi) {
            Some(PatToken::Any) => {
                pi += 1;
                ti += 1;
            }
            Some(PatToken::Literal(c)) if *c == text[ti] => {
                pi += 1;
                ti += 1;
            }
            Some(PatToken::Star) => {
                star_pi = Some(pi);
                star_ti = ti;
                pi += 1;
            }
            _ => {
                if let Some(sp) = star_pi {
                    pi = sp + 1;
                    star_ti += 1;
                    ti = star_ti;
                } else {
                    return false;
                }
            }
        }
    }

    while matches!(tokens.get(pi), Some(PatToken::Star)) {
        pi += 1;
    }
    pi == tokens.len()
}

/// Case-insensitive glob/regex-style pattern matching for joint and body names.
///
/// Supported wildcards:
/// - `*` and `.*` both match any sequence of zero or more characters (so Isaac Lab regex
///   patterns such as `".*_hip.*"` and `".*"` work identically to `"*_hip*"` and `"*"`).
/// - `?` matches any single character.
/// - Patterns without `*` or `?` match exact names case-insensitively (e.g.
///   `"left_hip_pitch_joint"` matches only `"left_hip_pitch_joint"`).
#[must_use]
pub fn matches_name_pattern(pattern: &str, target: &str) -> bool {
    let tokens = tokenize_pattern(pattern);
    let text: Vec<char> = target.chars().flat_map(char::to_lowercase).collect();
    matches_tokens(&tokens, &text)
}

fn resolve_patterns<S: AsRef<str>>(
    patterns: &[String],
    candidates: &[S],
    preserve_order: bool,
    field: &'static str,
    kind: &'static str,
    model_id: &str,
) -> Result<Vec<usize>> {
    if patterns.is_empty() {
        return Ok((0..candidates.len()).collect());
    }

    let lowered_candidates: Vec<Vec<char>> = candidates
        .iter()
        .map(|name| name.as_ref().chars().flat_map(char::to_lowercase).collect())
        .collect();
    let compiled: Vec<(&str, Vec<PatToken>)> = patterns
        .iter()
        .map(|p| (p.as_str(), tokenize_pattern(p)))
        .collect();

    let mut matched_by_pattern: Vec<Vec<usize>> = Vec::with_capacity(compiled.len());
    for (raw, tokens) in &compiled {
        let hits: Vec<usize> = lowered_candidates
            .iter()
            .enumerate()
            .filter_map(|(idx, text)| matches_tokens(tokens, text).then_some(idx))
            .collect();
        if hits.is_empty() {
            return Err(Error::InvalidConfig {
                field,
                reason: format!("pattern `{raw}` matched no {kind} on model `{model_id}`"),
            });
        }
        matched_by_pattern.push(hits);
    }

    if preserve_order {
        let mut seen = BTreeSet::new();
        let mut ids = Vec::new();
        for hits in matched_by_pattern {
            for idx in hits {
                if seen.insert(idx) {
                    ids.push(idx);
                }
            }
        }
        Ok(ids)
    } else {
        let mut seen = BTreeSet::new();
        for hits in matched_by_pattern {
            seen.extend(hits);
        }
        Ok(seen.into_iter().collect())
    }
}

fn default_entity_name() -> String {
    "robot".to_owned()
}

/// Resolved joint and body indices for a [`SceneEntityCfg`] bound to a concrete [`Model`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedSceneEntity {
    pub name: String,
    /// 0-based joint indices (`0..model.joints()`).
    pub joint_ids: Vec<usize>,
    /// 0-based link/body indices (`0..model.links.len()`).
    pub body_ids: Vec<usize>,
}

/// Declarative selector targeting a named scene entity and optional joint/body subsets
/// (mirrors Isaac Lab / `mjlab` `SceneEntityCfg`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SceneEntityCfg {
    /// Target entity name in [`InteractiveSceneCfg`] (defaults to `"robot"`).
    #[serde(default = "default_entity_name")]
    pub name: String,
    /// Optional joint name patterns (glob `*`/`?` or `.*`); empty selects all joints.
    #[serde(default)]
    pub joint_names: Vec<String>,
    /// Optional body/link name patterns (glob `*`/`?` or `.*`); empty selects all bodies.
    #[serde(default)]
    pub body_names: Vec<String>,
    /// When `true`, resolved indices preserve pattern order (deduplicated) instead of model order.
    #[serde(default)]
    pub preserve_order: bool,
}

impl Default for SceneEntityCfg {
    fn default() -> Self {
        Self::robot()
    }
}

impl SceneEntityCfg {
    /// Selects all joints and bodies of the default `"robot"` articulation.
    #[must_use]
    pub fn robot() -> Self {
        Self {
            name: default_entity_name(),
            joint_names: Vec::new(),
            body_names: Vec::new(),
            preserve_order: false,
        }
    }

    /// Selects joints matching `patterns` on the default `"robot"` articulation.
    #[must_use]
    pub fn joints<I, S>(patterns: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self::robot().with_joint_names(patterns)
    }

    /// Selects bodies matching `patterns` on the default `"robot"` articulation.
    #[must_use]
    pub fn bodies<I, S>(patterns: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self::robot().with_body_names(patterns)
    }

    /// Overrides the target entity name.
    #[must_use]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Replaces the joint name pattern list.
    #[must_use]
    pub fn with_joint_names<I, S>(mut self, patterns: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.joint_names = patterns.into_iter().map(Into::into).collect();
        self
    }

    /// Replaces the body/link name pattern list.
    #[must_use]
    pub fn with_body_names<I, S>(mut self, patterns: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.body_names = patterns.into_iter().map(Into::into).collect();
        self
    }

    /// Controls whether resolved indices preserve pattern order (`true`) or model order (`false`).
    #[must_use]
    pub const fn preserve_order(mut self, preserve: bool) -> Self {
        self.preserve_order = preserve;
        self
    }

    /// Validates static selector fields without binding to a concrete [`Model`].
    pub fn validate(&self) -> Result<()> {
        if self.name.trim().is_empty() {
            return Err(Error::InvalidConfig {
                field: "scene_entity.name",
                reason: "scene entity name must be non-empty".into(),
            });
        }
        if self.joint_names.iter().any(|p| p.trim().is_empty()) {
            return Err(Error::InvalidConfig {
                field: "scene_entity.joint_names",
                reason: "joint name patterns must be non-empty".into(),
            });
        }
        if self.body_names.iter().any(|p| p.trim().is_empty()) {
            return Err(Error::InvalidConfig {
                field: "scene_entity.body_names",
                reason: "body name patterns must be non-empty".into(),
            });
        }
        Ok(())
    }

    /// Resolves joint and body patterns against `model` for the named active articulation
    /// into concrete 0-based indices.
    pub fn resolve_for_entity(
        &self,
        model: &Model,
        active_entity_name: &str,
    ) -> Result<ResolvedSceneEntity> {
        self.validate()?;
        if self.name != active_entity_name {
            return Err(Error::InvalidConfig {
                field: "scene_entity.name",
                reason: format!(
                    "scene entity `{}` does not match active articulation `{active_entity_name}`",
                    self.name
                ),
            });
        }

        let joint_names: Vec<Cow<'_, str>> = (0..model.joints())
            .map(|idx| model.joint_name(idx))
            .collect();
        let joint_ids = resolve_patterns(
            &self.joint_names,
            &joint_names,
            self.preserve_order,
            "scene_entity.joint_names",
            "joints",
            &model.id,
        )?;

        let body_names: Vec<&str> = model.links.iter().map(|l| l.name.as_str()).collect();
        let body_ids = resolve_patterns(
            &self.body_names,
            &body_names,
            self.preserve_order,
            "scene_entity.body_names",
            "bodies",
            &model.id,
        )?;

        Ok(ResolvedSceneEntity {
            name: self.name.clone(),
            joint_ids,
            body_ids,
        })
    }

    /// Resolves joint and body patterns against `model` assuming the default `"robot"` articulation.
    pub fn resolve(&self, model: &Model) -> Result<ResolvedSceneEntity> {
        self.resolve_for_entity(model, "robot")
    }

    /// Resolves only joint indices for `active_entity_name`, rejecting body-only selectors
    /// (`joint_names.is_empty() && !body_names.is_empty()`) so a body selector cannot silently
    /// expand to all joints.
    pub fn resolve_joints_for_entity(
        &self,
        model: &Model,
        active_entity_name: &str,
    ) -> Result<Vec<usize>> {
        if self.joint_names.is_empty() && !self.body_names.is_empty() {
            return Err(Error::InvalidConfig {
                field: "scene_entity.joint_names",
                reason: format!(
                    "scene entity `{}` specifies body_names {:?} without joint_names; cannot use a body-only selector as a joint mask",
                    self.name, self.body_names
                ),
            });
        }
        Ok(self
            .resolve_for_entity(model, active_entity_name)?
            .joint_ids)
    }

    /// Resolves only body indices for `active_entity_name`, rejecting joint-only selectors
    /// (`body_names.is_empty() && !joint_names.is_empty()`) so a joint selector cannot silently
    /// expand to all bodies.
    pub fn resolve_bodies_for_entity(
        &self,
        model: &Model,
        active_entity_name: &str,
    ) -> Result<Vec<usize>> {
        if self.body_names.is_empty() && !self.joint_names.is_empty() {
            return Err(Error::InvalidConfig {
                field: "scene_entity.body_names",
                reason: format!(
                    "scene entity `{}` specifies joint_names {:?} without body_names; cannot use a joint-only selector as a body filter",
                    self.name, self.joint_names
                ),
            });
        }
        Ok(self.resolve_for_entity(model, active_entity_name)?.body_ids)
    }
}

/// Declarative articulation entry inside [`InteractiveSceneCfg`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ArticulationCfg {
    pub name: String,
    /// Optional robot registry id (`""` inherits the active robot selected at runtime).
    #[serde(default)]
    pub robot_id: String,
    pub init_pos: [f32; 3],
    pub init_quat: [f32; 4],
}

impl Default for ArticulationCfg {
    fn default() -> Self {
        Self {
            name: default_entity_name(),
            robot_id: String::new(),
            init_pos: [0.0; 3],
            init_quat: [1.0, 0.0, 0.0, 0.0],
        }
    }
}

/// Primitive collision/visual geometry for a [`RigidObjectCfg`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum RigidObjectShape {
    Box { half_extents: [f32; 3] },
    Sphere { radius: f32 },
    Cylinder { radius: f32, half_height: f32 },
}

/// Declarative rigid object entry inside [`InteractiveSceneCfg`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RigidObjectCfg {
    pub name: String,
    pub shape: RigidObjectShape,
    pub mass: f32,
    pub init_pos: [f32; 3],
    pub init_quat: [f32; 4],
    pub is_static: bool,
}

/// Top-level scene blueprint declaring parallel environments, spacing, articulations,
/// and auxiliary rigid objects (`InteractiveSceneCfg`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InteractiveSceneCfg {
    pub num_envs: usize,
    pub env_spacing: f32,
    #[serde(default)]
    pub articulations: Vec<ArticulationCfg>,
    #[serde(default)]
    pub rigid_objects: Vec<RigidObjectCfg>,
}

impl Default for InteractiveSceneCfg {
    fn default() -> Self {
        Self::single_robot()
    }
}

impl InteractiveSceneCfg {
    /// Standard single-articulation scene (`"robot"`, 256 envs, 2.5 m spacing).
    #[must_use]
    pub fn single_robot() -> Self {
        Self {
            num_envs: 256,
            env_spacing: 2.5,
            articulations: vec![ArticulationCfg::default()],
            rigid_objects: Vec::new(),
        }
    }

    /// True if any articulation or rigid object in the scene has the given `name`.
    #[must_use]
    pub fn has_entity(&self, name: &str) -> bool {
        self.has_articulation(name) || self.rigid_objects.iter().any(|o| o.name == name)
    }

    /// True if an articulation in the scene has the given `name`.
    #[must_use]
    pub fn has_articulation(&self, name: &str) -> bool {
        self.articulations.iter().any(|a| a.name == name)
    }

    /// Returns the primary (first declared) articulation in the scene, if any.
    #[must_use]
    pub fn primary_articulation(&self) -> Option<&ArticulationCfg> {
        self.articulations.first()
    }

    /// Inserts or replaces an articulation by `cfg.name`.
    pub fn upsert_articulation(&mut self, cfg: ArticulationCfg) {
        if let Some(slot) = self.articulations.iter_mut().find(|a| a.name == cfg.name) {
            *slot = cfg;
        } else {
            self.articulations.push(cfg);
        }
    }

    /// Inserts or replaces a rigid object by `cfg.name`.
    pub fn upsert_rigid_object(&mut self, cfg: RigidObjectCfg) {
        if let Some(slot) = self.rigid_objects.iter_mut().find(|o| o.name == cfg.name) {
            *slot = cfg;
        } else {
            self.rigid_objects.push(cfg);
        }
    }

    /// Validates scene dimensions, entity names (rejecting duplicates), masses, shapes, and poses.
    pub fn validate(&self) -> Result<()> {
        if self.num_envs == 0 {
            return Err(Error::InvalidConfig {
                field: "scene.num_envs",
                reason: "num_envs must be >= 1".into(),
            });
        }
        if !self.env_spacing.is_finite() || self.env_spacing <= 0.0 {
            return Err(Error::InvalidConfig {
                field: "scene.env_spacing",
                reason: format!(
                    "env_spacing must be finite and > 0, got {}",
                    self.env_spacing
                ),
            });
        }

        let mut seen = BTreeSet::new();
        for art in &self.articulations {
            if art.name.trim().is_empty() {
                return Err(Error::InvalidConfig {
                    field: "scene.articulations.name",
                    reason: "articulation name must be non-empty".into(),
                });
            }
            if !seen.insert(art.name.as_str()) {
                return Err(Error::DuplicateName {
                    kind: "scene entity",
                    name: art.name.clone(),
                });
            }
            validate_pose(
                "scene.articulations.init_pos",
                "scene.articulations.init_quat",
                art.init_pos,
                art.init_quat,
            )?;
        }

        for obj in &self.rigid_objects {
            if obj.name.trim().is_empty() {
                return Err(Error::InvalidConfig {
                    field: "scene.rigid_objects.name",
                    reason: "rigid object name must be non-empty".into(),
                });
            }
            if !seen.insert(obj.name.as_str()) {
                return Err(Error::DuplicateName {
                    kind: "scene entity",
                    name: obj.name.clone(),
                });
            }
            if !obj.is_static {
                if !obj.mass.is_finite() || obj.mass <= 0.0 {
                    return Err(Error::InvalidConfig {
                        field: "scene.rigid_objects.mass",
                        reason: format!(
                            "dynamic rigid object `{}` mass must be finite and > 0, got {}",
                            obj.name, obj.mass
                        ),
                    });
                }
            } else if !obj.mass.is_finite() || obj.mass < 0.0 {
                return Err(Error::InvalidConfig {
                    field: "scene.rigid_objects.mass",
                    reason: format!(
                        "static rigid object `{}` mass must be finite and >= 0, got {}",
                        obj.name, obj.mass
                    ),
                });
            }
            validate_shape(&obj.name, obj.shape)?;
            validate_pose(
                "scene.rigid_objects.init_pos",
                "scene.rigid_objects.init_quat",
                obj.init_pos,
                obj.init_quat,
            )?;
        }

        Ok(())
    }
}

fn validate_pose(
    pos_field: &'static str,
    quat_field: &'static str,
    pos: [f32; 3],
    quat: [f32; 4],
) -> Result<()> {
    if !pos.iter().all(|v| v.is_finite()) {
        return Err(Error::InvalidConfig {
            field: pos_field,
            reason: format!("init_pos must be finite, got {pos:?}"),
        });
    }
    let norm_sq: f32 = quat.iter().map(|v| v * v).sum();
    if !quat.iter().all(|v| v.is_finite()) || !norm_sq.is_finite() || norm_sq <= 1e-12 {
        return Err(Error::InvalidConfig {
            field: quat_field,
            reason: format!("init_quat must be finite and non-zero, got {quat:?}"),
        });
    }
    Ok(())
}

fn validate_shape(name: &str, shape: RigidObjectShape) -> Result<()> {
    match shape {
        RigidObjectShape::Box { half_extents } => {
            if !half_extents.iter().all(|&v| v.is_finite() && v > 0.0) {
                return Err(Error::InvalidConfig {
                    field: "scene.rigid_objects.shape",
                    reason: format!(
                        "box half_extents for `{name}` must be finite and > 0, got {half_extents:?}"
                    ),
                });
            }
        }
        RigidObjectShape::Sphere { radius } => {
            if !radius.is_finite() || radius <= 0.0 {
                return Err(Error::InvalidConfig {
                    field: "scene.rigid_objects.shape",
                    reason: format!(
                        "sphere radius for `{name}` must be finite and > 0, got {radius}"
                    ),
                });
            }
        }
        RigidObjectShape::Cylinder {
            radius,
            half_height,
        } => {
            if !radius.is_finite()
                || radius <= 0.0
                || !half_height.is_finite()
                || half_height <= 0.0
            {
                return Err(Error::InvalidConfig {
                    field: "scene.rigid_objects.shape",
                    reason: format!(
                        "cylinder dimensions for `{name}` must be finite and > 0, got radius={radius}, half_height={half_height}"
                    ),
                });
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_name_pattern_supports_exact_glob_and_dot_star() {
        // Exact case-insensitive match when no wildcards are present.
        assert!(matches_name_pattern(
            "left_hip_pitch_joint",
            "left_hip_pitch_joint"
        ));
        assert!(matches_name_pattern(
            "LEFT_HIP_PITCH_JOINT",
            "left_hip_pitch_joint"
        ));
        assert!(!matches_name_pattern("hip", "left_hip_pitch_joint"));

        // Glob `*` and Isaac Lab regex `.*` behave identically.
        assert!(matches_name_pattern("*hip*", "left_hip_pitch_joint"));
        assert!(matches_name_pattern(".*_hip.*", "left_hip_pitch_joint"));
        assert!(matches_name_pattern(".*HIP.*", "right_hip_yaw_joint"));
        assert!(matches_name_pattern("*", "anything"));
        assert!(matches_name_pattern(".*", "anything"));
        assert!(matches_name_pattern(".*", ""));
        assert!(!matches_name_pattern(".*_knee.*", "left_hip_pitch_joint"));

        // Single-character wildcard `?`.
        assert!(matches_name_pattern("leg_?_joint", "leg_0_joint"));
        assert!(!matches_name_pattern("leg_?_joint", "leg_10_joint"));
    }

    #[test]
    fn scene_entity_resolve_respects_preserve_order_and_rejects_empty_matches() {
        let model = Model::new().expect("embedded G1 model loads");

        let model_order = SceneEntityCfg::joints([".*right_hip.*", ".*left_hip.*"])
            .preserve_order(false)
            .resolve(&model)
            .expect("hip joints resolve in model order");
        let pattern_order = SceneEntityCfg::joints([".*right_hip.*", ".*left_hip.*"])
            .preserve_order(true)
            .resolve(&model)
            .expect("hip joints resolve in pattern order");

        // On G1, left hip joints are indices 0..3 and right hip joints are 6..9.
        assert_eq!(model_order.joint_ids, vec![0, 1, 2, 6, 7, 8]);
        assert_eq!(pattern_order.joint_ids, vec![6, 7, 8, 0, 1, 2]);

        // Duplicate patterns do not produce duplicate indices.
        let dedup = SceneEntityCfg::joints(["left_hip_pitch_joint", ".*left_hip.*"])
            .preserve_order(true)
            .resolve(&model)
            .expect("deduplicated resolution");
        assert_eq!(dedup.joint_ids, vec![0, 1, 2]);

        // Body patterns include root link ("pelvis" at index 0) and child links ("torso_link").
        let bodies = SceneEntityCfg::bodies(["torso_link", "pelvis"])
            .preserve_order(true)
            .resolve(&model)
            .expect("bodies resolve");
        assert_eq!(bodies.body_ids.len(), 2);
        assert_eq!(model.links[bodies.body_ids[0]].name, "torso_link");
        assert_eq!(model.links[bodies.body_ids[1]].name, "pelvis");

        // Unmatched joint pattern fails with InvalidConfig.
        let err_j = SceneEntityCfg::joints([".*nonexistent_joint.*"])
            .resolve(&model)
            .expect_err("unmatched joint pattern must fail");
        assert!(matches!(
            err_j,
            Error::InvalidConfig {
                field: "scene_entity.joint_names",
                ..
            }
        ));

        // Unmatched body pattern fails with InvalidConfig.
        let err_b = SceneEntityCfg::bodies(["nonexistent_body"])
            .resolve(&model)
            .expect_err("unmatched body pattern must fail");
        assert!(matches!(
            err_b,
            Error::InvalidConfig {
                field: "scene_entity.body_names",
                ..
            }
        ));
    }

    #[test]
    fn scene_entity_resolve_rejects_entity_mismatch_typos_and_wrong_selector_kind() {
        let model = Model::new().expect("embedded G1 model loads");

        // Entity-name mismatch must fail with InvalidConfig on scene_entity.name.
        let mismatch = SceneEntityCfg::robot()
            .with_name("other_robot")
            .resolve_for_entity(&model, "robot")
            .expect_err("mismatched active entity name must fail");
        assert!(matches!(
            mismatch,
            Error::InvalidConfig {
                field: "scene_entity.name",
                ..
            }
        ));
        let ok_custom = SceneEntityCfg::joints(["left_hip_pitch_joint"])
            .with_name("hero")
            .resolve_for_entity(&model, "hero")
            .expect("matching custom articulation name resolves");
        assert_eq!(ok_custom.joint_ids, vec![0]);

        // Per-pattern zero-match typo rejection: even when another pattern matches, a typo fails.
        let joint_typo = SceneEntityCfg::joints(["left_hip_pitch_joint", "typo_joint"])
            .resolve(&model)
            .expect_err("unmatched typo joint pattern must fail");
        assert!(matches!(
            joint_typo,
            Error::InvalidConfig {
                field: "scene_entity.joint_names",
                ref reason,
            } if reason.contains("typo_joint")
        ));

        let body_typo = SceneEntityCfg::bodies(["pelvis", "typo_body"])
            .resolve(&model)
            .expect_err("unmatched typo body pattern must fail");
        assert!(matches!(
            body_typo,
            Error::InvalidConfig {
                field: "scene_entity.body_names",
                ref reason,
            } if reason.contains("typo_body")
        ));

        // resolve_joints_for_entity rejects a body-only selector.
        let body_only_as_joints = SceneEntityCfg::bodies(["pelvis"])
            .resolve_joints_for_entity(&model, "robot")
            .expect_err("body-only selector must not resolve as joints");
        assert!(matches!(
            body_only_as_joints,
            Error::InvalidConfig {
                field: "scene_entity.joint_names",
                ..
            }
        ));

        // resolve_bodies_for_entity rejects a joint-only selector.
        let joint_only_as_bodies = SceneEntityCfg::joints(["left_hip_pitch_joint"])
            .resolve_bodies_for_entity(&model, "robot")
            .expect_err("joint-only selector must not resolve as bodies");
        assert!(matches!(
            joint_only_as_bodies,
            Error::InvalidConfig {
                field: "scene_entity.body_names",
                ..
            }
        ));

        // Unfiltered entity selector works for both joints and bodies.
        let all_joints = SceneEntityCfg::robot()
            .resolve_joints_for_entity(&model, "robot")
            .expect("unfiltered selector resolves all joints");
        assert_eq!(all_joints.len(), model.joints());
        let all_bodies = SceneEntityCfg::robot()
            .resolve_bodies_for_entity(&model, "robot")
            .expect("unfiltered selector resolves all bodies");
        assert_eq!(all_bodies.len(), model.links.len());
    }

    #[test]
    fn interactive_scene_cfg_validates_entities_shapes_and_duplicates() {
        let mut scene = InteractiveSceneCfg::single_robot();
        assert!(scene.validate().is_ok());
        assert!(scene.has_entity("robot"));
        assert!(scene.has_articulation("robot"));
        assert_eq!(
            scene.primary_articulation().map(|a| a.name.as_str()),
            Some("robot")
        );

        scene.upsert_rigid_object(RigidObjectCfg {
            name: "box_0".into(),
            shape: RigidObjectShape::Box {
                half_extents: [0.2, 0.2, 0.2],
            },
            mass: 5.0,
            init_pos: [1.0, 0.0, 0.2],
            init_quat: [1.0, 0.0, 0.0, 0.0],
            is_static: false,
        });
        assert!(scene.has_entity("box_0"));
        assert!(!scene.has_articulation("box_0"));
        assert!(scene.validate().is_ok());

        // Duplicate name across articulation and rigid object fails with DuplicateName.
        let mut dup = scene.clone();
        dup.rigid_objects.push(RigidObjectCfg {
            name: "robot".into(),
            shape: RigidObjectShape::Sphere { radius: 0.1 },
            mass: 1.0,
            init_pos: [0.0; 3],
            init_quat: [1.0, 0.0, 0.0, 0.0],
            is_static: false,
        });
        assert!(matches!(
            dup.validate(),
            Err(Error::DuplicateName {
                kind: "scene entity",
                ..
            })
        ));

        // Non-positive env_spacing fails.
        let mut bad_spacing = scene.clone();
        bad_spacing.env_spacing = 0.0;
        assert!(matches!(
            bad_spacing.validate(),
            Err(Error::InvalidConfig {
                field: "scene.env_spacing",
                ..
            })
        ));

        // Non-positive mass on dynamic rigid object fails, while zero mass on static succeeds.
        let mut bad_mass = scene.clone();
        bad_mass.rigid_objects[0].mass = 0.0;
        assert!(matches!(
            bad_mass.validate(),
            Err(Error::InvalidConfig {
                field: "scene.rigid_objects.mass",
                ..
            })
        ));
        bad_mass.rigid_objects[0].is_static = true;
        assert!(bad_mass.validate().is_ok());

        // Invalid shape fails.
        let mut bad_shape = scene.clone();
        bad_shape.rigid_objects[0].shape = RigidObjectShape::Cylinder {
            radius: 0.1,
            half_height: -0.2,
        };
        assert!(matches!(
            bad_shape.validate(),
            Err(Error::InvalidConfig {
                field: "scene.rigid_objects.shape",
                ..
            })
        ));
    }
}
