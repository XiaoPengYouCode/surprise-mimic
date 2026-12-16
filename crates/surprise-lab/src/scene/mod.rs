//! Declarative interactive scene configuration and entity resolution.

pub mod interactive_scene_cfg;

pub use interactive_scene_cfg::{
    ArticulationCfg, InteractiveSceneCfg, ResolvedSceneEntity, RigidObjectCfg, RigidObjectShape,
    SceneEntityCfg, matches_name_pattern,
};
