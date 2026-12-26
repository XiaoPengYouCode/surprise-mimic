//! Static physics-primitive feature gates deduced from an [`EngineModel`].
//!
//! Used by `ForestEngine` to specialize CubeCL kernels via `#[comptime]` flags
//! so unused joint types, contact primitives, or constraint solvers are
//! eliminated at compile time.

use std::collections::BTreeSet;
use surprise_model::{EngineModel, GeomType, JointType};

/// Feature flags statically deduced from an [`EngineModel`] for dead-code
/// elimination in CubeCL kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelFeatureFlags {
    pub has_free: bool,
    pub has_ball: bool,
    pub has_slide: bool,
    pub has_hinge: bool,
    pub has_plane_sphere: bool,
    pub has_plane_capsule: bool,
    pub has_plane_box: bool,
    pub has_plane_cylinder: bool,
    pub has_plane_ellipsoid: bool,
    pub has_plane_mesh: bool,
    pub has_hfield: bool,
    pub has_box_terrain: bool,
    pub has_sphere_sphere: bool,
    pub has_sphere_capsule: bool,
    pub has_capsule_capsule: bool,
    pub has_ellipsoid_pair: bool,
    pub has_convex_pair: bool,
    pub has_elliptic_cone: bool,
    pub has_noslip: bool,
    pub has_equality: bool,
    pub has_tendon: bool,
    pub has_muscle: bool,
}

/// Inspect `model` and deduce the exact minimal set of physics primitives used.
pub fn deduce_feature_flags(model: &EngineModel) -> ModelFeatureFlags {
    let mut f = ModelFeatureFlags {
        has_free: false,
        has_ball: false,
        has_slide: false,
        has_hinge: false,
        has_plane_sphere: false,
        has_plane_capsule: false,
        has_plane_box: false,
        has_plane_cylinder: false,
        has_plane_ellipsoid: false,
        has_plane_mesh: false,
        has_hfield: false,
        has_box_terrain: false,
        has_sphere_sphere: false,
        has_sphere_capsule: false,
        has_capsule_capsule: false,
        has_ellipsoid_pair: false,
        has_convex_pair: false,
        has_elliptic_cone: model.options.cone == 1,
        has_noslip: model.options.noslip_iterations > 0,
        has_equality: !model.equalities.is_empty(),
        has_tendon: !model.tendons.is_empty(),
        has_muscle: model
            .actuators
            .iter()
            .any(|a| a.gaintype == 2 || a.biastype == 2),
    };

    for j in &model.joints {
        match j.kind {
            JointType::Free => f.has_free = true,
            JointType::Ball => f.has_ball = true,
            JointType::Slide => f.has_slide = true,
            JointType::Hinge => f.has_hinge = true,
        }
    }

    let mut pair_kinds = BTreeSet::new();
    for p in &model.pairs {
        let mut k1 = model.geoms[p.geom1].kind as u8;
        let mut k2 = model.geoms[p.geom2].kind as u8;
        if k1 > k2 {
            std::mem::swap(&mut k1, &mut k2);
        }
        pair_kinds.insert((k1, k2));
    }
    let has = |a: GeomType, b: GeomType| {
        let (x, y) = if (a as u8) <= (b as u8) {
            (a as u8, b as u8)
        } else {
            (b as u8, a as u8)
        };
        pair_kinds.contains(&(x, y))
    };
    f.has_plane_sphere = has(GeomType::Plane, GeomType::Sphere);
    f.has_plane_capsule = has(GeomType::Plane, GeomType::Capsule);
    f.has_plane_box = has(GeomType::Plane, GeomType::Box);
    f.has_plane_cylinder = has(GeomType::Plane, GeomType::Cylinder);
    f.has_plane_ellipsoid = has(GeomType::Plane, GeomType::Ellipsoid);
    f.has_plane_mesh = has(GeomType::Plane, GeomType::Mesh);
    f.has_sphere_sphere = has(GeomType::Sphere, GeomType::Sphere);
    f.has_sphere_capsule = has(GeomType::Sphere, GeomType::Capsule);
    f.has_capsule_capsule = has(GeomType::Capsule, GeomType::Capsule);
    f.has_hfield = model.pairs.iter().any(|p| {
        model.geoms[p.geom1].kind == GeomType::Hfield
            || model.geoms[p.geom2].kind == GeomType::Hfield
    });
    f.has_box_terrain = model.pairs.iter().any(|p| {
        model.geoms[p.geom1].kind == GeomType::BoxTerrain
            || model.geoms[p.geom2].kind == GeomType::BoxTerrain
    });
    f.has_ellipsoid_pair = model.pairs.iter().any(|p| {
        model.geoms[p.geom1].kind == GeomType::Ellipsoid
            || model.geoms[p.geom2].kind == GeomType::Ellipsoid
    });
    f.has_convex_pair = model.pairs.iter().any(|p| {
        model.geoms[p.geom1].kind == GeomType::Mesh || model.geoms[p.geom2].kind == GeomType::Mesh
    });
    f
}
