//! Per-model CubeCL solver code generation (`forest_engine/source.py` Rust port).
//!
//! Emits an auditable, standalone, compilable Rust/CubeCL module specialized to
//! an exact [`EngineModel`] and [`Layout`]:
//! - Compile-time dimensions, hashes, `CONST_WORDS`, and `KINEMATICS_TABLE`;
//! - Static feature-gate constants derived from the model's actual joint types,
//!   contact pair geom-type combinations, friction cone, equality constraints,
//!   tendons, and muscle actuators (dead-code elimination for unused primitives);
//! - Straight-line unrolled tree-sparse `L^T D L` Cholesky factorization
//!   (`tree_ldlt_factor`), triangular solve (`tree_ldlt_solve`), and symmetric
//!   matvec (`tree_sparse_matvec`) generated directly from
//!   `surprise_layout::SparsePattern` with literal CSR indices and zero fill-in;
//! - A compilable `#[cube(launch_unchecked)]` batch kernel (`k_tree_ldlt_solve`)
//!   that executes the generated unrolled tree solver directly on Apple Metal.

use std::collections::BTreeSet;
use std::fmt::Write as _;

use surprise_layout::{Layout, SparsePattern, model_hash};
use surprise_model::{EngineModel, GeomType, JointType};

use crate::cubecl::kinematics_table;

/// Feature flags statically deduced from an [`EngineModel`] for dead-code
/// elimination in generated CubeCL kernels.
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

/// Emit unrolled straight-line `#[cube]` tree-sparse `L^T D L` factorization,
/// triangular solve, and symmetric matvec functions for `sparse`.
fn emit_unrolled_tree_cholesky(out: &mut String, sparse: &SparsePattern) {
    let nv = sparse.nv;
    let nnz = sparse.nnz();

    // Helper for contiguous ancestor-prefix elimination (zero CSR table reads).
    let _ = writeln!(
        out,
        "#[cube]\n\
         fn sub_scaled_prefix(l: &mut [f32], dst: usize, src: usize, scale: f32, #[comptime] len: usize) {{\n\
             let mut t = 0usize;\n\
             while t < len {{\n\
                 l[dst + t] = l[dst + t] - l[src + t] * scale;\n\
                 t += 1;\n\
             }}\n\
         }}\n"
    );

    // 1. Specialized leaves-first tree L^T D L factorization (zero fill-in, literal CSR offsets).
    let _ = writeln!(
        out,
        "/// Specialized leaves-first tree `L^T D L` factorization ({nv} DOFs, {nnz} nonzeros, zero fill-in).\n\
         #[cube]\n\
         #[allow(unused_variables, unused_mut)]\n\
         pub fn tree_ldlt_factor(l: &mut [f32], at: usize) {{"
    );
    for i in (0..nv).rev() {
        let rs = sparse.row_ptr[i];
        let diag = sparse.row_ptr[i + 1] - 1;
        let _ = writeln!(
            out,
            "    let raw_d_{i} = l[at + {diag}usize];\n\
             let d_{i} = if raw_d_{i} > 1e-12f32 {{ raw_d_{i} }} else {{ 1e-12f32 }};\n\
             l[at + {diag}usize] = d_{i};\n\
             let inv_{i} = 1.0f32 / d_{i};"
        );
        for p in rs..diag {
            let j = sparse.col_ind[p];
            let js = sparse.row_ptr[j];
            let len_j = sparse.row_ptr[j + 1] - js;
            let _ = writeln!(
                out,
                "    let s_{i}_{j} = l[at + {p}usize] * inv_{i};\n\
                 sub_scaled_prefix(l, at + {js}usize, at + {rs}usize, s_{i}_{j}, {len_j}usize);"
            );
        }
        for (p, &j) in sparse.col_ind.iter().enumerate().take(diag).skip(rs) {
            let _ = writeln!(out, "    l[at + {p}usize] = s_{i}_{j};");
        }
    }
    let _ = writeln!(out, "}}\n");

    // 2. Straight-line O(nnz) L^T D L triangular solve.
    let _ = writeln!(
        out,
        "/// Unrolled `O(nnz)` tree `L^T D L x = rhs` solve ({nv} DOFs, {nnz} nonzeros).\n\
         #[cube]\n\
         #[allow(unused_variables, unused_mut)]\n\
         pub fn tree_ldlt_solve(l: &mut [f32], l_at: usize, rhs: &[f32], r_at: usize, out: &mut [f32], o_at: usize) {{"
    );
    for i in 0..nv {
        let _ = writeln!(out, "    out[o_at + {i}usize] = rhs[r_at + {i}usize];");
    }
    // Pass 1: L^T y = rhs (leaves first).
    for i in (0..nv).rev() {
        let rs = sparse.row_ptr[i];
        let diag = sparse.row_ptr[i + 1] - 1;
        if rs < diag {
            let _ = writeln!(out, "    let lt_{i} = out[o_at + {i}usize];");
            for (p, &j) in sparse.col_ind.iter().enumerate().take(diag).skip(rs) {
                let _ = writeln!(
                    out,
                    "    out[o_at + {j}usize] = out[o_at + {j}usize] - l[l_at + {p}usize] * lt_{i};"
                );
            }
        }
    }
    // Pass 2: D z = y.
    for i in 0..nv {
        let diag = sparse.row_ptr[i + 1] - 1;
        let _ = writeln!(
            out,
            "    out[o_at + {i}usize] = out[o_at + {i}usize] / l[l_at + {diag}usize];"
        );
    }
    // Pass 3: L x = z (roots first).
    for i in 0..nv {
        let rs = sparse.row_ptr[i];
        let diag = sparse.row_ptr[i + 1] - 1;
        if rs < diag {
            let _ = writeln!(out, "    let mut x_{i} = out[o_at + {i}usize];");
            for (p, &j) in sparse.col_ind.iter().enumerate().take(diag).skip(rs) {
                let _ = writeln!(
                    out,
                    "    x_{i} = x_{i} - l[l_at + {p}usize] * out[o_at + {j}usize];"
                );
            }
            let _ = writeln!(out, "    out[o_at + {i}usize] = x_{i};");
        }
    }
    let _ = writeln!(out, "}}\n");

    // 3. Straight-line symmetric sparse matvec y = M * x.
    let _ = writeln!(
        out,
        "/// Unrolled symmetric tree-sparse matrix-vector product `y = M_sp * x`.\n\
         #[cube]\n\
         #[allow(unused_variables, unused_mut)]\n\
         pub fn tree_sparse_matvec(m: &[f32], m_at: usize, x: &[f32], x_at: usize, y: &mut [f32], y_at: usize) {{"
    );
    for i in 0..nv {
        let rs = sparse.row_ptr[i];
        let re = sparse.row_ptr[i + 1];
        let _ = writeln!(out, "    let mut y_{i} = 0.0f32;");
        for (p, &j) in sparse.col_ind.iter().enumerate().take(re).skip(rs) {
            let _ = writeln!(
                out,
                "    y_{i} = y_{i} + m[m_at + {p}usize] * x[x_at + {j}usize];"
            );
        }
        for &child in &sparse.descendants[i] {
            if let Some(p) = sparse.index_of(child, i) {
                let _ = writeln!(
                    out,
                    "    y_{i} = y_{i} + m[m_at + {p}usize] * x[x_at + {child}usize];"
                );
            }
        }
        let _ = writeln!(out, "    y[y_at + {i}usize] = y_{i};");
    }
    let _ = writeln!(out, "}}\n");

    // 4. Compilable CubeCL launchable batch kernel executing generated unrolled tree factor+solve.
    let _ = writeln!(
        out,
        "/// Batch GPU kernel invoking the generated unrolled tree `L^T D L` factor & solve.\n\
         #[cube(launch_unchecked)]\n\
         pub fn k_generated_tree_solve(\n\
             m_in: &[f32],\n\
             rhs: &[f32],\n\
             l_buf: &mut [f32],\n\
             out: &mut [f32],\n\
             nw: u32,\n\
         ) {{\n\
             let w = ABSOLUTE_POS_X as usize;\n\
             if w >= (nw as usize) {{\n\
                 terminate!();\n\
             }}\n\
             let l_at = w * NNZ;\n\
             let v_at = w * NV;\n\
             let mut p = 0usize;\n\
             while p < NNZ {{\n\
                 l_buf[l_at + p] = m_in[l_at + p];\n\
                 p += 1;\n\
             }}\n\
             tree_ldlt_factor(l_buf, l_at);\n\
             tree_ldlt_solve(l_buf, l_at, rhs, v_at, out, v_at);\n\
         }}\n"
    );
}

/// Emit a complete, standalone, compilable per-model Rust/CubeCL solver module.
///
/// The emitted source can be written to a `.rs` file and compiled directly into
/// any crate depending on `cubecl` (e.g. via `include!` or `build.rs`), giving
/// a 100% auditable, diffable specialized solver matching upstream
/// `forest_engine/source.py`.
pub fn emit_cubecl_solver_module(model: &EngineModel, layout: &Layout) -> String {
    let nb = layout.topology.body_count();
    let nq = layout.nq;
    let nv = layout.nv;
    let nu = layout.nu;
    let ngeom = model.geoms.len();
    let npair = layout.pairs.len();
    let maxcon = layout.buffers.maxcon;
    let max_depth = layout.max_depth;
    let child_width = layout.topology.child_width();
    let anc_width = layout.topology.ancestor_width();
    let torso = layout.torso;
    let substeps = model.substeps_per_control_step;
    let mhash = model_hash(model);
    let lhash = layout.layout_hash();
    let flags = deduce_feature_flags(model);
    let sparse = layout.sparse_pattern();
    let const_words = layout.constant_words();
    let kin_table = kinematics_table(layout);

    let mut out = String::with_capacity(32 * 1024);
    let _ = writeln!(
        out,
        "// Auto-generated per-model CubeCL solver module by `surprise-codegen`.\n\
         // Robot:       {}\n\
         // Model hash:  {mhash}\n\
         // Layout hash: {lhash}\n\
         use cubecl::prelude::*;\n",
        model.robot
    );

    let _ = writeln!(out, "pub const ROBOT_ID: &str = {:?};", model.robot);
    let _ = writeln!(out, "pub const MODEL_HASH: &str = {mhash:?};");
    let _ = writeln!(out, "pub const LAYOUT_HASH: &str = {lhash:?};");
    let _ = writeln!(out, "pub const NB: usize = {nb};");
    let _ = writeln!(out, "pub const NQ: usize = {nq};");
    let _ = writeln!(out, "pub const NV: usize = {nv};");
    let _ = writeln!(out, "pub const NU: usize = {nu};");
    let _ = writeln!(out, "pub const NGEOM: usize = {ngeom};");
    let _ = writeln!(out, "pub const NPAIR: usize = {npair};");
    let _ = writeln!(out, "pub const MAXCON: usize = {maxcon};");
    let _ = writeln!(out, "pub const MAX_DEPTH: usize = {max_depth};");
    let _ = writeln!(out, "pub const CHILD_WIDTH: usize = {child_width};");
    let _ = writeln!(out, "pub const ANC_WIDTH: usize = {anc_width};");
    let _ = writeln!(out, "pub const TORSO: usize = {torso};");
    let _ = writeln!(out, "pub const SUBSTEPS: usize = {substeps};");
    let _ = writeln!(out, "pub const NNZ: usize = {};\n", sparse.nnz());

    // Static feature specialization flags (dead-code elimination for unused primitives).
    let _ = writeln!(out, "pub const HAS_FREE: bool = {};", flags.has_free);
    let _ = writeln!(out, "pub const HAS_BALL: bool = {};", flags.has_ball);
    let _ = writeln!(out, "pub const HAS_SLIDE: bool = {};", flags.has_slide);
    let _ = writeln!(out, "pub const HAS_HINGE: bool = {};", flags.has_hinge);
    let _ = writeln!(
        out,
        "pub const HAS_PLANE_SPHERE: bool = {};",
        flags.has_plane_sphere
    );
    let _ = writeln!(
        out,
        "pub const HAS_PLANE_CAPSULE: bool = {};",
        flags.has_plane_capsule
    );
    let _ = writeln!(
        out,
        "pub const HAS_PLANE_BOX: bool = {};",
        flags.has_plane_box
    );
    let _ = writeln!(
        out,
        "pub const HAS_PLANE_CYLINDER: bool = {};",
        flags.has_plane_cylinder
    );
    let _ = writeln!(
        out,
        "pub const HAS_PLANE_ELLIPSOID: bool = {};",
        flags.has_plane_ellipsoid
    );
    let _ = writeln!(
        out,
        "pub const HAS_PLANE_MESH: bool = {};",
        flags.has_plane_mesh
    );
    let _ = writeln!(out, "pub const HAS_HFIELD: bool = {};", flags.has_hfield);
    let _ = writeln!(
        out,
        "pub const HAS_BOX_TERRAIN: bool = {};",
        flags.has_box_terrain
    );
    let _ = writeln!(
        out,
        "pub const HAS_SPHERE_SPHERE: bool = {};",
        flags.has_sphere_sphere
    );
    let _ = writeln!(
        out,
        "pub const HAS_SPHERE_CAPSULE: bool = {};",
        flags.has_sphere_capsule
    );
    let _ = writeln!(
        out,
        "pub const HAS_CAPSULE_CAPSULE: bool = {};",
        flags.has_capsule_capsule
    );
    let _ = writeln!(
        out,
        "pub const HAS_ELLIPSOID_PAIR: bool = {};",
        flags.has_ellipsoid_pair
    );
    let _ = writeln!(
        out,
        "pub const HAS_CONVEX_PAIR: bool = {};",
        flags.has_convex_pair
    );
    let _ = writeln!(
        out,
        "pub const HAS_ELLIPTIC_CONE: bool = {};",
        flags.has_elliptic_cone
    );
    let _ = writeln!(out, "pub const HAS_NOSLIP: bool = {};", flags.has_noslip);
    let _ = writeln!(
        out,
        "pub const HAS_EQUALITY: bool = {};",
        flags.has_equality
    );
    let _ = writeln!(out, "pub const HAS_TENDON: bool = {};", flags.has_tendon);
    let _ = writeln!(out, "pub const HAS_MUSCLE: bool = {};\n", flags.has_muscle);

    // CSR sparsity tables.
    let _ = writeln!(
        out,
        "pub const SP_ROW_PTR: &[usize] = &{:?};",
        sparse.row_ptr
    );
    let _ = writeln!(
        out,
        "pub const SP_COL_IND: &[usize] = &{:?};\n",
        sparse.col_ind
    );

    // Emit unrolled tree Cholesky & matvec CubeCL kernels.
    emit_unrolled_tree_cholesky(&mut out, &sparse);

    // Emit packed CONST_WORDS and KINEMATICS_TABLE.
    let _ = writeln!(out, "pub const CONST_WORDS: &[u32] = &[");
    for chunk in const_words.chunks(8) {
        let _ = write!(out, "    ");
        for (i, w) in chunk.iter().enumerate() {
            if i > 0 {
                let _ = write!(out, " ");
            }
            let _ = write!(out, "0x{w:08x},");
        }
        let _ = writeln!(out);
    }
    let _ = writeln!(out, "];\n");

    let _ = writeln!(out, "pub const KINEMATICS_TABLE: &[f32] = &[");
    for chunk in kin_table.chunks(8) {
        let _ = write!(out, "    ");
        for (i, v) in chunk.iter().enumerate() {
            if i > 0 {
                let _ = write!(out, " ");
            }
            let _ = write!(out, "{v:?}f32,");
        }
        let _ = writeln!(out);
    }
    let _ = writeln!(out, "];");
    out
}
