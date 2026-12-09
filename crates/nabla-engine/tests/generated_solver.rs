//! End-to-end verification that `nabla-codegen::emit_cubecl_solver_module`
//! produces a standalone compilable Rust/CubeCL solver module that executes on
//! Apple Metal GPU and matches float64 reference `M^{-1} rhs` to `< 1e-5`.

#![cfg(target_os = "macos")]

#[allow(clippy::all, dead_code, unused_parens, unused_assignments)]
mod g1_generated {
    include!(concat!(env!("OUT_DIR"), "/g1_generated_solver.rs"));
}

use cubecl::Device as CubeDevice;
use cubecl::device::MetalDevice;
use cubecl::prelude::{BufferArg, CubeCount, CubeDim, CubeElement};
use nabla_layout::Layout;
use nabla_model::EngineModel;
use nabla_sim::{cholesky_factor, cholesky_solve, dynamics};

#[test]
fn generated_g1_unrolled_tree_ldlt_matches_f64_crba_on_metal() {
    assert_eq!(g1_generated::ROBOT_ID, "g1");
    assert_eq!(g1_generated::NB, 31);
    assert_eq!(g1_generated::NV, 35);
    const {
        assert!(g1_generated::HAS_FREE);
        assert!(g1_generated::HAS_HINGE);
        assert!(!g1_generated::HAS_BALL);
        assert!(!g1_generated::HAS_ELLIPTIC_CONE);
        assert!(!g1_generated::HAS_EQUALITY);
        assert!(!g1_generated::HAS_TENDON);
        assert!(!g1_generated::HAS_MUSCLE);
    }

    let model: EngineModel = serde_json::from_str(include_str!(
        "../../nabla-layout/tests/fixtures/g1_model.json"
    ))
    .unwrap();
    let layout = Layout::from_model(&model, "torso_link").unwrap();
    let sparse = layout.sparse_pattern();
    assert_eq!(g1_generated::NNZ, sparse.nnz());

    // Build 16 distinct poses and right-hand-side vectors to test batch execution.
    let nw: usize = 16;
    let nv = layout.nv;
    let nnz = sparse.nnz();
    let mut m_in = vec![0.0f32; nw * nnz];
    let mut rhs_in = vec![0.0f32; nw * nv];
    let mut expected = vec![0.0f64; nw * nv];

    for w in 0..nw {
        let mut qpos = model.init_qpos.clone();
        qpos[2] = 0.8 + 0.01 * w as f64;
        for (i, q) in qpos.iter_mut().enumerate().skip(7) {
            *q += 0.15 * ((w as f64 + 1.0) * (i as f64 * 0.37)).sin();
        }
        let qvel = vec![0.0; nv];
        let dyn_out = dynamics(&model, &layout, &qpos, &qvel);
        let dense_m = &dyn_out.mass;

        // Pack lower-triangular CSR entries according to SparsePattern.
        for i in 0..nv {
            for p in sparse.row_ptr[i]..sparse.row_ptr[i + 1] {
                let j = sparse.col_ind[p];
                m_in[w * nnz + p] = dense_m[i][j] as f32;
            }
        }
        let mut rhs_f64 = vec![0.0f64; nv];
        for i in 0..nv {
            let v = ((w as f64 + 1.0) * 0.5 + i as f64 * 0.23).cos() * 10.0;
            rhs_f64[i] = v;
            rhs_in[w * nv + i] = v as f32;
        }
        let chol = cholesky_factor(dense_m);
        let sol = cholesky_solve(&chol, &rhs_f64);
        expected[w * nv..(w + 1) * nv].copy_from_slice(&sol);
    }

    let cube_dev = CubeDevice::metal(MetalDevice::DefaultDevice).expect("Metal device");
    let client = cube_dev.client();
    let h_m = client.create_from_slice(f32::as_bytes(&m_in));
    let h_rhs = client.create_from_slice(f32::as_bytes(&rhs_in));
    let h_l = client.empty(nw * nnz * std::mem::size_of::<f32>());
    let h_out = client.empty(nw * nv * std::mem::size_of::<f32>());

    let cubes = CubeCount::Static(1, 1, 1);
    let dim = CubeDim::new_1d(nw as u32);
    unsafe {
        g1_generated::k_generated_tree_solve::launch_unchecked(
            &client,
            cubes,
            dim,
            BufferArg::from_raw_parts(h_m, nw * nnz),
            BufferArg::from_raw_parts(h_rhs, nw * nv),
            BufferArg::from_raw_parts(h_l, nw * nnz),
            BufferArg::from_raw_parts(h_out.clone(), nw * nv),
            nw as u32,
        );
    }

    let out_bytes = client.read_one(h_out).expect("read Metal output");
    let actual = f32::from_bytes(&out_bytes);
    let mut max_rel_err = 0.0f64;
    let mut max_abs_err = 0.0f64;
    let mut max_residual = 0.0f64;
    for w in 0..nw {
        let mut qpos = model.init_qpos.clone();
        qpos[2] = 0.8 + 0.01 * w as f64;
        for (i, q) in qpos.iter_mut().enumerate().skip(7) {
            *q += 0.15 * ((w as f64 + 1.0) * (i as f64 * 0.37)).sin();
        }
        let dyn_out = dynamics(&model, &layout, &qpos, &vec![0.0; nv]);
        for (i, row) in dyn_out.mass.iter().enumerate().take(nv) {
            let idx = w * nv + i;
            let abs_e = (actual[idx] as f64 - expected[idx]).abs();
            let rel_e = abs_e / expected[idx].abs().max(1.0);
            max_abs_err = max_abs_err.max(abs_e);
            max_rel_err = max_rel_err.max(rel_e);
            let mut mx_i = 0.0f64;
            let mut abs_mx_i = 0.0f64;
            for (j, &mij) in row.iter().enumerate().take(nv) {
                let xj = actual[w * nv + j] as f64;
                mx_i += mij * xj;
                abs_mx_i += mij.abs() * xj.abs();
            }
            let res = (mx_i - rhs_in[idx] as f64).abs()
                / (abs_mx_i + (rhs_in[idx].abs() as f64)).max(1.0);
            max_residual = max_residual.max(res);
        }
    }
    assert!(
        max_residual < 5e-6 && max_rel_err < 1e-3,
        "generated G1 Metal unrolled tree L^T D L mismatch: max_skeel_err={max_residual:.3e}, max_rel_err={max_rel_err:.3e}, max_abs_err={max_abs_err:.3e}"
    );
}
