use nabla_codegen::{
    deduce_feature_flags, emit_cubecl_module, emit_cubecl_solver_module, header, kinematics_table,
};
use nabla_layout::Layout;
use nabla_model::EngineModel;

#[test]
fn g1_header_matches_the_upstream_generator() {
    let model: EngineModel = serde_json::from_str(include_str!(
        "../../nabla-layout/tests/fixtures/g1_model.json"
    ))
    .unwrap();
    let layout = Layout::from_model(&model, "torso_link").unwrap();
    let actual = header(&model, &layout, 1);
    let expected = include_str!("../../nabla-layout/tests/fixtures/g1_header.txt");
    assert_eq!(actual, expected);
    assert_eq!(layout.constant_words().len(), 1785);
}

#[test]
fn g1_cubecl_module_emits_expected_tables_and_constants() {
    let model: EngineModel = serde_json::from_str(include_str!(
        "../../nabla-layout/tests/fixtures/g1_model.json"
    ))
    .unwrap();
    let layout = Layout::from_model(&model, "torso_link").unwrap();
    let table = kinematics_table(&layout);
    // 31 bodies * (5 + 3 child_width + 3 pos + 4 quat + 3 axis + 3 ipos + 1 mass) = 31 * 22 = 682.
    assert_eq!(table.len(), 682);
    let src = emit_cubecl_module(&model, &layout);
    assert!(src.contains("pub const NB: usize = 31;"));
    assert!(src.contains("pub const NQ: usize = 36;"));
    assert!(src.contains("pub const NV: usize = 35;"));
    assert!(src.contains("pub const NU: usize = 29;"));
    assert!(src.contains("pub const TORSO: usize = 16;"));
    assert!(src.contains("pub const CONST_WORDS: &[u32] = &["));
    assert!(src.contains("pub const KINEMATICS_TABLE: &[f32] = &["));
}

#[test]
fn g1_cubecl_solver_module_deduces_flags_and_emits_unrolled_tree_ldlt() {
    let model: EngineModel = serde_json::from_str(include_str!(
        "../../nabla-layout/tests/fixtures/g1_model.json"
    ))
    .unwrap();
    let layout = Layout::from_model(&model, "torso_link").unwrap();
    let flags = deduce_feature_flags(&model);
    assert!(flags.has_free);
    assert!(flags.has_hinge);
    assert!(!flags.has_ball);
    assert!(!flags.has_slide);
    assert!(flags.has_plane_sphere);
    assert!(!flags.has_elliptic_cone);
    assert!(!flags.has_noslip);
    assert!(!flags.has_equality);
    assert!(!flags.has_tendon);
    assert!(!flags.has_muscle);

    let src = emit_cubecl_solver_module(&model, &layout);
    assert!(src.contains("pub const HAS_FREE: bool = true;"));
    assert!(src.contains("pub const HAS_HINGE: bool = true;"));
    assert!(src.contains("pub const HAS_BALL: bool = false;"));
    assert!(src.contains("pub fn tree_ldlt_factor("));
    assert!(src.contains("pub fn tree_ldlt_solve("));
    assert!(src.contains("pub fn tree_sparse_matvec("));
    assert!(src.contains("pub fn k_generated_tree_solve("));
    assert!(src.contains("pub const SP_ROW_PTR: &[usize]"));
}
