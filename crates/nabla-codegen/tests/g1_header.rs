use nabla_codegen::header;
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
