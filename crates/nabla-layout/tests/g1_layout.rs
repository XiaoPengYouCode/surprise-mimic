use nabla_layout::Layout;
use nabla_model::EngineModel;

fn model_words() -> Vec<u32> {
    let source = include_str!("../../nabla-engine/src/solver_dsl/model.rs");
    let body = source.split("MODEL_WORDS").nth(1).unwrap();
    let body = body.split("];").next().unwrap();
    body.split(|c: char| c == ',' || c.is_whitespace())
        .filter(|token| token.starts_with("0x"))
        .map(|token| u32::from_str_radix(token.trim_start_matches("0x"), 16).unwrap())
        .collect()
}

#[test]
fn g1_layout_topology_matches_the_existing_engine_tables() {
    let model: EngineModel = serde_json::from_str(include_str!("fixtures/g1_model.json")).unwrap();
    let layout = Layout::from_model(&model, "torso_link").unwrap();
    let words = model_words();
    assert_eq!(words.len(), 2889, "unexpected MODEL_WORDS size");

    let parents: Vec<u32> = layout
        .topology
        .parents()
        .iter()
        .map(|&x| x as u32)
        .collect();
    assert_eq!(&words[0..31], parents.as_slice(), "c_parent");

    let depths: Vec<u32> = layout.topology.depths().iter().map(|&x| x as u32).collect();
    assert_eq!(&words[31..62], depths.as_slice(), "c_depth");

    assert_eq!(&words[62..93], layout.qadr.as_slice(), "c_qadr");
    assert_eq!(&words[93..124], layout.dadr.as_slice(), "c_dadr");
    assert_eq!(&words[124..155], layout.nchild.as_slice(), "c_nchild");
    assert_eq!(&words[155..248], layout.child.as_slice(), "c_child");
    assert_eq!(&words[937..968], layout.nanc.as_slice(), "c_nanc");
    assert_eq!(&words[968..1340], layout.anc.as_slice(), "c_anc");

    let masks: Vec<u32> = layout
        .topology
        .ancestor_masks()
        .iter()
        .map(|&mask| mask as u32)
        .collect();
    assert_eq!(&words[2666..2697], masks.as_slice(), "c_ancmask");

    let flat = |values: &[[f32; 3]]| -> Vec<u32> {
        values.iter().flatten().map(|x| x.to_bits()).collect()
    };
    let flat4 = |values: &[[f32; 4]]| -> Vec<u32> {
        values.iter().flatten().map(|x| x.to_bits()).collect()
    };
    let bits = |values: &[f32]| -> Vec<u32> { values.iter().map(|x| x.to_bits()).collect() };

    assert_eq!(&words[248..341], flat(&layout.pos).as_slice(), "c_pos");
    assert_eq!(&words[341..465], flat4(&layout.quat).as_slice(), "c_quat");
    assert_eq!(&words[465..558], flat(&layout.axis).as_slice(), "c_axis");
    assert_eq!(&words[558..651], flat(&layout.ipos).as_slice(), "c_ipos");
    assert_eq!(&words[651..775], flat4(&layout.iquat).as_slice(), "c_iquat");
    assert_eq!(&words[775..806], bits(&layout.mass).as_slice(), "c_mass");
    assert_eq!(&words[806..899], flat(&layout.inert).as_slice(), "c_inert");
    assert_eq!(&words[899..902], bits(&layout.gravity).as_slice(), "c_grav");
    assert_close("c_armature", &words[902..937], &bits(&layout.armature));
    // c_kp / c_kv / c_frclim are recipe values (the existing G1 checkpoint used a
    // different actuator recipe), not model topology. They are covered by the
    // synthetic layout test and by the imported EngineModel itself.
}

fn assert_close(name: &str, actual: &[u32], expected: &[u32]) {
    assert_eq!(actual.len(), expected.len(), "{name} length");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        let (a, e) = (f32::from_bits(a), f32::from_bits(e));
        assert!(
            (a - e).abs() <= 1e-5 * (1.0 + e.abs()),
            "{name}[{i}]: {a} vs {e}"
        );
    }
}
