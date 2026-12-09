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

    // Verify all 30 CONST_LAYOUT fields in `layout.constant_words()` (total 1785 words for G1).
    let cw = layout.constant_words();
    assert_eq!(cw.len(), 1785, "G1 CONST_LAYOUT word count");

    // Walk exact field offsets through the forest-only tail of CONST_LAYOUT.
    let nb = model.nbody();
    let nv = model.nv();
    let nch = layout.topology.child_width();
    let nanc_w = layout.topology.ancestor_width();
    let mut off = 0;
    let take = |off: &mut usize, len: usize| -> std::ops::Range<usize> {
        let start = *off;
        *off += len;
        start..*off
    };

    assert_eq!(&cw[take(&mut off, nb)], &words[0..31], "c_parent");
    assert_eq!(&cw[take(&mut off, nb)], &words[31..62], "c_depth");
    assert_eq!(&cw[take(&mut off, nb)], &words[62..93], "c_qadr");
    assert_eq!(&cw[take(&mut off, nb)], &words[93..124], "c_dadr");
    assert_eq!(&cw[take(&mut off, nb)], &words[124..155], "c_nchild");
    assert_eq!(&cw[take(&mut off, nb * nch)], &words[155..248], "c_child");
    assert_eq!(&cw[take(&mut off, nb * 3)], &words[248..341], "c_pos");
    assert_eq!(&cw[take(&mut off, nb * 4)], &words[341..465], "c_quat");
    assert_eq!(&cw[take(&mut off, nb * 3)], &words[465..558], "c_axis");
    assert_eq!(&cw[take(&mut off, nb * 3)], &words[558..651], "c_ipos");
    assert_eq!(&cw[take(&mut off, nb * 4)], &words[651..775], "c_iquat");
    assert_eq!(&cw[take(&mut off, nb)], &words[775..806], "c_mass");
    assert_eq!(&cw[take(&mut off, nb * 3)], &words[806..899], "c_inert");
    assert_eq!(&cw[take(&mut off, 3)], &words[899..902], "c_grav");
    assert_close("c_armature_cw", &cw[take(&mut off, nv)], &words[902..937]);
    assert_eq!(&cw[take(&mut off, nb)], &words[937..968], "c_nanc");
    assert_eq!(&cw[take(&mut off, nb * nanc_w)], &words[968..1340], "c_anc");

    let c_kp = &cw[take(&mut off, nv)];
    let c_kv = &cw[take(&mut off, nv)];
    let c_frclim = &cw[take(&mut off, nv)];
    let c_misc = &cw[take(&mut off, 2)];
    let c_jtype = &cw[take(&mut off, nb)];
    let c_root = &cw[take(&mut off, nb)];
    let c_kq = &cw[take(&mut off, nv)];
    let c_afrc = &cw[take(&mut off, nv)];
    let c_act = &cw[take(&mut off, nv)];
    let c_ctrlr = &cw[take(&mut off, nv * 2)];
    let c_dqadr = &cw[take(&mut off, nv)];
    let c_damp = &cw[take(&mut off, nv)];
    let c_gcomp = &cw[take(&mut off, nb)];
    assert_eq!(off, cw.len());

    // Golden invariants on the forest-engine tail fields for G1:
    assert_eq!(f32::from_bits(c_misc[0]), 0.004);
    assert_eq!(f32::from_bits(c_misc[1]), 16.0); // torso_link is body 16
    assert_eq!(c_jtype[0], 0);
    assert_eq!(c_jtype[1], 0); // free root
    assert!(c_jtype[2..].iter().all(|&t| t == 1)); // all 29 children are hinges
    assert_eq!(c_root[0], 0);
    assert!(c_root[1..].iter().all(|&r| r == 1)); // all bodies under root 1
    // Free DOFs 0..6 are unactuated (-1); actuated hinge DOFs 6..35 map to 0..29.
    assert!(c_act[0..6].iter().all(|&a| a == (-1i32) as u32));
    for dof in 6..35 {
        assert_eq!(c_act[dof], (dof - 6) as u32, "c_act[{dof}]");
        assert_eq!(c_dqadr[dof], (dof + 1) as u32, "c_dqadr[{dof}]");
        assert!(f32::from_bits(c_kp[dof]) > 0.0, "c_kp[{dof}]");
        assert!(f32::from_bits(c_kq[dof]) > 0.0, "c_kq[{dof}]");
        assert!(f32::from_bits(c_kv[dof]) >= 0.0, "c_kv[{dof}]");
        assert!(f32::from_bits(c_afrc[dof]) > 0.0, "c_afrc[{dof}]");
        assert!(f32::from_bits(c_frclim[dof]) > 0.0, "c_frclim[{dof}]");
        assert!(f32::from_bits(c_ctrlr[dof * 2]) <= f32::from_bits(c_ctrlr[dof * 2 + 1]));
        assert!(f32::from_bits(c_damp[dof]) >= 0.0);
    }
    assert!(c_gcomp.iter().all(|&w| f32::from_bits(w) == 0.0));

    // Verify sparse pattern and contact pair layout on G1.
    let sparse = layout.sparse_pattern();
    assert_eq!(sparse.nv, 35);
    assert_eq!(sparse.ntree, 1);
    assert_eq!(layout.pairs.len(), model.npair());
    assert!(layout.pairs.iter().all(|p| !p.dof_support.is_empty()));
    assert_eq!(
        layout.layout_hash(),
        Layout::from_model(&model, "torso_link")
            .unwrap()
            .layout_hash()
    );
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
