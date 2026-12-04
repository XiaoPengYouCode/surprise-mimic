#[path = "../codegen/cholesky.rs"]
mod cholesky;
#[path = "../codegen/topology.rs"]
mod topology;

use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use topology::Topology;

#[test]
fn entire_g1_shader_matches_the_upstream_release() {
    let shader = include_bytes!(concat!(env!("OUT_DIR"), "/g1.metal"));
    assert_eq!(
        format!("{:x}", Sha256::digest(shader)),
        "9345288865574ae504ae215ec426b42883cf733d136516553fa77ac8570e5a3b"
    );
}

#[test]
fn generated_tables_and_elimination_schedule_follow_a_branched_free_joint() {
    let tree = Topology::new(&[0, 0, 1, 2, 1]).unwrap();
    let mut out = Vec::new();
    tree.body_tables(&mut out).unwrap();
    tree.hinge_ancestors(&mut out).unwrap();
    tree.contact_masks(&mut out).unwrap();
    tree.cholesky().unwrap().write(&mut out).unwrap();
    let source = String::from_utf8(out).unwrap();
    assert!(source.contains("c_nanc[5] = {0, 0, 0, 1, 0}"));
    assert!(source.contains("c_ancmask[5] = {0u, 2u, 6u, 14u, 18u}"));
    assert!(source.contains("c_dofbody[9] = {1, 1, 1, 1, 1, 1, 2, 3, 4}"));
    assert!(source.contains("a0[8] = (0x0000013fu & bit)"));
    assert!(!source.contains("float a1["));
    let pivots: Vec<_> = source
        .lines()
        .filter_map(|s| {
            s.trim()
                .strip_prefix("const float x = fmaxf(__shfl_sync(0xffffffffu, a0[")
        })
        .map(|s| s.split_once(']').unwrap().0.parse::<usize>().unwrap())
        .collect();
    assert_eq!(pivots, [7, 8, 6, 5, 4, 3, 2, 1, 0]);
}

#[test]
fn every_supported_contact_column_pair_is_assigned_exactly_once() {
    for width in 1..=32 {
        let mut out = Vec::new();
        topology::contact_hessian(&mut out, width).unwrap();
        let source = String::from_utf8(out).unwrap();
        let packed = source
            .split_once('{')
            .unwrap()
            .1
            .strip_suffix("};\n")
            .unwrap();
        let words: Vec<_> = packed
            .split(", ")
            .map(|s| s.parse::<usize>().unwrap())
            .collect();
        assert_eq!(words.len() % 96, 0);
        let mut assigned = BTreeSet::new();
        for word in words {
            let (row, column, threshold) = (word & 255, (word >> 8) & 255, word >> 16);
            if threshold != 255 {
                assert_eq!(row, threshold);
                assert!(column <= row && row < width);
                assert!(assigned.insert((row, column)));
            }
        }
        assert_eq!(assigned.len(), width * (width + 1) / 2);
    }
}

#[test]
fn rejects_topologies_outside_the_g1_table_layout() {
    assert!(Topology::new(&[0, 0, 0]).is_err());
    assert!(Topology::new(&[0, 0, 3, 1]).is_err());
    assert!(Topology::new(&[0, 0, 1, 1, 1, 1]).is_err());
    let mut chain = vec![0];
    chain.extend(0..16);
    assert!(Topology::new(&chain).is_err());
}
