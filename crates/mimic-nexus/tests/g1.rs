#![cfg(feature = "metal")]

use anyhow::Result;
use khal::backend::GpuBackend;
use mimic_nexus::{
    env::{Env, Randomization},
    motion::{self, DT, Frame, JOINTS},
};
use std::path::Path;

#[test]
#[ignore = "requires prepared G1 model and Metal device"]
fn batched_generalized_states_match_reference_resets() -> Result<()> {
    pollster::block_on(async {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let csv = root.join("data/walk1_subject1.csv");
        let frames = motion::load(&csv)?;
        let input = std::fs::read_to_string(csv)?.lines().count();
        assert_eq!(frames.len(), 1 + (input - 1) * 5 / 3);
        for mode in [Randomization::Evaluation, Randomization::Training(10)] {
            let randomized = matches!(mode, Randomization::Training(_));
            let mut env = Env::new(
                &root.join(
                    "upstream/mjlab_research/src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml",
                ),
                GpuBackend::Metal(khal::backend::Metal::new()?),
                2,
                mode,
            )
            .await?;
            assert_eq!(env.contexts()[0] != env.contexts()[1], randomized);
            assert_eq!(env.contexts()[0].len(), 33);
            let mut f = Frame {
                xyz: [0., 0., 2.],
                xyzw: [0., 0., 0., 1.],
                q: [0.; JOINTS],
                dq: [0.; JOINTS],
                linear: [0.4, 0., 0.],
                angular: [0., 0., 0.],
            };
            f.q.copy_from_slice(&env.offset);
            let b = Frame {
                xyz: [1., 2., 2.],
                ..f.clone()
            };
            let reset = env.reset_batch(&[(1, b.clone()), (0, f.clone())]).await?;
            for (actual, expected) in reset.iter().zip([b.full_state(), f.full_state()]) {
                for (v, e) in actual.iter().zip(expected) {
                    assert!((v - e).abs() < 1e-5, "reset {v} vs {e}");
                }
            }
            let actions = vec![env.offset.clone(); 2];
            let next = env.step(&actions).await?;
            for (s, frame) in next.iter().zip([&f, &b]) {
                assert_eq!(s.len(), 71);
                assert!(
                    (s[0] - frame.xyz[0] - 0.4 * DT).abs() < 0.005,
                    "x displacement {}",
                    s[0] - frame.xyz[0]
                );
                assert!((s[1] - frame.xyz[1]).abs() < 0.005);
                assert!((s[2] - frame.xyz[2]).abs() < 0.015);
                assert!((s[36] - 0.4).abs() < 0.15, "root velocity {}", s[36]);
                assert!(
                    (s[38] + 9.81 * DT).abs() < 0.02,
                    "vertical velocity {}",
                    s[38]
                );
            }
            let mut moving = frames[200].clone();
            moving.xyz[2] += 0.7;
            let measured = env.reset_batch(&[(1, moving.clone())]).await?;
            let reference = moving.full_state();
            for j in (0..3).chain(7..71) {
                assert!(
                    (measured[0][j] - reference[j]).abs() < 1e-4,
                    "reset channel {j}: {} != {}",
                    measured[0][j],
                    reference[j]
                );
            }
            let dp: f32 = measured[0][3..7]
                .iter()
                .zip(&reference[3..7])
                .map(|(a, b)| a * b)
                .sum();
            assert!((dp.abs() - 1.).abs() < 1e-5);
            f.xyz[2] = 1.05;
            f.linear = [0., 0., -1.];
            env.reset_batch(&[(0, f.clone()), (1, f.clone())]).await?;
            let mut caught = [false; 2];
            for tick in 0..45 {
                for (i, state) in env.step(&actions).await?.iter().enumerate() {
                    assert!(
                        (0.03..1.2).contains(&state[2]),
                        "drop {tick} env {i} root {} (v={})",
                        state[2],
                        state[38]
                    );
                    assert!(
                        state[..3].iter().all(|x| x.abs() < 2.),
                        "unbounded root on impact"
                    );
                    caught[i] |= tick > 3 && state[38] > -0.45;
                }
            }
            assert_eq!(caught, [true, true], "floor failed to arrest the free fall");
        }
        Ok(())
    })
}
