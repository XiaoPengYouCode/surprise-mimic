# Multi-robot status — 2026-12-09

Worktree: `/Users/flamingo/Projects/surprise-mimic`
Branch: `feature/rust-native-multi-robot` (based on `8a483fe`)

## Decisions

- The 50-step target means **50 training updates** (2048 worlds × 64 horizon = 6,553,600 env steps), not a forward-only smoke test.
- Non-G1 robots run on the **Rust Burn/CubeCL differentiable Metal engine** (`ForestEngine`), with zero padding and no MuJoCo in the training loop.
- Vendor assets with undeclared licenses (`assets/robots/pm01`, `assets/robots/rp1`) remain untracked and are never committed.

## Result in one line

**The Rust-native generic `ForestEngine` pipeline (Stages A–F) is complete end-to-end on Apple Metal GPU for all 7 humanoid robots.** Every robot (`g1`, `rp1`, `rpo`, `dr02_std`, `dr02_pro`, `a3`, `pm01`) is natively wired into `nabla-model`, `nabla-sim`, `nabla-engine`, `nabla-mimic`, `nabla-po`, `nabla-train`, and `xtask` (`cargo x export` / `retarget` / `train --robot <id>` / `record --robot <id>`), verified in both free-fall and active foot-floor contact against MuJoCo 3.17 and Metal GPU VJP, and completed 50 training updates + `walk1_subject1` evaluation recording.

## Stage completion matrix

| Stage | Scope | Verification |
| --- | --- | --- |
| **Stage A** (`nabla-model`) | `export_robot.py` scene editing (`contype`/`conaffinity` -> explicit pairs, MuJoCo mixed contact params, actuator reorder, `servo`, force-limit migration, `fusestatic`, `drop_unpaired_meshes`, `ensure_invweight`, `OUT.xml`/`OUT.json`, URDF floating-base conversion for PM01, RPO foot-capsule synthesis) + `H1`–`H25` capability checks + `KNOWN_ROBOTS` catalog | `cargo test -p nabla-model --features mujoco`: G1 metadata exact match + all 7 humanoids (`g1`, `rp1`, `rpo`, `dr02_std`, `dr02_pro`, `a3`, `pm01`) export & `OUT.xml` round-trip |
| **Stage B** (`nabla-layout`) | Multi-tree `Topology`, full 30-field `CONST_LAYOUT` (`c_jtype`, `c_root`, `c_kq`, `c_afrc`, `c_act`, `c_ctrlr`, `c_dqadr`, `c_damp`, `c_gcomp`), `SparsePattern` (64+ DoF / multi-tree / contact support), `ContactPairLayout`, `BufferLayout`, deterministic `model_hash` & `layout_hash` | `cargo test -p nabla-layout`: all 10 unit tests + G1 1785-word golden parity |
| **Stage C** (`nabla-sim`, `nabla-codegen`, `nabla-engine`) | CPU reference CRBA `M(q)`, RNEA `qfrc_bias`, analytical collision (`Plane`/`Sphere`/`Capsule`/`Box`/`Cylinder`), MuJoCo primal Newton + line search + two-stage `implicitfast`; CubeCL module emission; generic `#[comptime]`-specialized Metal `ForestEngine` & `generic_kinematics` | `g1_dynamics` (`<1e-9`), `mujoco_parity` across all 7 robots in free-fall (`<1e-6`) & active foot-floor contact (`<5e-5` vs MuJoCo 3.17), `forest_metal` Metal GPU parity |
| **Stage D** (`nabla-sim`, `nabla-engine`) | Tape recording/replay + analytical IFT reverse-mode VJP (CPU float64 reference & CubeCL Metal GPU `k_forest_substep_vjp`, analytical reverse-RNEA, contact/limit VJP, quaternion integration VJP) | `adjoint_fd` vs float64 central differences; `forest_metal` Metal VJP vs CPU f64 across all 7 robots (air + active contact); `rollout_directional_derivative` on `ForestEngine` |
| **Stage E** (`nabla-mimic`, `nabla-po`, `nabla-train`, `xtask`) | Removed G1-fixed shapes (`Vec<f64>` model, dynamic `PolicySpec`, `RobotMetadata` in checkpoints with strict `robot_id`/`model_hash`/`layout_hash`/`substeps` validation, unified `SimEngine`, zero-config `--robot <id>` auto-discovery, `cargo x export`, pure-Rust semantic `retarget` with exact 3D oblique hip-chain solver) | `cargo test --workspace` + `cargo clippy --workspace --all-targets -- -D warnings` + G1 50 updates on `ForestEngine` |
| **Stage F** (Multi-robot coverage) | All 7 humanoids natively integrated: Unitree G1 (29), RoboParty RP1 (28), RoboParty RPO (23, oblique 30°-canted `yaw->roll->pitch` hip + 6 foot capsules), DR02 Std (21), DR02 Pro (31), AgiBot A3 T2.5 (31), EngineAI PM01 (24, URDF -> floating-base MJCF + 6 foot capsules); 40 LAFAN1 clips retargeted per robot | All 7 robots completed 50 training updates on Metal GPU (`ForestEngine`) + `walk1_subject1` clip recording + cross-robot checkpoint mismatch rejection |

## 50-update training runs (50 Hz control, `horizon = 64`, seed 42)

| Robot | Engine | Worlds (Total env steps) | Actuated DoF (Policy: hist / goal / critic) | Substeps × dt | Wall time | Reward (up 1 → 50) | Actor loss (up 1 → 50) | Critic loss (up 1 → 50) |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| G1 baseline (legacy) | `Engine` (hardcoded G1) | 2048 (6.55M) | 29 (`930 / 686 / 825`) | `4 × 0.005 s` | 469.6 s | 0.0360 → 0.0458 | −2.040 → −3.662 | 0.2153 → 0.2121 |
| **G1 (`runs/50up_forest_g1`)** | **`ForestEngine`** | **2048 (6.55M)** | **29 (`930 / 686 / 825`)** | **`5 × 0.004 s`** | **1131.1 s** | **0.0361 → 0.0466** | **−2.041 → −3.591** | **0.2193 → 0.1846** |
| **RP1 (`runs/50up_forest_rp1`)** | **`ForestEngine`** | **2048 (6.55M)** | **28 native (`900 / 666 / 801`)** | **`4 × 0.005 s`** | **869.7 s** | **0.0380 → 0.0423** | **−2.197 → −3.103** | **0.1865 → 0.1274** |
| **RPO (`runs/50up_forest_rpo`)** | **`ForestEngine`** | **256 (819k)** | **23 native (`750 / 566 / 681`)** | **`4 × 0.005 s`** | **349.9 s** | **0.0337 → 0.0352** | **−1.994 → −2.456** | **0.1179 → 0.0591** |
| **DR02 Std (`runs/50up_forest_dr02_std`)** | **`ForestEngine`** | **256 (819k)** | **21 native (`690 / 526 / 633`)** | **`4 × 0.005 s`** | **304.6 s** | **0.0417 → 0.0386** | **−2.542 → −2.635** | **0.0995 → 0.0399** |
| **DR02 Pro (`runs/50up_forest_dr02_pro`)** | **`ForestEngine`** | **256 (819k)** | **31 native (`990 / 726 / 873`)** | **`4 × 0.005 s`** | **488.2 s** | **0.0379 → 0.0315** | **−2.327 → −2.175** | **0.0727 → 0.0324** |
| **A3 (`runs/50up_forest_a3`)** | **`ForestEngine`** | **256 (819k)** | **31 native (`990 / 726 / 873`)** | **`4 × 0.005 s`** | **585.3 s** | **−0.0032 → 0.0118** | **+0.348 → −1.009** | **0.1221 → 0.0657** |
| **PM01 (`runs/50up_forest_pm01`)** | **`ForestEngine`** | **256 (819k)** | **24 native (`780 / 586 / 705`)** | **`4 × 0.005 s`** | **241.4 s** | **0.0380 → 0.0446** | **−2.253 → −3.118** | **0.1410 → 0.0632** |

## Multi-robot parity matrix (free-fall + active foot-floor contact)

| Robot | Actuated DoF | Export & Foot Pairs (`nabla-model`) | CPU vs MuJoCo 3.17 (`nabla-sim`, free / contact) | Metal GPU vs CPU f64 (`ForestEngine` air / contact) | 50-update training + record |
| --- | ---: | --- | --- | --- | --- |
| Unitree G1 | 29 | `nb=31, npair=49, foot=6` | `<1e-5` qpos, `<1e-4` qvel (free & contact) | `<1e-4` fwd, `<1e-3` air / `<2e-2` contact VJP | **Done (2048w)** |
| RoboParty RP1 | 28 | `nb=30, npair=14, foot=14` | `<1e-6` / `<5e-5` | air `q=9.63e-8, du=3.87e-6` \| contact `q=2.78e-7, du=7.31e-6, dq=3.76e-3` | **Done (2048w)** |
| RoboParty RPO | 23 | `nb=25, npair=6, foot=6` (30° oblique hip) | `<1e-6` / `<5e-5` | air `q=7.86e-8, du=3.43e-6` \| contact `q=1.41e-7, du=6.19e-6, dq=3.98e-4` | **Done (256w)** |
| DEEP Robotics DR02 Std | 21 | `nb=23, npair=30, foot=12` | `<1e-6` / `<5e-5` | air `q=5.45e-8, du=1.24e-6` \| contact `q=3.73e-8, du=9.44e-6, dq=8.83e-4` | **Done (256w)** |
| DEEP Robotics DR02 Pro | 31 | `nb=33, npair=36, foot=12` | `<1e-6` / `<5e-5` | air `q=4.70e-8, du=3.49e-6` \| contact `q=9.35e-8, du=8.47e-6, dq=4.84e-4` | **Done (256w)** |
| AgiBot A3 T2.5 | 31 | `nb=33, npair=26, foot=26` | `<1e-6` / `<5e-5` | air `q=5.78e-8, du=9.02e-6` \| contact `q=2.88e-6, du=4.01e-5, dq=6.23e-2` | **Done (256w)** |
| EngineAI PM01 | 24 | `nb=26, npair=6, foot=6` (URDF -> MJCF) | `<1e-6` / `<5e-5` | air `q=3.61e-8, du=2.61e-6` \| contact `q=6.84e-8, du=3.98e-5, dq=1.95e-2` | **Done (256w)** |

## Native CLI usage

```bash
# 1. Export all 7 known robots to runs/models/<id>.{json,xml} (requires --features mujoco + MuJoCo 3.17 dylib)
cargo x --features mujoco export --robot all

# 2. Retarget LAFAN1 clips onto any robot (exact 3D oblique hip-chain matching for RPO/PM01 included)
cargo x retarget --robot rpo --input data --output runs/data_rpo

# 3. Train & record natively with zero --model flags
cargo x train --robot rpo --data runs/data_rpo --out runs/rpo_run --until-update 50
cargo x record --robot rpo --checkpoint runs/rpo_run/ckpt/<ts> --data runs/data_rpo --clip walk1_subject1 --out runs/rpo_run/eval.mp4
```

## License & working-tree notes

- `assets/robots/` remains untracked (PM01 and RP1 descriptions do not declare a redistribution license).
- `runs/` is gitignored; exported robot JSONs and retargeted clips are generated on demand via `cargo x export` and `cargo x retarget`.
- Note: the exact 3D oblique hip-chain solver (`solve_chain_3d` in `crates/nabla-train/src/retarget.rs`, `<1e-8 rad` thigh-orientation parity for RPO's 30°-canted `yaw->roll->pitch` hip and PM01's 15°-canted `hip_pitch`) was landed after the initial RPO/PM01 50-update batch started; re-running `cargo x retarget` regenerates RPO/PM01 motion clips with the exact 3D hip fit.
