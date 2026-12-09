# Multi-robot status — 2026-12-09

Worktree: `/Users/flamingo/Projects/surprise-mimic`
Branch: `feature/rust-native-multi-robot` (based on `8a483fe`)

## Decisions

- The 50-step target means **50 training updates** (2048 worlds × 64 horizon = 6,553,600 env steps), not a forward-only smoke test.
- Non-G1 robots run on the **Rust Burn/CubeCL differentiable Metal engine** (`ForestEngine`), with zero padding and no MuJoCo in the training loop.
- Vendor assets with undeclared licenses (`assets/robots/pm01`, `assets/robots/rp1`) remain untracked and are never committed.

## Result in one line

**The Rust-native generic `ForestEngine` pipeline (Stages A–F) is complete end-to-end on Apple Metal GPU.** Both Unitree G1 (29 DoF) and RoboParty RP1 (28 DoF native, no padding) completed 50 full training updates (6.55M env steps each), and all 6 vendor humanoid models (`rp1`, `dr02_std`, `dr02_pro`, `a3`, `rpo`, `pm01`) export and verify cleanly.

## Stage completion matrix

| Stage | Scope | Verification |
| --- | --- | --- |
| **Stage A** (`nabla-model`) | `export_robot.py` scene editing (`contype`/`conaffinity` -> explicit pairs, MuJoCo mixed contact params, actuator reorder, `servo`, force-limit migration, `fusestatic`, `drop_unpaired_meshes`, `ensure_invweight`, `OUT.xml`/`OUT.json`, URDF/MJCF visual-mesh preprocessing) + `H1`–`H25` capability checks | `cargo test -p nabla-model --features mujoco`: G1 metadata exact match + all 6 vendor humanoids export & `OUT.xml` round-trip |
| **Stage B** (`nabla-layout`) | Multi-tree `Topology`, full 30-field `CONST_LAYOUT` (`c_jtype`, `c_root`, `c_kq`, `c_afrc`, `c_act`, `c_ctrlr`, `c_dqadr`, `c_damp`, `c_gcomp`), `SparsePattern` (64+ DoF / multi-tree / contact support), `ContactPairLayout`, `BufferLayout`, deterministic `model_hash` & `layout_hash` | `cargo test -p nabla-layout`: all 10 unit tests + G1 1785-word golden parity |
| **Stage C** (`nabla-sim`, `nabla-codegen`, `nabla-engine`) | CPU reference CRBA `M(q)`, RNEA `qfrc_bias`, analytical collision (`Plane`/`Sphere`/`Capsule`/`Box`/`Cylinder`), MuJoCo primal Newton + line search + two-stage `implicitfast`; CubeCL module emission; generic `#[comptime]`-specialized Metal `ForestEngine` & `generic_kinematics` | `g1_dynamics` (`<1e-9`), `mujoco_parity` across G1/RP1/DR02/A3/RPO (`<1e-6` qpos, `<1e-5` qvel vs MuJoCo 3.17), `forest_metal` Metal GPU parity |
| **Stage D** (`nabla-sim`, `nabla-engine`) | Tape recording/replay + analytical IFT reverse-mode VJP (CPU float64 reference & CubeCL Metal GPU `k_forest_substep_vjp`, analytical reverse-RNEA, contact/limit VJP, quaternion integration VJP) | `adjoint_fd` vs float64 central differences; `forest_metal` Metal VJP vs CPU f64 (`1e-7`–`4e-4` air, `<2e-2` contact); `rollout_directional_derivative` on `ForestEngine` |
| **Stage E** (`nabla-mimic`, `nabla-po`, `nabla-train`, `xtask`) | Removed G1-fixed shapes (`Vec<f64>` model, dynamic `PolicySpec`, `RobotMetadata` in checkpoints with strict `robot_id`/`model_hash`/`layout_hash`/`substeps` validation, unified `SimEngine`, `--robot`/`--model`/`--engine` flags, pure-Rust semantic `retarget`) | `cargo test --workspace` + `cargo clippy --workspace --all-targets -- -D warnings` + G1 50 updates on `ForestEngine` |
| **Stage F** (Multi-robot coverage) | Native 28-DoF RP1 (no padding), DR02 Standard (21 DoF), DR02 Pro (31 DoF), A3 T2.5 (31 DoF), RPO (23 DoF), PM01 (24 DoF URDF); 40 LAFAN1 clips retargeted onto RP1 (28/28 joints matched, axis-sign aligned, foot-height normalized) | RP1 28-DoF 50 training updates on Metal GPU + checkpoint reload/mismatch rejection + clip recording |

## 50-update training runs (2048 worlds × 64 horizon = 6,553,600 env steps, seed 42)

| Run | Engine | DoF (Policy dims: hist / goal / critic) | Substeps × dt | Wall time | Mean / up | Reward (up 1 → 50) | Actor loss (up 1 → 50) | Critic loss (up 1 → 50) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| G1 baseline (legacy) | `Engine` (hardcoded G1) | 29 (`930 / 686 / 825`) | `4 × 0.005 s` | 469.6 s | 9.39 s | 0.0360 → 0.0458 | −2.040 → −3.662 | 0.2153 → 0.2121 |
| **G1 (`runs/50up_forest_g1`)** | **`ForestEngine` (generic)** | **29 (`930 / 686 / 825`)** | **`5 × 0.004 s`** | **1131.1 s** | **22.62 s** | **0.0361 → 0.0466** | **−2.041 → −3.591** | **0.2193 → 0.1846** |
| **RP1 (`runs/50up_forest_rp1`)** | **`ForestEngine` (generic)** | **28 native (`900 / 666 / 801`)** | **`4 × 0.005 s`** | **869.7 s** | **17.39 s** | **0.0380 → 0.0423** | **−2.197 → −3.103** | **0.1865 → 0.1274** |

## Multi-robot parity matrix

| Robot | Actuated DoF | Export & Capability (`nabla-model`) | CPU vs MuJoCo 3.17 (`nabla-sim`) | Metal GPU vs CPU f64 (`ForestEngine` forward + VJP) | 50-update training |
| --- | ---: | --- | --- | --- | --- |
| Unitree G1 | 29 | Pass (`nb=31, npair=49, foot=6`) | `<1e-5` qpos, `<1e-4` qvel (free & contact) | `<1e-4` fwd, `<1e-3` air / `<2e-2` contact VJP | **Done (`0.0361 → 0.0466`)** |
| RoboParty RP1 | 28 | Pass (`nb=30, npair=14, foot=14`) | `<1e-6` qpos, `<1e-5` qvel (free & contact) | `q=1.09e-7, v=3.94e-6, du=5.40e-6, dq=5.43e-6` | **Done (`0.0380 → 0.0423`)** |
| DEEP Robotics DR02 Std | 21 | Pass (`nb=23, npair=30`) | `<1e-6` qpos, `<1e-5` qvel | `q=7.14e-7, v=4.22e-5, du=4.70e-5, dq=4.69e-5` | Export & GPU verified |
| DEEP Robotics DR02 Pro | 31 | Pass (`nb=33, npair=36`) | `<1e-6` qpos, `<1e-5` qvel | `q=6.04e-5, v=4.22e-4, du=3.97e-4, dq=3.97e-4` | Export & GPU verified |
| AgiBot A3 T2.5 | 31 | Pass (`nb=33, npair=26`) | `<1e-6` qpos, `<1e-5` qvel | `q=4.08e-7, v=5.73e-5, du=1.19e-4, dq=1.20e-4` | Export & GPU verified |
| RoboParty RPO | 23 | Pass (`nb=25, npair=0`; mesh-only MJCF) | `<1e-6` qpos, `<1e-5` qvel | `q=6.50e-8, v=2.25e-6, du=2.86e-6, dq=2.88e-6` | Export & GPU verified |
| EngineAI PM01 | 24 | URDF compiles in MuJoCo (`nb=32, njnt=24`) | — (URDF has no actuators/floor) | — | URDF import verified |

## License & working-tree notes

- `assets/robots/` remains untracked (PM01 and RP1 descriptions do not declare a redistribution license).
- `runs/` is gitignored; exported robot JSONs and retargeted RP1 clips are generated on demand via `nabla-model` (`--features mujoco`) and `cargo x retarget`.
