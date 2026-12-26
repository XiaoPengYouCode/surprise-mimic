# AGENTS.md

## Commands
- **CLI (always use `cargo x`)**: `cargo x <tasks|export|codegen|train|evaluate|record>`
  - `.cargo/config.toml` aliases `cargo x` to `cargo run --release --package xtask --`. Always use `cargo x` instead of running `./target/release/xtask` directly so code and config edits are rebuilt.
  - **Do not repeat task defaults**: When running `cargo x <train|evaluate|record>` with `--task <ID>`, omit `--robot`, `--model`, `--robot-config`, `--data`, `--output`, and batch-size flags unless explicitly overriding the task's built-in defaults (e.g., use `cargo x train --task Surprise-Stairs-Perceptive-v0`).
  - Model export requires MuJoCo: `MUJOCO_DYNAMIC_LINK_DIR=/path/to/mujoco/lib cargo run --release --features mujoco -p xtask -- export --robot all --assets assets/robots --output runs/models`
- **Format**: `cargo fmt --all --check`
- **Check**: `cargo check --locked --workspace --all-targets`
- **Tests**:
  - Full workspace (CI): `cargo test --locked --workspace`
  - Fast targeted run: `cargo test -p <crate> --lib <test_filter>` (note `bptt_collector_*` tests take ~90 s in dev profile)
  - Fused Metal parity: `cargo test -p surprise-tasks --lib fused_metal`

## Repo Layout & Ownership
- `crates/surprise-tasks`: All concrete RL tasks (`velocity/` locomotion/stairs/jump/standup/RMA presets + `tracking/` motion-tracking plugin, `TrackingEnvCfg`, `mimic::*` MDP terms), unified task registry, evaluation, and rollout recording.
- `crates/surprise-rl`: NablaPO Burn actor/critic networks, BPTT action-target regression, Burnpack checkpoints, `OnPolicyRunner`, `BpttRolloutCollector`, and `RunnerCfg`.
- `crates/surprise-lab`: `ManagerBasedRlEnv`, managers, `TermRegistry`, built-in `lab::*` terms, runtime assembly (`ForestEngine` `PhysicsBackend`), and procedural terrain.
- `crates/surprise-engine`: CubeCL Metal differentiable physics (`ForestEngine`) and fused tracking reward/obs kernels.
- `configs/robots/<id>.toml`: Per-robot actuator/PD/tracked-body profiles.

## Project-Specific Quirks
- **Metal required for sim/train/eval**: `ForestEngine` runs on Apple Silicon Metal (macOS). Prefix unattended training runs with `caffeinate -dims`.
- **Fused reward/obs parity**: Reward and observation math in `crates/surprise-tasks/src/tracking/mdp/` has fused Metal counterparts in `crates/surprise-engine`. Whenever you change tracking reward/obs math, keep both paths aligned and verify with `cargo test -p surprise-tasks --lib fused_metal`.
- **Pinned CubeCL patch**: `Cargo.toml` pins `cubecl*` via `[patch.crates-io]` for Metal BF16-to-FP32 accumulation. Do not unpin or bump `burn`/`cubecl` versions without explicit approval and full parity testing.
- **Preprocessed 50 Hz `.npz` motion format**: `MotionLibrary::load_for_model` only loads preprocessed **50 Hz `wxyz` `.npz`** clips (recursively discovering subdirectories such as `lafan1/`, `omnixtreme/`, `stand_balance/`). Each `.npz` contains `qpos` (`[T, 7 + nj]` float32/float64, `[px, py, pz, qw, qx, qy, qz, j_0..j_{nj-1}]`, matching `runs/models/<id>.json` joint order) and optional `fps = 50` / `dt = 0.02`. Convert legacy 30 Hz `xyzw` CSVs offline via `python3 tools/convert_csv_to_npz.py <in_dir> <out_dir>`.
- **Rollout videos**: Follow `.agents/rules/rollout-video-style.md` (full-clip `cargo x record --follow`, 1.5–2.0 s live-physics tail, studio render via `../surprise-mimic-render`).

## Boundaries
- **Minimal diffs on experiment tweaks**: When modifying a task preset, reward weight, or hyperparameter, change only the config and directly affected existing assertions. Do not add new test cases unless requested.
- **Never edit**: `upstream/` (read-only reference repos).
- **Never commit**: `logs/`, `runs/`, `assets/robots/`, `.env`, `upstream/`.
- **Dependencies**: Do not add or upgrade crates or modify `Cargo.lock` unless explicitly asked.
