# AGENTS.md

## Commands
- **CLI (always use `cargo x`)**: `cargo x <tasks|prepare|export|codegen|train|evaluate|record>`
  - `.cargo/config.toml` aliases `cargo x` to `cargo run --release --package xtask --`. Always use `cargo x` instead of running `./target/release/xtask` directly so code and config edits are rebuilt.
  - Model export requires MuJoCo: `MUJOCO_DYNAMIC_LINK_DIR=/path/to/mujoco/lib cargo run --release --features mujoco -p xtask -- export --robot all --assets assets/robots --output runs/models`
- **Format**: `cargo fmt --all --check`
- **Check**: `cargo check --locked --workspace --all-targets`
- **Tests**:
  - Full workspace (CI): `cargo test --locked --workspace`
  - Fast targeted run: `cargo test -p <crate> --lib <test_filter>` (note `bptt_collector_*` tests in `surprise-train` take ~90 s in dev profile)
  - Fused Metal parity: `cargo test -p surprise-mimic --lib fused_metal`

## Repo Layout & Ownership
- `crates/surprise-mimic`: Motion-tracking plugin, `TrackingEnvCfg`, `mimic::*` MDP terms, presets (`Surprise-Mimic-*`).
- `crates/surprise-lab`: `ManagerBasedRlEnv`, managers, `TermRegistry`, built-in `lab::*` terms, locomotion tasks.
- `crates/surprise-engine`: CubeCL Metal differentiable physics (`ForestEngine`) and fused tracking reward/obs kernels.
- `crates/surprise-po`: Burn actor/critic networks, BPTT action-target regression, Burnpack checkpoints.
- `crates/surprise-train`: On-policy runner, task registry, evaluation, rollout recording.
- `configs/robots/<id>.toml`: Per-robot actuator/PD/tracked-body profiles.
- `docs/architecture/manager-based-task-runner.md`: Architecture reference.

## Project-Specific Quirks
- **Metal required for sim/train/eval**: `ForestEngine` runs on Apple Silicon Metal (macOS). Prefix unattended training runs with `caffeinate -dims`.
- **G1 custom datasets**: Passing `--robot g1` alone enforces the 40-clip official LAFAN1 manifest (`MotionLibrary::load`). To train, evaluate, or record on custom CSV folders (e.g. `runs/data_*`), pass `--model runs/models/g1.json --robot-config configs/robots/g1.toml` to dispatch `MotionLibrary::load_for_model`.
- **Fused reward/obs parity**: Reward and observation math in `crates/surprise-mimic/src/mdp/` has fused Metal counterparts in `crates/surprise-engine`. Whenever you change tracking reward/obs math, keep both paths aligned and verify with `cargo test -p surprise-mimic --lib fused_metal`.
- **Pinned CubeCL patch**: `Cargo.toml` pins `cubecl*` via `[patch.crates-io]` for Metal BF16-to-FP32 accumulation. Do not unpin or bump `burn`/`cubecl` versions without explicit approval and full parity testing.
- **Motion CSV format**: Headerless 30 Hz rows `px,py,pz,qx,qy,qz,qw,j_0..j_{nu-1}` (`xyzw` root quaternion; joint order matches `runs/models/<id>.json`), resampled internally to 50 Hz.
- **Rollout videos**: Follow `.agents/rules/rollout-video-style.md` (full-clip `cargo x record --follow`, 1.5–2.0 s live-physics tail, studio render via `../surprise-mimic-render`).

## Boundaries
- **Minimal diffs on experiment tweaks**: When modifying a task preset, reward weight, or hyperparameter, change only the config and directly affected existing assertions. Do not add new test cases unless requested.
- **Never edit**: `upstream/` (read-only reference repos).
- **Never commit**: `logs/`, `runs/`, `assets/robots/`, `.env`, `upstream/`.
- **Dependencies**: Do not add or upgrade crates or modify `Cargo.lock` unless explicitly asked.
