# Manager-Based RL Task Runner Architecture (`surprise-lab`)

Inspired by **NVIDIA Isaac Lab 3.0 / 4.0**, **BeyondMimic**, and **`mjlab`** (with physics & optimization lineage from upstream `NablaEngine` / `NablaPO`), `surprise-mimic` decouples robot physics definitions, task MDP logic, and policy optimization into three orthogonal layers while keeping zero-overhead static Rust dispatch and exact Metal BPTT differentiability.

## Layer Separation

| Layer | Owner | Responsibility |
| --- | --- | --- |
| **Robot Body** | `configs/robots/<id>.toml` + `surprise-model` / `surprise-layout` | Physical URDF/MJCF, actuators, default pose, tracked links, action scales — **never** task rewards or terminations. |
| **Core Environment & Managers** | `crates/surprise-lab` (`envs`, `managers`, `scene`, `sensors`, `terrains`, `assets`, `utils`, `registry`) | One single unified environment `ManagerBasedRlEnv` implementing `VecEnv` + `DiffVecEnv` and holding all 9 peer runtime managers: `CommandManager`, `ActionManager`, `ObservationManager` (`ObsManager`), `SensorManager`, `EventManager`, `RewardManager`, `TerminationManager`, `CurriculumManager`, and `MetricsManager`. Formula-free `RewardManager`, `TerminationManager`, and `ObservationManager` execute independent MDP functions via `TermRegistry` using declarative `{ func, params }` JSON configs. Includes `InteractiveSceneCfg`, `TerrainGeneratorCfg`, and global task registration (`surprise_lab::registry::register_env_task`). Crate root exports only `Error` / `Result` and subpackages — no flat root re-exports (matching upstream `isaaclab/__init__.py`). |
| **Task Plugin (`surprise-mimic`)** | `crates/surprise-mimic` (`tracking_env_cfg`, `mdp::*`, `base_policy`, `motion`) | Pure task plugin crate — no separate environment class. Mirrors BeyondMimic's `tasks/tracking/tracking_env_cfg.py` + `mdp/` layout: registers all `"mimic::*"` command, observation, reward, and termination MDP functions into `surprise_lab::managers::TermRegistry` and registers the 4 `Surprise-Mimic-*` presets into `surprise-lab`, all executed directly by `surprise_lab::envs::ManagerBasedRlEnv`. Crate root exports only `Error` / `Result` and subpackages (no flat root re-exports). |
| **Algorithm & Runner** | `crates/surprise-po` (`PolicyArch`, `PolicySpec`, `LrScheduleCfg`, `Learner`) + `crates/surprise-train` (`registry`, `on_policy_runner`, `sim_engine`, `checkpoint`, `sampler`) | Dual-stream (`MimicDualStream`), single-stream (`FeedForward`), and GRU (`Recurrent`) actor + asymmetric critic, Muon/Adam + TD(λ), grouped Position/Velocity action targets, `LrScheduleCfg` (`from_scratch` vs `finetune(N)`), and a single-path `surprise_train::on_policy_runner` with unified `MetricsManager` diagnostics across all 13 built-in tasks (`cargo x tasks`, `--task`). |

## Module Layout (Isaac Lab & BeyondMimic Alignment)

`crates/surprise-lab`, `crates/surprise-mimic`, and `crates/surprise-train` mirror the upstream NVIDIA Isaac Lab and BeyondMimic package hierarchy directly with **no flat crate-root re-exports** (matching `isaaclab/__init__.py`). Crate roots export only `Error` / `Result` and their subpackages, and callers import from canonical subpackage paths:

- `surprise_lab::envs::*`, `surprise_lab::managers::*`, `surprise_lab::scene::*`, `surprise_lab::sensors::*`, `surprise_lab::terrains::*`, `surprise_lab::assets::*`, `surprise_lab::utils::*`, `surprise_lab::registry::*`
- `surprise_mimic::tracking_env_cfg::*`, `surprise_mimic::mdp::*`, `surprise_mimic::mirror::*`, `surprise_mimic::motion::*`, `surprise_mimic::npz::*`, `surprise_mimic::base_policy::*`
- `surprise_train::on_policy_runner::*`, `surprise_train::registry::*`, `surprise_train::sim_engine::*`, `surprise_train::checkpoint::*`, `surprise_train::sampler::*`

```text
crates/surprise-lab/src/                 # Mirrors upstream isaaclab
├── lib.rs                               # Subpackage module tree + Error / Result (no flat re-exports)
├── error.rs                             # Typed Error / Result
├── envs/                                # ManagerBasedRlEnv, ManagerBasedRlEnvCfg, EnvCfgBuilder,
│   │                                    # WeightedTerm, LocomotionVelocityEnvCfg, EnvState, EnvView,
│   │                                    # VecEnv, DiffVecEnv
│   └── mdp/                             # Domain-agnostic MDP terms ("lab::*")
│       ├── commands.rs                  # Velocity2dCommand, NullCommand
│       ├── observations.rs              # Proprio, height_scan, joint_pos_sin_cos, ...
│       ├── rewards.rs                   # Velocity tracking, action_rate, joint limits, torso clearance
│       └── terminations.rs              # non_finite_state, time_out, torso_clearance, illegal_contact
├── managers/                            # ActionManager, CommandManager, CurriculumManager,
│                                        # EventManager (standard_reset_dr), ObservationManager/ObsManager,
│                                        # RewardManager, TerminationManager, MetricsManager,
│                                        # TermRegistry, CustomTerms
├── registry.rs                          # Global task registry (TASK_*, register_env_task, load_env_cfg, ...)
├── scene/                               # InteractiveSceneCfg
├── sensors/                             # SensorManager, SensorManagerCfg
├── terrains/                            # TerrainCfg, TerrainGeneratorCfg
├── assets/                              # Model, RobotSpec
└── utils/                               # geometry, randomization

crates/surprise-mimic/src/               # Mirrors upstream BeyondMimic
├── lib.rs                               # Subpackage module tree + Error / Result (no flat re-exports)
├── tracking_env_cfg.rs                  # TrackingEnvCfg + 4 Surprise-Mimic-* presets, register_plugin,
│                                        # build_mimic_env_options (mirrors tracking_env_cfg.py)
├── mdp/                                 # Motion-tracking MDP terms ("mimic::*")
│   ├── commands.rs                      # MotionCommand, MotionReferenceBaseController
│   ├── observations.rs                  # proprio, motion_goal, motion_critic
│   ├── rewards.rs                       # body/root/foot tracking, term_barrier, soft_landing_absorption
│   └── terminations.rs                  # height_error, tilt_error, clip_end
├── base_policy.rs                       # BeniOnnxBase, BeniOnnxBaseController
├── mirror.rs                            # Robot-agnostic sagittal MirrorMap & GPU tables
├── motion.rs                            # MotionLibrary (50 Hz wxyz .npz loader), Clip
├── npz.rs                               # Zero-dependency pure-Rust ZIP + NumPy .npy reader
└── error.rs                             # Typed Error / Result
```

## Unified Environment & Open `TermRegistry`

Every task — motion tracking, velocity locomotion, rough-terrain jumping, stand-up recovery, and sim-to-real RMA — runs inside the same `surprise_lab::envs::ManagerBasedRlEnv`:

1. **Nine Peer Runtime Managers**: `CommandManager`, `ActionManager`, `ObsManager`, `SensorManager`, `EventManager`, `RewardManager`, `TerminationManager`, `CurriculumManager`, and `MetricsManager` compose cleanly with a fixed per-step order (`ActionManager` → physics step → `SensorManager` → `EventManager` → `CommandManager` → `RewardManager` / `TerminationManager` → `CurriculumManager` → `MetricsManager` → `ObsManager`).
2. **Formula-Free Managers via `TermRegistry`**: `RewardManager`, `TerminationManager`, `ObsManager`, and `CommandManager` contain no hardcoded task equations or task-family switches. Instead, each config entry specifies a registered `func` name (such as `"lab::track_lin_vel_xy_exp"` or `"mimic::body_pos"`) plus typed JSON `params`, compiled once at environment startup from `surprise_lab::envs::mdp::*`, `surprise_mimic::mdp::*`, or user-registered factories (`register_command_term`, `register_obs_term`, `register_reward_term`, `register_termination_term`).
3. **Pure Plugin Composition (`surprise-mimic`)**: Calling `surprise_mimic::tracking_env_cfg::register_plugin()` registers `MotionCommand` (`"mimic::motion"`), the `"mimic::*"` observation/reward/termination functions, and the 4 `Surprise-Mimic-*` presets into `surprise-lab`. Reference motion data (`MotionLibrary`) and optional base controllers (`BeniOnnxBaseController` or `MotionReferenceBaseController`) are injected through `EnvBuildOptions` when constructing `ManagerBasedRlEnv`.
4. **Single-Path Runner & Unified Diagnostics**: `surprise_train::on_policy_runner` drives `ManagerBasedRlEnv` through `VecEnv` / `DiffVecEnv` for every task, recording per-term rewards, termination counts, command errors, and episode metrics through `MetricsManager` and writing `env_cfg.resolved.json` alongside every training run.

## Built-in Registered Tasks (13)

Inspect all registered tasks (9 built-in `surprise-lab` presets + 4 `surprise-mimic` plugin presets + any dynamically registered tasks) at any time with:

```sh
cargo x tasks
```

Legacy `Nabla-*` task ID prefixes remain accepted as backwards-compatible aliases for canonical `Surprise-*` IDs. Any non-Mimic task can also be switched to `PolicyArch::Recurrent` (GRU) via `--recurrent-hidden N`.

| Task ID | Command(s) | Policy Arch | Default Robot | Key Managers & MDP Terms |
| --- | --- | --- | --- | --- |
| `Surprise-Mimic-Humanoid-Flat-v0` | `mimic::motion` | `MimicDualStream` | `g1` | `surprise-mimic` plugin preset: `MotionCommand`, dual-stream `history(10)`/`goal`/`critic` obs, whole-body tracking rewards/terminations, and reset DR. |
| `Surprise-Mimic-Humanoid-Grounded-v0` | `mimic::motion` | `MimicDualStream` | `g1` | Inherits Flat + `mimic::pelvis_ori`, `mimic::foot_pos`, `mimic::foot_ori`, and `mimic::foot_landing_impact` contact/landing shaping. |
| `Surprise-Mimic-Humanoid-Push-v0` | `mimic::motion` | `MimicDualStream` | `g1` | Inherits Flat + `EventMode::Interval` `PushRobot` (`UprightGrounded` gate, `±0.45 m/s` horizontal impulse). Stripped automatically when `play = true` (eval/record). |
| `Surprise-Mimic-Beni-Stunts-v0` | `mimic::motion` | `MimicDualStream` | `beni` | Inherits Flat + `lab::torso_clearance_penalty`, `mimic::soft_landing_absorption`, `lab::torso_clearance` failure termination, `joint_limit = -3.0`, and `256w x 32h` runner defaults. |
| `Surprise-Velocity-Flat-v0` | `lab::velocity_2d` | `FeedForward` | `g1` | **Zero-mocap** body-frame 2D velocity command locomotion (`lab::velocity_2d`) with composable `ObsManager` (`policy` + asymmetric privileged `critic`), automatic nominal standing height, and upright interval pushes. |
| `Surprise-Velocity-Rough-v0` | `lab::velocity_2d` | `FeedForward` | `g1` | **Zero-mocap** rough-terrain locomotion using `TerrainCfg::Generator` (multi-tile curriculum heightfield: cobbles/waves/slopes/discrete boxes) + asymmetric `lab::height_scan` critic and `TerrainLevels` curriculum. |
| `Surprise-Velocity-WheelLegged-v0` | `lab::velocity_2d` | `FeedForward` | `beni` | **Zero-mocap** wheel-legged velocity locomotion adding continuous 360° `lab::joint_pos_sin_cos` (`VelocityOnly` mask) wheel encoding, grouped Position/Velocity `ActionLayout`, and `lab::torso_clearance` guard. |
| `Surprise-Velocity-SerialLeg-v0` | `lab::velocity_2d` | `FeedForward` | `serialleg` | **Zero-mocap** closed-chain wheel-legged velocity locomotion (6 motors + 4 passive links + 2× 300 N gas springs) with underactuated `[N, 6] → [N, 8]` control mapping and `ActuatedPositionOnly` / `ActuatedAll` masks. |
| `Surprise-Velocity-SerialLeg-Rough-v0` | `lab::velocity_2d` | `FeedForward` | `serialleg` | **Zero-mocap** blind rough-terrain closed-chain locomotion (real-hardware `policy` actor + asymmetric `lab::height_scan` critic) over multi-tile procedural heightfield. |
| `Surprise-Jump-SerialLeg-v0` | `lab::velocity_2d` | `FeedForward` | `serialleg` | **Zero-TO** differentiable standing & running jump for closed-chain SE3 SerialLeg (`horizon = 56` BPTT discovers crouch/launch/landing). |
| `Surprise-Jump-SerialLeg-Rough-v0` | `lab::velocity_2d` | `FeedForward` | `serialleg` | **Zero-TO** rough-terrain running & jumping for closed-chain SE3 SerialLeg (blind actor + `lab::height_scan` critic over cobbles/waves/slopes/bumps). |
| `Surprise-StandUp-SerialLeg-v0` | `lab::null` | `FeedForward` | `serialleg` | Command-free upright stand-up & balance recovery (`lab::null` command) with `EmpiricalNormalization`. |
| `Surprise-Locomotion-SerialLeg-Rma-v0` | `lab::velocity_2d` | `FeedForward` | `serialleg` | Sim-to-real RMA rough locomotion (`history_len = 5`, `EmpiricalNormalization`, 1-step action delay, 6-dim physics DR, contact/energy rewards, `lab::illegal_contact` termination). |

## CLI Usage

```sh
# 1. Fine-tune G1 acrobatics with upright push recovery (auto-selects finetune cosine LR schedule)
cargo x train \
  --task Surprise-Mimic-Humanoid-Push-v0 \
  --robot g1 \
  --model runs/models/g1.json \
  --robot-config configs/robots/g1.toml \
  --data runs/data_omni14_push_3000 \
  --init-policy logs/ckpt/20261208_014758/model_9999.bpk \
  --until-update 3000

# 2. Train zero-mocap humanoid velocity locomotion (no --data required)
cargo x train \
  --task Surprise-Velocity-Flat-v0 \
  --robot g1 \
  --model runs/models/g1.json \
  --robot-config configs/robots/g1.toml \
  --until-update 2000

# 3. Train zero-mocap wheel-legged velocity locomotion (360-degree wheel sin/cos obs + grouped actions)
cargo x train \
  --task Surprise-Velocity-WheelLegged-v0 \
  --robot beni \
  --model runs/models/beni.json \
  --robot-config configs/robots/beni.toml \
  --until-update 2000

# 4. Evaluate a velocity policy on a deterministic command grid (clean play=true env)
cargo x evaluate \
  --task Surprise-Velocity-WheelLegged-v0 \
  --robot beni \
  --model runs/models/beni.json \
  --robot-config configs/robots/beni.toml \
  --checkpoint logs/ckpt/<run>/model_1999.bpk \
  --output runs/eval_beni_vel.json
```

## Typed Task Configurations (`TrackingEnvCfg` & `LocomotionVelocityEnvCfg`)

To mirror Isaac Lab's `@configclass` inheritance pattern in Rust, Surprise Lab provides strongly-typed per-task configuration structs on top of `ManagerBasedRlEnvCfg`:

- **`surprise_mimic::tracking_env_cfg::TrackingEnvCfg`** (1:1 mirror of BeyondMimic's `tracking_env_cfg.py`) — owns typed `TrackingRewardsCfg`, `TrackingTerminationsCfg`, `MotionCommandParams` (including `mirror_prob` and `MotionSamplingCfg`), `history_len`, and `enable_corruption`, plus composable helpers (`enable_grounded_shaping`, `enable_upright_push`, `enable_motion_mirroring`, `set_motion_sampling`, `set_motion_sampling_groups`).
- **`surprise_lab::envs::LocomotionVelocityEnvCfg`** (mirror of Isaac Lab's `velocity_env_cfg.py`) — owns typed velocity command, observation, reward, and termination sub-configs for zero-mocap locomotion presets.

Every parameterized reward term is modeled as `Option<WeightedTerm<P>>` (from `surprise_lab::envs::WeightedTerm`), and parameter-free terms as `Option<f64>` or `bool`. Instead of string-keyed patching or ad-hoc CLI `--set` overrides, task authors mutate fields directly, disable any term with `= None` (or `false`), compose presets in plain Rust with compile-time checking, and lower into `ManagerBasedRlEnvCfg` via `into_env_cfg()` / `From<...> for ManagerBasedRlEnvCfg` (or `.into_play()` for clean evaluation, which also strips training-only random trajectory mirroring):

```rust
use surprise_lab::envs::ManagerBasedRlEnvCfg;
use surprise_mimic::mdp::commands::{IntraGroupBalance, MotionSamplingGroup};
use surprise_mimic::tracking_env_cfg::TrackingEnvCfg;

let mut cfg = TrackingEnvCfg::flat();
cfg.task_id = "Surprise-Mimic-RP1-All-v0".into();
cfg.enable_grounded_shaping();
cfg.enable_upright_push();

// Robot-agnostic 50% on-the-fly sagittal mirroring (1x MotionLibrary VRAM)
cfg.enable_motion_mirroring();

// Heterogeneous dataset mixture sampling (matches flat names or subdirs like lafan1/, omnixtreme/)
cfg.set_motion_sampling_groups([
    MotionSamplingGroup::new("lafan1", ["lafan1/*"], 0.70),
    MotionSamplingGroup::new("omnixtreme", ["omnixtreme/*"], 0.20)
        .with_intra_group(IntraGroupBalance::UniformClips),
    MotionSamplingGroup::new("stand_balance", ["stand_balance/*"], 0.10),
]);

if let Some(foot_pos) = cfg.rewards.foot_pos.as_mut() {
    foot_pos.weight = 1.2;
    foot_pos.params.std = 0.10;
}
cfg.rewards.term_barrier = None; // disable term cleanly without string keys

let train_cfg: ManagerBasedRlEnvCfg = cfg.clone().into();
let play_cfg: ManagerBasedRlEnvCfg = cfg.into_play(); // strips noise, pushes, and random mirroring
```

## Authoring Custom Tasks (`EnvCfgBuilder` & `register_env_task`)

Custom tasks are authored in Rust using `EnvCfgBuilder` (from scratch via `ManagerBasedRlEnvCfg::builder(...)` or by cloning and overriding any built-in preset via `into_builder()`), registered into `surprise-lab` with `surprise_lab::registry::register_env_task`, and optionally paired with runner defaults via `surprise_train::registry::register_runner_cfg`. Every training run serializes its fully resolved `ManagerBasedRlEnvCfg` to `env_cfg.resolved.json` in the run output directory for reproducibility and inspection.

```rust
use surprise_lab::envs::{ManagerBasedRlEnvCfg, mdp};
use surprise_lab::registry::register_env_task;
use surprise_train::registry::{RunnerCfg, register_runner_cfg};

register_env_task(
    "Surprise-Custom-Walk-v0",
    "Custom velocity task derived from Surprise-Velocity-Flat-v0",
    "g1",
    |play| {
        let cfg = ManagerBasedRlEnvCfg::velocity_flat()
            .into_builder()
            .task_id("Surprise-Custom-Walk-v0")
            .reward(mdp::rewards::torque_l2("torque_l2", -1e-4))
            .build()?;
        Ok(if play { cfg.into_play() } else { cfg })
    },
)?;
register_runner_cfg("Surprise-Custom-Walk-v0", RunnerCfg::velocity_flat());
```
