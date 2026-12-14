# Manager-Based RL Task Runner Architecture (`nabla-env`)

Inspired by **NVIDIA Isaac Lab 3.0 / 4.0** and **`mjlab`**, `surprise-mimic` decouples robot physics definitions, task MDP logic, and policy optimization into three orthogonal layers while keeping zero-overhead static Rust dispatch and exact Metal BPTT differentiability.

## Layer Separation

| Layer | Owner | Responsibility |
| --- | --- | --- |
| **Robot Body** | `configs/robots/<id>.toml` + `nabla-model` / `nabla-layout` | Physical URDF/MJCF, actuators, default pose, tracked links, action scales — **never** task rewards or terminations. |
| **Environment & Managers** | `crates/nabla-env` (`ManagerBasedRlEnvCfg`) + `crates/nabla-mimic` (`ObsManager`, `TrackingTask`, `VelocityTask`) | Declarative task blueprint: `TaskFamily`, `SimCfg`, `CommandManagerCfg` (`Velocity2D`), composable `ObservationManagerCfg` (`ObsGroupCfg` / `ObsTerm`, including `JointPosSinCos` for continuous 360° wheel joints), `EventManagerCfg` (`Startup`/`Reset`/`Interval`), `RewardManagerCfg`, `TerminationManagerCfg` (`Failure` vs `TimeOut`), plus engine-agnostic `VecEnv` / `DiffVecEnv` traits and `EnvRegistry`. |
| **Algorithm & Runner** | `crates/nabla-po` (`PolicyArch`, `LrScheduleCfg`, `Learner`) + `crates/nabla-train` (`RunnerCfg`, `registry`, `velocity_train`) | Dual-stream (`MimicDualStream`) and general single-stream (`FeedForward`) MLP actor + asymmetric critic, Muon/Adam + TD(λ), grouped Position/Velocity action targets, `LrScheduleCfg` (`from_scratch` vs `finetune(N)`), and task-ID dispatch (`cargo x tasks`, `--task`, `--task-config`). |

## Built-in Registered Tasks

Inspect all tasks at any time with:

```sh
cargo x tasks
```

| Task ID | Family | Policy Arch | Default Robot | Key Managers |
| --- | --- | --- | --- | --- |
| `Nabla-Mimic-Humanoid-Flat-v0` | `motion_tracking` | `MimicDualStream` | `g1` | Standard tracking rewards/terminations + reset DR. Clean humanoid baseline (no torso-clearance kill). |
| `Nabla-Mimic-Humanoid-Push-v0` | `motion_tracking` | `MimicDualStream` | `g1` | Inherits Flat + `EventMode::Interval` `PushRobot` (`UprightGrounded` gate, mean 2.0 s interval, `±0.45 m/s` horizontal impulse). Stripped automatically when `play = true` (eval/record). |
| `Nabla-Mimic-Beni-Stunts-v0` | `motion_tracking` | `MimicDualStream` | `beni` | Inherits Flat + `TorsoClearancePenalty`, `SoftLandingAbsorption`, `TorsoClearance` failure termination, `joint_limit = -3.0`, and `256w x 32h` runner defaults. |
| `Nabla-Velocity-Flat-v0` | `velocity_locomotion` | `FeedForward` | `g1` | **Zero-mocap** body-frame 2D velocity command locomotion (`CommandTerm::Velocity2D`) with composable `ObsManager` (`policy` + asymmetric privileged `critic`), automatic nominal standing height from foot kinematics, and upright interval pushes. |
| `Nabla-Velocity-Rough-v0` | `velocity_locomotion` | `FeedForward` | `g1` | **Zero-mocap** rough-terrain locomotion using Isaac Lab-aligned `TerrainCfg::Generator` (multi-tile curriculum heightfield: cobbles/waves/slopes/discrete boxes) + asymmetric `ObsTerm::HeightScan` critic. |
| `Nabla-Velocity-WheelLegged-v0` | `velocity_locomotion` | `FeedForward` | `beni` | **Zero-mocap** wheel-legged velocity locomotion adding continuous 360° `ObsTerm::JointPosSinCos { mask: VelocityOnly }` wheel encoding, grouped Position/Velocity `ActionLayout`, and `TorsoClearance` guard. |
| `Nabla-Velocity-SerialLeg-v0` | `velocity_locomotion` | `FeedForward` | `serialleg` | **Zero-mocap** closed-chain wheel-legged velocity locomotion (6 motors + 4 passive links + 2× 300 N gas springs) with underactuated `[N, 6] → [N, 8]` control mapping and `ActuatedPositionOnly` / `ActuatedAll` masks. |
| `Nabla-Velocity-SerialLeg-Rough-v0` | `velocity_locomotion` | `FeedForward` | `serialleg` | **Zero-mocap** blind rough-terrain closed-chain locomotion (`29`-dim real-hardware actor + `81`-dim asymmetric `HeightScan` critic) over multi-tile procedural heightfield. |

## Usage

```sh
# 1. Fine-tune G1 acrobatics with upright push recovery (auto-selects finetune cosine LR schedule)
cargo x train \
  --task Nabla-Mimic-Humanoid-Push-v0 \
  --robot g1 \
  --model runs/models/g1.json \
  --robot-config configs/robots/g1.toml \
  --data runs/data_omni14_push_3000 \
  --init-policy logs/ckpt/20261208_014758/model_9999.bpk \
  --until-update 3000

# 2. Train zero-mocap humanoid velocity locomotion (no --data required)
cargo x train \
  --task Nabla-Velocity-Flat-v0 \
  --robot g1 \
  --model runs/models/g1.json \
  --robot-config configs/robots/g1.toml \
  --until-update 2000

# 3. Train zero-mocap wheel-legged velocity locomotion (360-degree wheel sin/cos obs + grouped actions)
cargo x train \
  --task Nabla-Velocity-WheelLegged-v0 \
  --robot beni \
  --model runs/models/beni.json \
  --robot-config configs/robots/beni.toml \
  --until-update 2000

# 4. Evaluate a velocity policy on a deterministic command grid (clean play=true env)
cargo x evaluate \
  --task Nabla-Velocity-WheelLegged-v0 \
  --robot beni \
  --model runs/models/beni.json \
  --robot-config configs/robots/beni.toml \
  --checkpoint logs/ckpt/<run>/model_1999.bpk \
  --output runs/eval_beni_vel.json

# 5. Override with any custom ManagerBasedRlEnvCfg TOML file (every run writes env_cfg.resolved.toml)
cargo x train --task-config my_custom_env.toml --robot g1
```
