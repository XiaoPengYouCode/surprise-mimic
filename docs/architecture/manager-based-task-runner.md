# Manager-Based RL Task Runner Architecture (`nabla-env`)

Inspired by **NVIDIA Isaac Lab 3.0 / 4.0** and **`mjlab`**, `surprise-mimic` decouples robot physics definitions, task MDP logic, and policy optimization into three orthogonal layers while keeping zero-overhead static Rust dispatch and exact Metal BPTT differentiability.

## Layer Separation

| Layer | Owner | Responsibility |
| --- | --- | --- |
| **Robot Body** | `configs/robots/<id>.toml` + `nabla-model` / `nabla-layout` | Physical URDF/MJCF, actuators, default pose, tracked links, action scales — **never** task rewards or terminations. |
| **Environment & Managers** | `crates/nabla-env` (`ManagerBasedRlEnvCfg`) | Declarative task blueprint: `SimCfg`, `ObservationManagerCfg`, `EventManagerCfg` (`Startup`/`Reset`/`Interval`), `RewardManagerCfg`, `TerminationManagerCfg` (`Failure` vs `TimeOut`), plus engine-agnostic `VecEnv` / `DiffVecEnv` traits and `EnvRegistry`. |
| **Algorithm & Runner** | `crates/nabla-po` (`LrScheduleCfg`, `Learner`) + `crates/nabla-train` (`RunnerCfg`, `registry`) | Optimizer schedule (`from_scratch` vs `finetune(N)`), world count, horizon, regression batching, and task-ID dispatch (`cargo x tasks`, `--task`, `--task-config`). |

## Built-in Registered Tasks

Inspect all tasks at any time with:

```sh
cargo x tasks
```

| Task ID | Default Robot | Key Managers |
| --- | --- | --- |
| `Nabla-Mimic-Humanoid-Flat-v0` | `g1` | Standard tracking rewards/terminations + reset DR. Clean humanoid baseline (no torso-clearance kill). |
| `Nabla-Mimic-Humanoid-Push-v0` | `g1` | Inherits Flat + `EventMode::Interval` `PushRobot` (`UprightGrounded` gate, mean 2.0 s interval, `±0.45 m/s` horizontal impulse). Stripped automatically when `play = true` (eval/record). |
| `Nabla-Mimic-Beni-Stunts-v0` | `beni` | Inherits Flat + `TorsoClearancePenalty`, `SoftLandingAbsorption`, `TorsoClearance` failure termination, `joint_limit = -3.0`, and `256w x 32h` runner defaults. |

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

# 2. Evaluate on clean play=true env (interval pushes & sensor noise automatically stripped)
cargo x evaluate \
  --task Nabla-Mimic-Humanoid-Push-v0 \
  --robot g1 \
  --model runs/models/g1.json \
  --robot-config configs/robots/g1.toml \
  --data runs/data_omni14_only \
  --checkpoint runs/omni14_push_3000up/ckpt/20261212_224056/model_2999.bpk \
  --output runs/omni14_push_3000up/eval_check.json

# 3. Override with any custom ManagerBasedRlEnvCfg TOML file (every run writes env_cfg.resolved.toml)
cargo x train --task-config my_custom_env.toml --robot g1 --data ...
```
