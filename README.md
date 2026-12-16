# surprise-mimic

Train humanoid motion-tracking policies on Apple Silicon. This Rust port of NablaMimic uses Burn for policy learning and CubeCL for differentiable simulation on Metal. It supports multi-robot training across seven humanoids (`g1`, `rp1`, `rpo`, `dr02_std`, `dr02_pro`, `a3`, `pm01`) with per-robot TOML profiles and a unified external GMR motion retargeting pipeline. [Project site](https://xiaopengyoucode.github.io/surprise-mimic/) · [中文](README.md.zh) · [NablaMimic paper](https://arxiv.org/abs/2610.41654)

## Export a robot model

Each supported robot has a declarative profile in `configs/robots/<id>.toml` specifying its asset path, `com_body`, `foot_geoms`, per-joint PD gains (`kp`, `kv`), torque and friction caps, `action_scale`, `tracked_bodies`, and `default_pose`.

Place vendor MJCF or URDF assets under `assets/robots/` (kept untracked) and export the compiled `EngineModel` JSON and MuJoCo XML into `runs/models/`:

```sh
MUJOCO_DYNAMIC_LINK_DIR=/path/to/mujoco/lib \
  cargo run --release --features mujoco -p xtask -- \
  export --robot all --assets assets/robots --output runs/models
```

This writes `runs/models/<id>.json` and `runs/models/<id>.xml` for each robot.

## Prepare motion data with GMR

`surprise-mimic` does not vendor retargeting code or pre-retargeted third-party datasets. Generate 30 Hz reference motion CSVs externally with [YanjieZe/GMR](https://github.com/YanjieZe/GMR) from raw human mocap (for example, the [Ubisoft LAFAN1 BVH dataset](https://github.com/ubisoft/ubisoft-laforge-animation-dataset)).

Expected CSV format (one file per clip, no header, 30 Hz; `MotionLibrary` resamples 30 Hz to 50 Hz internally at load time):

```text
px, py, pz, qx, qy, qz, qw, j_0, ..., j_{nu-1}
```

- Root orientation uses `xyzw` quaternion order.
- Joint columns `j_0 .. j_{nu-1}` must follow the exact actuator joint order of `runs/models/<id>.json`.
- For the 40-clip LAFAN1 benchmark, match the filenames listed in [`crates/surprise-mimic/assets/lafan1_g1.txt`](crates/surprise-mimic/assets/lafan1_g1.txt).

Outline of the external GMR pipeline:

1. Create a standalone Python virtual environment outside this repository (`uv venv --python 3.12`) and install `mink`, `mujoco`, `numpy`, `scipy`, `qpsolvers`, `daqp`, and `YanjieZe/GMR` (`pip install -e . --no-deps`).
2. Load each raw `.bvh` clip with `general_motion_retargeting.utils.lafan1.load_bvh_file(bvh_path, format="lafan1")`.
3. Point GMR directly at `runs/models/<id>.xml` instead of a separate vendor XML so kinematic hierarchy, joint limits, and `qpos` ordering match the simulator with zero remapping.
4. Configure per-robot `human_scale_table` and `ik_match_table1`/`ik_match_table2`:
   - Scale leg and arm lengths from the robot's standing pelvis-to-ankle height (relative to LAFAN1's ~0.848 m leg height) and shoulder-to-wrist span.
   - Attach upper-leg and upper-arm orientation tasks to the distal-most hip and shoulder links (for example, `left_thigh_pitch_link` on `rpo`, where hip order is yaw, roll, pitch).
   - Check each forearm link's world rotation `xmat` at `q = 0` when setting forearm `rot_offset` (robots whose forearm points along `+X` with identity frame such as `g1`, `rp1`, `rpo`, `a3` use `[0.70710678, 0.70710678, 0, 0]`; robots whose forearm lies along local `-Z` such as `pm01` and `dr02` use `[-0.5, -0.5, 0.5, 0.5]`).
5. Warm-start frame 0 at the scaled human root pose, run GMR's two-stage `mink` + `daqp` IK across all 30 Hz frames, and run MuJoCo forward kinematics on `foot_geoms` to shift `root_pos[:, 2]` so stance soles sit at `z = 0`.
6. Normalize each clip's frame 0 to `(x, y) = (0, 0)` facing `+X` (`yaw = 0`), convert root quaternions from MuJoCo `wxyz` to CSV `xyzw`, and save to `runs/data_gmr_<id>/<clip>.csv`.

## Run a training update

Install stable Rust and the Xcode Command Line Tools on an Apple Silicon Mac. Run the commands from the repository root. Training prints the directory for each run.

```sh
cargo x train \
  --robot g1 \
  --model runs/models/g1.json \
  --robot-config configs/robots/g1.toml \
  --data runs/data_gmr_g1 \
  --worlds 2 --horizon 2 --regression-rows 4 --until-update 1
```

After one update, look for `training.jsonl` and `model_0.bpk` in `logs/ckpt/YYYYMMDD_HHMMSS/`. The timestamp is the local time at training startup. Set `--output DIR` to use a root other than `logs`. Swap `g1` for any other configured robot (`rp1`, `rpo`, `dr02_std`, `dr02_pro`, `a3`, `pm01`) with its matching model, TOML profile, and `runs/data_gmr_<id>` directory.

For a full run, omit `--worlds`, `--horizon`, `--regression-rows`, and `--until-update`. The defaults are 2,048 environments, 64 control steps per rollout window, 16,384 samples per actor regression step, and 24,000 updates. For unattended macOS runs, prefix the command with `caffeinate -dims` to prevent display sleep from throttling Metal GPU clocks. [LAFAN1 configuration](crates/surprise-train/assets/lafan1.toml)

Both `half-width` and `linear-frames` are enabled by default. The actor hidden widths are [1024, 512, 256, 128]. The policy uses frames 0, 3, 6 and 9 of the ten-frame reference and sensor histories. It folds piecewise-linear interpolation into the first-layer weights and trains the four-knot matrices directly. Use the same features to resume, evaluate or record a training checkpoint.

Training saves a full checkpoint every 500 iterations and at the last iteration on normal completion. Filenames use zero-based iteration indices. A 1,533-update run writes `model_0.bpk`, `model_500.bpk`, `model_1000.bpk`, `model_1500.bpk`, and `model_1532.bpk` in the run directory.

## Resume training

Pass any `model_*.bpk` to `--resume` to restore the live and EMA actors, critic, optimizers, reset sampler, seed, training dimensions, elapsed time, and completed update count. The trainer resets the environments and draws fresh starting frames. This command resumes after the first update and stops after the second.

```sh
# Replace the timestamp with the one printed at training startup.
run=logs/ckpt/20261208_093000
cargo x train --robot g1 --model runs/models/g1.json \
  --robot-config configs/robots/g1.toml --data runs/data_gmr_g1 \
  --resume "$run/model_0.bpk" --until-update 2
```

To start a new run from the saved EMA weights, pass the same file to `--init-policy`.

## Evaluate a policy

Pass a model checkpoint to `evaluate` or `record` to run the FP32 EMA policy. The evaluator starts each clip at its first frame and writes the tracked step count and normalized return to JSON.

```sh
cargo x evaluate --robot g1 --model runs/models/g1.json \
  --robot-config configs/robots/g1.toml --data runs/data_gmr_g1 \
  --checkpoint "$run/model_0.bpk" --output "$run/scores.json"
```

## Workspace

| Crate | Responsibility |
| --- | --- |
| [`surprise-lab`](crates/surprise-lab) | Unified manager-based RL environment (`ManagerBasedRlEnv`), typed task configs (`LocomotionVelocityEnvCfg`), 9 peer runtime managers, `TermRegistry`, built-in `mdp::*` terms, and procedural terrain |
| [`surprise-mimic`](crates/surprise-mimic) | Motion-tracking task plugin (`TrackingEnvCfg`, `MotionCommand`, `mimic::*` MDP terms, `MotionLibrary`, ONNX base controller, and `Surprise-Mimic-*` presets) |
| [`surprise-train`](crates/surprise-train) | Unified on-policy BPTT runner, task registry, model export, checkpoints, evaluation, and rollout recording |
| [`surprise-po`](crates/surprise-po) | Burn actor/critic networks (`MimicDualStream`, `FeedForward`, `Recurrent`), action-target regression, and Burnpack checkpoints |
| [`surprise-engine`](crates/surprise-engine) | Multi-robot differentiable CubeCL Metal physics solver (`ForestEngine`) and generic kinematics |
| [`surprise-model`](crates/surprise-model) | Canonical `EngineModel`, MuJoCo MJCF/URDF importer, capability checks, ONNX loader, and TOML robot profiles |
| [`surprise-layout`](crates/surprise-layout) | Articulated tree topology, constant buffer layouts, and sparse Cholesky schedules |
| [`surprise-codegen`](crates/surprise-codegen) | Per-model CubeCL solver and constant/layout module code generation (`.rs`) |
| [`surprise-sim`](crates/surprise-sim) | Float64 CPU reference dynamics, contacts, constraints, and IFT adjoints |
| [`surprise-random`](crates/surprise-random) | Deterministic JAX-compatible Threefry PRNG keys for policy initialization and sampling |

Run `cargo test --locked --workspace` for the workspace tests. The Rust source is available under Apache-2.0. [License](LICENSE) · [Third-party notices](NOTICE)

## Sources

- NablaMimic describes training a humanoid policy by differentiating through the simulator. [Paper](https://arxiv.org/abs/2610.41654) · [Upstream code](https://github.com/sailab-ai/NablaMimic)
- NablaPO uses simulator gradients to compute action targets for policy regression. [Paper](https://arxiv.org/abs/2611.39503) · [Upstream code](https://github.com/sailab-ai/NablaPO)
- NablaEngine provides the dynamics and adjoint algorithms adapted here. [Upstream code](https://github.com/sailab-ai/NablaEngine)
- GMR (General Motion Retargeting) retargets raw human mocap onto humanoid skeletons. [Upstream code](https://github.com/YanjieZe/GMR)
- Burn provides tensors and autodiff. CubeCL compiles and runs the Rust GPU kernels. [Burn](https://github.com/tracel-ai/burn) · [CubeCL](https://github.com/tracel-ai/cubecl)

## Cite

`surprise-mimic` is the Rust port. Cite the upstream work for the motion-tracking method, policy optimizer, and differentiable simulator.

- NablaMimic describes the motion-tracking method. [Paper](https://arxiv.org/abs/2610.41654) · [Upstream citation](https://github.com/sailab-ai/NablaMimic#-citation)
- NablaPO describes the policy optimizer. [Paper](https://arxiv.org/abs/2611.39503) · [Upstream citation](https://github.com/sailab-ai/NablaPO#-citation)
- NablaEngine provides the differentiable physics engine. [Upstream software citation](https://github.com/sailab-ai/NablaEngine#citation)

```bibtex
@article{lu2026nablamimic,
  title   = {$\nabla$Mimic: Ultra-Efficient Humanoid Control with Differentiable Simulation},
  author  = {Lu, Weyl and Chen, Yubei},
  journal = {arXiv preprint arXiv:2610.41654},
  year    = {2026}
}

@article{lu2026nablapo,
  title   = {$\nabla$PO: Ultra-Efficient Policy Optimization Through Environment Gradients},
  author  = {Lu, Weyl and Zhu, Gao and Lai, Weijie and Xia, Zaishuo and Chen, Yubei},
  journal = {arXiv preprint arXiv:2611.39503},
  year    = {2026}
}

@software{nablaengine,
  title  = {NablaEngine: fast and exact differentiable physics simulation for embodied AI},
  author = {Lu, Weyl and Zhu, Gao and Yao, Shaoxiong and Chen, Yubei and {The NablaEngine contributors}},
  year   = {2026},
  url    = {https://github.com/sailab-ai/NablaEngine}
}
```
