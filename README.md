# surprise-mimic

A Rust implementation of SAIL Lab’s NablaMimic for the Unitree G1. One policy learns to track 40 G1-retargeted LAFAN1 clips. The five films on the project site show the policy at update 2,000. [Watch the motions](https://xiaopengyoucode.github.io/surprise-mimic/) · [中文](readme.md.zh) · [Upstream NablaMimic](https://github.com/sailab-ai/NablaMimic)

## NablaMimic on Metal

At each control step, the actor reads the robot’s history and a ten-frame motion reference. NablaEngine simulates contact and computes gradients on Metal. The Rust implementation of NablaPO uses those gradients to construct action targets and fit the policy. Each update covers 64 control steps in 2,048 environments. The training schedule runs for 24,000 updates. [Training configuration](crates/nabla-train/assets/lafan1.toml) · [NablaEngine](https://github.com/sailab-ai/NablaEngine/tree/8050a65daa71fbbcfe84b1b74d85443c2db960fa) · [NablaPO](https://github.com/sailab-ai/NablaPO/tree/55ba53a86121ddcceec908cc233bd3335ce92a48)

### Train

Use an Apple Silicon Mac with Rust stable, Xcode Command Line Tools, and curl. From the workspace root, build the trainer and fetch the motion clips. The prepare command checks each CSV against a pinned SHA-256 digest. The example starts a fresh run with the same seed and chunk size as the 16 GB Apple M5 experiment. Choose a new output directory for each run.

```sh
cargo build --locked --release -p nabla-train --features fast-metal
target/release/nabla prepare --data data
target/release/nabla train --data data --seed 0 --chunk-rows 4096 --output runs/g1-seed0
```

The trainer writes one record per update to `training.jsonl`. It exports the averaged actor as `ckpt/actor_NNNNNN.npz` every 250 updates. A `ckpt/full_NNNNNN/` checkpoint also holds the optimizer, simulation state and random streams. To continue a stopped run, select its newest full checkpoint.

```sh
latest=$(find runs/g1-seed0/ckpt -type d -name 'full_*' | sort | tail -n 1)
target/release/nabla train --data data --resume "$latest" --chunk-rows 4096 --output runs/g1-resumed
```

### Evaluate a checkpoint

The evaluator starts each of the 40 reference clips at its first frame. It writes per-clip tracking times and normalized returns to JSON.

```sh
target/release/nabla evaluate --physics metal --device metal --data data \
  --checkpoint runs/g1-seed0/ckpt/actor_002000.npz --output runs/g1-seed0/metal-2000.json
```

The optional MuJoCo Warp evaluator uses the upstream nominal physics model. On macOS, activate a Python 3.13 virtual environment and keep it active while running the evaluator.

```sh
git clone --depth 1 --branch v0.1.0 https://github.com/sailab-ai/NablaPO upstream/NablaPO
python -m pip install 'mujoco==3.17.0' 'warp-lang==1.18.0' 'numpy>=2.2'
python upstream/NablaPO/src/nablapo/cli/setup_warp.py upstream/mujoco_warp --no-install
python -m pip install --no-deps ./upstream/mujoco_warp
PYO3_PYTHON="$VIRTUAL_ENV/bin/python" cargo build --release --locked --target-dir target/warp -p nabla-train --features warp-oracle
target/warp/release/nabla evaluate --physics warp-cpu --device cpu --data data \
  --checkpoint runs/g1-seed0/ckpt/actor_002000.npz --output runs/g1-seed0/warp-2000.json
```

## Measurements

For each film, the FP32 actor at update 2,000 controls a G1 in MuJoCo Warp on CPU. The trial starts at the first reference pose with its reference velocity. It continues until the reference ends or the evaluator detects tracking failure. The silver robot shows the policy and the translucent blue robot shows the synchronized LAFAN1 target. They share the same world coordinates and camera. The films include the terminal pose before the closing fade. All five trials reached the final reference frame. World-space root position RMS errors ranged from 14.0 cm for running to 42.8 cm for walking. The results give the tracking time, reference duration and stop reason for each motion. [Download the actor](https://github.com/XiaoPengYouCode/surprise-mimic/releases/download/nablamimic-2000/actor_002000.npz) · [Film measurements](site/media/motions/rollouts.json)

On the 16 GB M5, training updates 1,981 through 2,000 took a median of 29.80 seconds each. Across the 20 updates the trainer processed 4,895 environment steps per second. [Timing samples](site/media/motions/rollouts.json) · [Earlier NablaMimic experiments](site/nabla-results.json)

## Workspace

| Crate | Responsibility |
| --- | --- |
| [nabla-engine](crates/nabla-engine) | G1 contact dynamics, Metal kernels and adjoints |
| [nabla-mimic](crates/nabla-mimic) | Motion references, observations, rewards and termination |
| [nabla-po](crates/nabla-po) | Actor, critic, action targets, optimizers and policy export |
| [nabla-train](crates/nabla-train) | Data preparation, training, checkpoints and evaluation |

Run `cargo test --locked --workspace` for the default test suite. The Rust code uses Apache-2.0. Upstream terms apply to the G1 assets and LAFAN1 source motions. Motion data and training checkpoints live outside Git. [License](LICENSE) · [Third-party notices](NOTICE)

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
