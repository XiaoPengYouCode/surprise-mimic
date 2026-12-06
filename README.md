# surprise-mimic

Train a Unitree G1 motion-tracking policy on Apple Silicon. This Rust port of NablaMimic uses Burn for policy learning and CubeCL for differentiable simulation on Metal. A single policy trains on 40 LAFAN1 clips retargeted to the G1. [Project site](https://xiaopengyoucode.github.io/surprise-mimic/) · [中文](readme.md.zh) · [NablaMimic paper](https://arxiv.org/abs/2610.41654)

## Run a training update

Install stable Rust, the Xcode Command Line Tools, and `curl` on an Apple Silicon Mac. Run the commands from the repository root and use a new output directory for each training run.

```sh
cargo run --release -p nabla-train --bin nabla -- prepare --data data
cargo run --release -p nabla-train --bin nabla -- train --data data \
  --output runs/g1-smoke --worlds 2 --horizon 2 --regression-rows 4 --until-update 1
```

`prepare` downloads any missing G1-retargeted CSVs. After one update, look for `training.jsonl`, `ckpt/full_000001/`, and `ckpt/actor_000001.npz` in `runs/g1-smoke`. [Motion files](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/tree/07ff8845a94d59d4195a8ac04fe918d4e6338239/g1) · [Motion file list](crates/nabla-mimic/assets/lafan1_g1.txt)

For a full run, omit `--worlds`, `--horizon`, `--regression-rows`, and `--until-update`. The defaults are 2,048 environments, 64 control steps per rollout window, 16,384 samples per actor regression step, and 24,000 updates. [LAFAN1 configuration](crates/nabla-train/assets/lafan1.toml)

The optional `half-width` feature halves the actor hidden widths. Independently, `linear-frames` uses frames 0, 3, 6 and 9 of the ten-frame reference and sensor histories. It folds piecewise-linear interpolation into the first-layer weights and trains the four-knot matrices directly. Use the same features to resume, evaluate or record a training checkpoint. Deployment exports accept standard ten-frame inputs.

```sh
cargo run --release -p nabla-train --bin nabla --features half-width,linear-frames -- \
  train --data data --output runs/g1-hour --seed 42 --checkpoint-seconds 300,600,1200,1800,3600
```

The command saves a full checkpoint under `milestones/<seconds>s/ckpt/` after the first completed update at or beyond each deadline. Timing covers cumulative training updates and excludes saving. Training stops at the final deadline.

## Resume training

To start a new run from a saved actor, pass `--init-policy path/to/actor.npz` to `train`. Both the live actor and its EMA start with those weights. The critic, optimizers, and environments start fresh, and the first update is numbered 1.

A `full_*` checkpoint restores the policy and value networks, optimizers, reset sampler, and training progress. On resume, the sampler draws new starting frames and the trainer resets every environment, including its sensor noise key. All data needed to resume is in `training.bpk`. The Burnpack header stores the seed, training counters, elapsed time, and training dimensions as typed scalars. Resuming requires this scalar format. Pass the file or its containing `full_*` directory to `--resume`. The command below uses the saved training dimensions and stops after update 2.

```sh
cargo run --release -p nabla-train --bin nabla -- train --data data \
  --resume runs/g1-smoke/ckpt/full_000001 --output runs/g1-resumed --until-update 2
```

## Evaluate a policy

Use an `actor_*.npz` checkpoint to evaluate the FP32 exponential-moving-average actor. The evaluator starts each clip at its first frame and writes the tracked step count and normalized return to JSON.

```sh
cargo run --release -p nabla-train --bin nabla -- evaluate --data data \
  --checkpoint runs/g1-resumed/ckpt/actor_000002.npz --output runs/g1-resumed/scores.json
```

### Evaluate with MuJoCo Warp

For an independent physics evaluation, create a Python 3.13 environment and build the patched MuJoCo Warp tree. The pinned NablaPO setup script applies and verifies the patches. [Setup script](https://github.com/sailab-ai/NablaPO/blob/55ba53a86121ddcceec908cc233bd3335ce92a48/src/nablapo/cli/setup_warp.py)

```sh
python3.13 -m venv upstream/warp-venv
source upstream/warp-venv/bin/activate
python -m pip install 'mujoco==3.17.0' 'warp-lang==1.18.0' 'numpy>=2.2'
git clone https://github.com/sailab-ai/NablaPO upstream/nablapo-oracle
git -C upstream/nablapo-oracle checkout --detach 55ba53a86121ddcceec908cc233bd3335ce92a48
python upstream/nablapo-oracle/src/nablapo/cli/setup_warp.py upstream/mujoco-warp-oracle --no-install
python -m pip install --no-deps ./upstream/mujoco-warp-oracle

PYO3_PYTHON="$VIRTUAL_ENV/bin/python" \
  cargo run --release -p nabla-train --bin nabla --features warp-oracle -- \
  evaluate --physics warp-cpu --data data \
  --checkpoint runs/g1-resumed/ckpt/actor_000002.npz \
  --output runs/g1-resumed/warp-scores.json
```

## Workspace

| Crate | Responsibility |
| --- | --- |
| [`nabla-engine`](crates/nabla-engine) | G1 contact dynamics, kinematics, and their adjoints in CubeCL |
| [`nabla-mimic`](crates/nabla-mimic) | Reference motions, observations, rewards, and termination |
| [`nabla-po`](crates/nabla-po) | Burn actor and critic, action-target regression, and policy export |
| [`nabla-train`](crates/nabla-train) | Data preparation, training, checkpoints, and evaluation |

Run `cargo test --locked --workspace` for the workspace tests. The Rust source is available under Apache-2.0. [License](LICENSE) · [Third-party notices](NOTICE)

## Sources

- NablaMimic describes training a humanoid policy by differentiating through the simulator. [Paper](https://arxiv.org/abs/2610.41654) · [Upstream code](https://github.com/sailab-ai/NablaMimic)
- NablaPO uses simulator gradients to compute action targets for policy regression. [Paper](https://arxiv.org/abs/2611.39503) · [Upstream code](https://github.com/sailab-ai/NablaPO)
- NablaEngine provides the G1 dynamics and adjoint algorithms adapted here. [Upstream code](https://github.com/sailab-ai/NablaEngine)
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
