# surprise-mimic

Train a Unitree G1 motion-tracking policy on Apple Silicon. This Rust port of NablaMimic uses Burn for policy learning and CubeCL for differentiable simulation on Metal. A single policy trains on 40 LAFAN1 clips retargeted to the G1. [Project site](https://xiaopengyoucode.github.io/surprise-mimic/) · [中文](README.md.zh) · [NablaMimic paper](https://arxiv.org/abs/2610.41654)

## Run a training update

Install stable Rust, the Xcode Command Line Tools, and `curl` on an Apple Silicon Mac. Run the commands from the repository root. Training prints the directory for each run.

```sh
cargo x prepare --data data
cargo x train --data data \
  --worlds 2 --horizon 2 --regression-rows 4 --until-update 1
```

`prepare` downloads any missing G1-retargeted CSVs. After one update, look for `training.jsonl` and `model_0.bpk` in `logs/ckpt/YYYYMMDD_HHMMSS/`. The timestamp is the local time at training startup. Set `--output DIR` to use a root other than `logs`. [Motion files](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/tree/07ff8845a94d59d4195a8ac04fe918d4e6338239/g1) · [Motion file list](crates/nabla-mimic/assets/lafan1_g1.txt)

For a full run, omit `--worlds`, `--horizon`, `--regression-rows`, and `--until-update`. The defaults are 2,048 environments, 64 control steps per rollout window, 16,384 samples per actor regression step, and 24,000 updates. [LAFAN1 configuration](crates/nabla-train/assets/lafan1.toml)

Both `half-width` and `linear-frames` are enabled by default. The actor hidden widths are [1024, 512, 256, 128]. The policy uses frames 0, 3, 6 and 9 of the ten-frame reference and sensor histories. It folds piecewise-linear interpolation into the first-layer weights and trains the four-knot matrices directly. Use the same features to resume, evaluate or record a training checkpoint.

Training saves a full checkpoint every 500 iterations and at the last iteration on normal completion. Filenames use zero-based iteration indices. A 1,533-update run writes `model_0.bpk`, `model_500.bpk`, `model_1000.bpk`, `model_1500.bpk`, and `model_1532.bpk` in the run directory.

## Resume training

Pass any `model_*.bpk` to `--resume` to restore the live and EMA actors, critic, optimizers, reset sampler, seed, training dimensions, elapsed time, and completed update count. The trainer resets the environments and draws fresh starting frames. This command resumes after the first update and stops after the second.

```sh
# Replace the timestamp with the one printed at training startup.
run=logs/ckpt/20261208_093000
cargo x train --data data --resume "$run/model_0.bpk" --until-update 2
```

To start a new run from the saved EMA weights, pass the same file to `--init-policy`.

## Evaluate a policy

Pass a model checkpoint to `evaluate` or `record` to run the FP32 EMA policy. The evaluator starts each clip at its first frame and writes the tracked step count and normalized return to JSON.

```sh
cargo x evaluate --data data \
  --checkpoint "$run/model_0.bpk" --output "$run/scores.json"
```

## Workspace

| Crate | Responsibility |
| --- | --- |
| [`nabla-engine`](crates/nabla-engine) | G1 contact dynamics, kinematics, and their adjoints in CubeCL |
| [`nabla-mimic`](crates/nabla-mimic) | Reference motions, observations, rewards, and termination |
| [`nabla-po`](crates/nabla-po) | Burn actor and critic, action-target regression, and Burnpack weights |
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
