# surprise-mimic

Train a Unitree G1 to track all 40 G1-retargeted LAFAN1 motions in Rust. NablaMimic differentiates through contact dynamics on Metal. SuperMimic learns a dynamics model from Nexus transitions and trains the policy on imagined trajectories.

[Project site](https://xiaopengyoucode.github.io/surprise-mimic/) · [中文](readme.md.zh) · [SuperMimic paper](https://arxiv.org/pdf/2610.28480)

## NablaMimic on Metal

The same workspace also trains the Unitree G1 with differentiable contact physics. The Rust `nabla-po` crate implements PODS action-target regression, Muon, Nesterov Adam, TD(λ) and policy averaging. Both the optimizer and the training loop run in-process. `nabla-engine` dispatches the upstream G1 Metal physics and adjoint kernels. `nabla-mimic` builds the ten-frame observations and scores the motions. [Upstream release and configuration](https://github.com/sailab-ai/NablaMimic/tree/9d6bf3a86fb99940f46ef9f3b696b306b6fd7262)

```sh
cargo build --release --locked -p nabla-train --features fast-metal
target/release/nabla prepare --data data
target/release/nabla train --data data --output runs/nabla-seed0 --chunk-rows 4096
target/release/nabla evaluate --physics metal --data data \
  --checkpoint runs/nabla-seed0/ckpt/actor_000250.npz --output runs/nabla-seed0/metal-250.json
```

For a bounded comparison from the same full checkpoint, add `--until-update N` to save and exit after absolute update N. The `fast-metal` build fuses LayerNorm and SiLU, clips the action cotangents on the GPU, and allocates the physics tapes at their exact size. On eligible M5 BF16 matrix shapes it uses Metal tensor operations. Other shapes use Candle’s matrix kernels.

The release uses 2,048 environments, 64 control steps per window and 24,000 updates. Each update includes eight policy regression batches of 16,384 and 20 critic updates. The optimizer defaults to 1,024 rows per chunk. The command above uses 4,096 on a 16 GB M5. From the same update-12 checkpoint, the original implementation took 77.4 and 72.0 s. The optimized run took 14.4 and 14.0 s for the same two updates. [Per-phase timings and conditions](site/nabla-results.json) A full checkpoint contains the optimizer, all environments and random streams. Resume it with `train --resume runs/nabla-seed0/ckpt/full_001000 --output runs/nabla-continued --chunk-rows 4096`. Its `deployment/` directory contains an averaged policy and a weight digest readable by the upstream NumPy loader.

In a separate crossover from update 51, the synchronous trainer took a median of 32.08 s per update. A one-worker CPU prefetch queue took 32.31 s. The checkpoint tensors and random streams agreed bit for bit. The 64 per-step termination reads waited a median of 7.26 s per update, including the GPU work needed to produce the flags. [Timing data](site/nabla-results.json) · [Prefetch experiment](https://github.com/XiaoPengYouCode/surprise-mimic/tree/experiment/cpu-prefetch)

Keeping frame indices, resets and sensor seeds on Metal replaced 64 per-step termination reads with one metadata transfer at the end of the window. Across six updates per configuration from checkpoint 85, median time rose from 20.78 to 22.62 s. Peak process footprint rose from 8.71 to 11.61 GiB. Both paths produced identical checkpoint tensors and random streams. The training command above uses the faster synchronous path. [Device-window experiment](https://github.com/XiaoPengYouCode/surprise-mimic/tree/experiment/device-window)

The published full-clip metric uses nominal MuJoCo Warp physics, a deterministic FP32 actor and the velocity at each tracked body’s origin. The optional Warp CPU evaluator on macOS needs Python 3.13, MuJoCo 3.17.0 and Warp 1.18.0. With the virtual environment active, install the patched Warp package and build the evaluator as follows.

```sh
git clone --depth 1 --branch v0.1.0 https://github.com/sailab-ai/NablaPO upstream/NablaPO
python -m pip install 'mujoco==3.17.0' 'warp-lang==1.18.0' 'numpy>=2.2'
python upstream/NablaPO/src/nablapo/cli/setup_warp.py upstream/mujoco_warp --no-install
python -m pip install --no-deps ./upstream/mujoco_warp
PYO3_PYTHON="$VIRTUAL_ENV/bin/python" cargo build --release --locked --target-dir target/warp -p nabla-train --features warp-oracle
target/warp/release/nabla evaluate --physics warp-cpu --device cpu --data data \
  --checkpoint runs/nabla-seed0/ckpt/actor_000250.npz --output runs/nabla-seed0/warp-250.json
```

This command runs the FP32 actor, motion tracking and Warp physics on the CPU. Set `CANDLE_NUM_THREADS=1` and `RAYON_NUM_THREADS=1` to use one worker while Metal trains the next policy.

To evaluate checkpoints while training, keep the Warp virtual environment active and pass its evaluator to the Metal trainer.

```sh
target/release/nabla train --data data --output runs/nabla-scored --chunk-rows 4096 \
  --cpu-evaluator target/warp/release/nabla
```

One CPU worker scores a saved policy while Metal trains the next one. If the worker is busy, the trainer skips intermediate evaluations. It waits for the final checkpoint’s report before exiting. Reports are written to `runs/nabla-scored/scores/warp-NNNNNN.json`. The highest-scoring actor is saved as `scores/best.npz`.

Two Metal training updates and a full 40-clip CPU evaluation took 69.58 s on average when run in sequence and 34.52 s when run together. Both runs used the update-130 training checkpoint and evaluated the same frozen update-14 actor. Four runs in serial/parallel/parallel/serial order produced identical evaluation files and training state. [Paired timings](site/nabla-results.json)

The authors report a full-clip return of 0.866 in 4.4 minutes and a plateau of 0.937 for their released configuration on an RTX PRO 6000. The training sampler in this port uses a Rust random stream. Individual trajectories differ from JAX. Motion data and trained weights stay outside the source repository. [Published results](https://sailab.ai/nablamimic/) · [Upstream policy distribution](https://github.com/sailab-ai/NablaPO/blob/55ba53a86121ddcceec908cc233bd3335ce92a48/docs/policy.md#L16-L18)

## Prepare SuperMimic

Install Rust, Git and curl. On Apple Silicon, install the Xcode Command Line Tools. The GPU build uses the Nexus shader toolchain. [Nexus](https://github.com/dimforge/nexus)

```sh
cargo install --locked cargo-gpu --version 0.10.0
rustup toolchain install nightly-2026-07-03 --profile minimal --component rust-src,rustc-dev,llvm-tools-preview
cargo run --locked -p xtask -- prepare
```

Run commands from the workspace root. Preparation verifies the Git object ID of every motion and fetches the G1 model at a pinned revision. It stores the 90.5 MB of CSVs in `data/` and the model under `upstream/`. The loader resamples the reference from 30 Hz to 50 Hz before computing velocities. [LAFAN1 G1 data](https://huggingface.co/datasets/wty-yy/LAFAN1_g1/tree/840e95946493900770f1259d23995fee6b8032c2/g1)

## Train

Table A.5 specifies 4,096 environments, 1,000 replay rows per environment and 320,000 collection iterations. The training command uses that schedule. The released Python runner defaults to 1,000,000 iterations. The authors measured wall time on an 80 GB H100. [Paper](https://arxiv.org/pdf/2610.28480v3) · [Upstream runner](https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/runners/supermimic_runner.py#L65)

Inspect the replay size and sample counts before starting a run.

```sh
cargo build --release --locked -p mimic-train --no-default-features --features metal-graph
target/release/surprise-mimic preflight
mkdir -p runs
model=upstream/mjlab_research/src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml
target/release/surprise-mimic train --model "$model" --motions data --output runs/lafan1 \
  --actor-chunk 128 --world-chunk 256
```

On Apple Silicon, the Rust trainer uses MPSGraph for eight-step world-model training and four-step policy segments. Gradients from all eight segments contribute to each 32-step policy update. Candle computes tracking rewards, critic targets and optimizer updates. The Metal networks and optimizer states use FP32. The compiled path was tested on macOS 26.6. Upstream enables bfloat16 autocast for the actor and learned dynamics on CUDA. [Upstream training code](https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/learners/policy_learner.py#L100-L110)

The verified GPU configuration is Apple Silicon with Metal. For a CUDA build, configure the driver, CUDA toolkit and Khal’s LLVM prerequisites, run `cargo install --locked cargo-cuda --version 0.1.3` followed by `cargo cuda install`, then build with `--no-default-features --features cuda`. [Khal CUDA setup](https://github.com/dimforge/khal/blob/b36d60c3fe9254f5637e9a36bc7fb070bb4b6d4f/README.md#cargo-cuda-required-for-cuda--ptx)

The output directory must be new. The seed controls sampling. On Metal, repeated runs of the same executable can diverge after ground contact even with deterministic sorting enabled. `--warm-start` restores the networks, their optimizer states, the learning-rate schedule and reset sampler into a new run. The simulator and replay start fresh. `--actor-chunk` and `--world-chunk` control how many samples share an autodiff graph. The optimizer accumulates their gradients before applying one logical batch update.

Nexus holds each action across four 5 ms physics steps and refreshes contacts at each step. The motion encoder reads ten reference frames, spaced five control steps apart. The decoder combines the 32-dimensional motion code with ten frames of proprioception. The generalized-coordinate model predicts changes in joint and base velocities. Forward kinematics reconstructs the tracked links for the reward. The critic uses generalized advantage estimation. For the optimizer and rollout length, this profile uses Adam from Table A.5 and scores eight predictions from nine consecutive states as in Equation 1. The upstream code at the pinned revision scores seven predictions from eight stored states. [Paper](https://arxiv.org/pdf/2610.28480) · [Upstream world-model learner](https://github.com/HybridRobotics/supermimic/blob/5fb92297ab4fe3d86629d9f0c635334791bb0d5f/src/supermimic/learners/wm_learner.py#L145-L173)

## Evaluate

The trainer saves the first full optimizer update, then saves at completed iteration boundaries every 1,000 iterations or 15 minutes. By default it evaluates every 4,000 iterations and retains the best checkpoint plus the two most recent. Use a saved actor to track each clip from its first frame with fixed friction and without sensor noise. Divide the sum of earned rewards by 0.1 times the number of reference transitions. An early termination leaves the denominator unchanged. This implementation fixes foot friction at 1.0, following Appendix F.1. Figure 4 does not specify a separate coefficient. The JSON report includes the score and step count for every clip.

```sh
target/release/surprise-mimic evaluate --model "$model" --motions data \
  --checkpoint runs/lafan1/step-320000 --output runs/lafan1/evaluation.json
```

On the 40 LAFAN1 clips, the authors report a mean normalized return of 0.8331 after 1.19272 H100 hours and 0.8661 at the final measurement after 2.98771 hours. Both values come from the plotting data for Figure 4(a) in `sections/results.tex`. This repository has no verified converged checkpoint yet. [Paper](https://arxiv.org/pdf/2610.28480v3) · [Figure source](https://arxiv.org/src/2610.28480v3)

On a 16 GB Apple M5, training started from random weights at commit `4cffa30`. The last log entry in the first four hours recorded 620 collection iterations and 2,539,520 Nexus simulator transitions. Of 16 checkpoints evaluated on all 40 clips, iteration 493 scored highest at 0.0106. It tracked an average of 4.48 seconds and completed 0 of 40 clips. The last evaluated checkpoint, iteration 605, scored 0.0081. Figure 4(a) gives H100 wall time and return for each point. The authors did not publish the corresponding collection iterations. [Checkpoint scores and per-clip results for iteration 493](site/results.json) · [Training revision](https://github.com/XiaoPengYouCode/surprise-mimic/tree/4cffa3023141adbd24d0324922967c9abd4295f0)

## Verify

Run the math and runner tests on a CPU with `KHAL_SKIP_SPIRV=1 cargo test --locked --workspace --no-default-features --features mimic-train/cpu`. The environment variable skips compilation of GPU shaders for the CPU build.

After preparing the assets, run these additional checks on an Apple Silicon Mac.

```sh
cargo test --locked --workspace --features mimic-gencoord/metal,mimic-learn/metal
cargo test --locked -p mimic-gencoord --test g1 -- --ignored
cargo test --locked -p mimic-nexus --test g1 -- --ignored
cargo test --release --locked -p mimic-train --features metal-graph -- --ignored --test-threads=1
```

The Rust port follows [Hybrid Robotics SuperMimic](https://github.com/HybridRobotics/supermimic/tree/5fb92297ab4fe3d86629d9f0c635334791bb0d5f) and its [mjlab research fork](https://github.com/HybridRobotics/mjlab_research/tree/379c55e88b1dec73f93943e524a879b2ebbf45c5). The source code uses the [Apache License 2.0](LICENSE). Robot assets and motion data retain their upstream terms.
