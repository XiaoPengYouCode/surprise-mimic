# Multi-robot status — 2026-12-09

Worktree: `/Users/flamingo/.local/share/opencode/worktree/d090f1/multi-robot`
Branch: `multi-robot` (based on `8a483fe`)

## Decisions

- The 50-step target means **50 training updates**, not a forward-only smoke test.
- Non-G1 robots must use the **Rust Burn/CubeCL differentiable engine**. MuJoCo is not an accepted training backend.
- Run the robots whose assets can actually be integrated; document the rest as blocked instead of fabricating results.

## Result in one line

**G1 is the only robot that can run 50 training updates today.** PM01, RPO/RP1, A3, and DR02 all have public model assets, but the current engine is a compile-time G1 instantiation. Porting one robot is a 5–14 week engineering task, not a config change.

## What was delivered

| Item | Status | Location |
| --- | --- | --- |
| New worktree | Done | `multi-robot` worktree |
| G1 50-update baseline | **Done, real run** | `runs/50up/ckpt/20261209_164151/` |
| `RobotSpec` seam in the motion layer | Done, G1 behavior preserved | `crates/nabla-mimic/src/robot.rs`, `model.rs`, `task.rs`, `motion.rs` |
| Workspace tests | Passed | `cargo test --locked --workspace` |
| PM01 / RPO / RP1 assets | Fetched and XML-validated | `assets/robots/{pm01,rpo,rp1}/` |
| A3 / DR02 assets | Fetched and XML-validated | `assets/robots/{a3,dr02}/` |
| Engine port analysis | Done | `docs/multi-robot/engine-port-analysis.md` |
| Asset inventory | Done | `docs/multi-robot/assets.md` |
| A3/DR02 sourcing report | Done | `docs/multi-robot/missing-models.md` |
| RobotSpec notes | Done | `docs/multi-robot/robot-spec.md` |

## G1 50-update baseline

Command:

```sh
target/release/xtask train --data data --until-update 50 --output runs/50up --seed 42
```

| Metric | Value |
| --- | ---: |
| Updates | 50 |
| Environment steps | 6,553,600 |
| Wall time | 469.6 s (7.8 min) |
| Mean update time | 9.39 s |
| Reward, update 1 → 50 | 0.0360 → 0.0458 |
| Actor loss, update 1 → 50 | −2.040 → −3.662 |
| Critic loss, update 1 → 50 | 0.2153 → 0.2121 |
| Checkpoints | `model_0.bpk`, `model_49.bpk` |

This is a short baseline, not a converged policy. It proves the training loop, Metal kernels, checkpointing, and data path work end to end.

## Robot asset matrix

| Robot | Actuated DoF | Public description | License | Can run 50 updates today? |
| --- | ---: | --- | --- | --- |
| Unitree G1 | 29 | Embedded | BSD-3-Clause (Unitree) | **Yes** |
| EngineAI PM01 | 24 | URDF only | **Not stated** | No — engine port + missing MJCF/contacts |
| RoboParty RPO | 23 | URDF + MJCF | CERN-OHL-W-2.0 | No — engine port |
| RoboParty RP1 | 28 (24-DoF variant) | URDF + MJCF | **Not stated** | No — engine port |
| AgiBot A3 | 31 | URDF + MJCF + STL | Mulan PSL v2 | No — engine port |
| DEEP Robotics DR02 Standard | 21 | URDF + MJCF + USD | BSD-3-Clause | No — engine port |
| DEEP Robotics DR02 Pro | 31 | URDF + MJCF + USD | BSD-3-Clause | No — engine port |

Notes:

- The user's `DR2` is **DR02**; `PB01` is almost certainly **PM01** (EngineAI, not DEEP Robotics).
- A3 and DR02 are not missing. Both vendors publish simulation models; earlier assumptions were stale.
- PM01 and the RP1 description repository do not declare a license. Do **not** redistribute those files until clarified.
- Meshes are not vendored. The XML/URDF files reference relative mesh paths; fetch meshes separately for rendering or MuJoCo compilation.

## Why non-G1 training is blocked

The engine is not a runtime-generic MuJoCo solver:

- `MODEL_WORDS` is a 2,889-word G1 constants blob, bit-identical to the deleted `g1.metal.in` arrays plus the deleted `build.rs` topology tables.
- `kernels.rs` bakes G1 shape constants: `qpos 36`, `qvel 35`, `29` actuators, `31` bodies, `34` geoms, `502` candidate pairs, `64` contacts, `16` contact support, `12` ancestors, `RECORD 1472`.
- The Cholesky factor/solve and tree adjoint are unrolled per G1 topology.
- The generator that produced the upstream model constants (`nablaengine.metal.ffi_source` / `to_metal.py`) is not vendored, and GitHub clone/API access is unavailable in this environment.
- Motion data is exactly 40 LAFAN1 CSVs retargeted to G1; other robots need retargeting and task retuning.

Estimated port effort from `docs/multi-robot/engine-port-analysis.md`:

| Path | Effort | What it preserves |
| --- | ---: | --- |
| RPO padded to G1's 31-body / 29-hinge tree with locked dummy joints | 5–9 weeks | Existing layout, policy dims, and kernel constants; regenerate `MODEL_WORDS` and kinematics |
| PM01 native tree | 8–14 weeks | Correct 24-DoF behavior; requires new Cholesky/tree code and policy shapes |
| A3 / DR02 | Similar or larger | 21–31 DoF, different contact primitives, new motion retargeting |

The 50 updates themselves take ~8 minutes once a robot is ported. The port is the work.

## Recommended next milestone

Pick **one** robot and one target, not four at once:

1. **RPO padded port** (recommended first): 23 DoF fits the existing 29-hinge/31-body shape with six locked dummy joints. Keeps policy dimensions and most layout constants. Deliverable: one retargeted clip, 50 updates, and a standing/tracking sanity check.
2. **DR02 Standard native port**: 21 DoF, clean BSD-3-Clause assets, but needs a new topology and contact primitives.
3. **A3 native port**: 31 DoF, best-documented assets, but the largest contact/geometry change.

Before starting, restore the upstream generator or rebuild it from `75e1983^` plus the Metal shader. Without that, every robot is a manual `MODEL_WORDS` reconstruction.

## Working-tree state

Uncommitted:

- `crates/nabla-mimic/src/robot.rs` (new) and edits to `model.rs`, `motion.rs`, `task.rs`, `lib.rs`
- `docs/multi-robot/*.md`
- `assets/robots/*` (untracked; see license notes)
- `runs/50up/` (gitignored)

`cargo fmt --all --check`, `git diff --check`, `cargo test --locked --workspace`, and `cargo check --workspace` all pass.
