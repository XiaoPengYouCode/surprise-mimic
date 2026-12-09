# Rust-native multi-robot architecture

Status: design note, 2026-12-09. This supersedes the padded-RP1 experiment.

## Why the previous direction was wrong

The padded-RP1 plan forced a 28-DoF robot into G1's 29-hinge/31-body shape with a
locked dummy joint. It would have produced one running configuration, but it
would not make the next robot cheaper:

- the model constants, kinematics table, contact layout, and Cholesky schedule
  are still generated for one topology;
- every new robot needs another hand-built artifact;
- the policy, task, and motion layers keep G1-shaped assumptions.

That is a port, not a capability. The goal is a Rust-native model-to-engine
pipeline that accepts arbitrary supported robots.

## What upstream actually does

Upstream NablaEngine has two engine families:

| Engine | Scope | Model handling |
| --- | --- | --- |
| `g1_engine` | G1-specific, the one this Rust port copied | `g1_engine/source.py` emits CUDA for the G1 model |
| `forest_engine` | generic legged-robot engine, 19 robots documented | `forest_engine/source.py` emits CUDA from any model in the supported class |

The generic path is:

1. `scripts/robots/export_robot.py` converts a MuJoCo scene into an engine model:
   - drops visual meshes;
   - resolves `contype`/`conaffinity` into explicit contact pairs with MuJoCo's
     mixed `condim`/friction/`solref`/`solimp`/margin/gap;
   - moves actuator force limits onto joints;
   - writes `OUT.xml` plus `OUT.json` metadata (`foot_pairs`, `com_body`,
     `init_qpos`, `substeps_per_control_step`, `nq`, `nv`, `nu`, `nbody`,
     `npair`, `timestep`).
2. `src/nablaengine/model/capability.py` validates the model class before
   building anything.
3. `src/nablaengine/forest_engine/source.py` emits model-specific CUDA from the
   compiled MuJoCo model. `CONST_LAYOUT` is the canonical constant set:
   `c_parent`, `c_depth`, `c_qadr`, `c_dadr`, `c_nchild`, `c_child`, `c_pos`,
   `c_quat`, `c_axis`, `c_ipos`, `c_iquat`, `c_mass`, `c_inert`, `c_grav`,
   `c_armature`, `c_nanc`, `c_anc`, `c_kp`, `c_kv`, `c_frclim`, `c_misc`,
   `c_jtype`, `c_root`, `c_kq`, `c_afrc`, `c_act`, `c_ctrlr`, `c_dqadr`,
   `c_damp`, `c_gcomp`.
4. The specialized CUDA runs through JAX/PyTorch/MLX FFI; `to_metal.py`
   translates it to Metal on Apple GPUs.

The supported model class is broader than G1: floating base, one hinge per body
after the root, up to 63 bodies and 64 DoF, explicit pairs between planes,
spheres, capsules, boxes, cylinders and convex meshes. The documented robots
include Go1, Go2, A1, H1, ANYmal C, Spot, T1, OP3, Berkeley Humanoid, Adam Lite,
Fourier N1, Apollo, Barkour, and others.

**The Rust port froze `g1_engine`. To support arbitrary robots, port the
`forest_engine` architecture, not another G1-shaped variant.**

## Target architecture

```text
MJCF / URDF
    │
    ▼
nabla-model        parse, normalize, validate capability class
    │             (pure Rust; no MuJoCo Python dependency)
    ▼
EngineModel        bodies, joints, geoms, explicit contact pairs,
    │              actuators, options, keyframe, metadata
    ▼
nabla-layout       topology, DOF addressing, ancestors, contact dispatch,
    │              sparse Cholesky schedule, scratch/tape sizes
    ▼
RobotLayout        typed tables + const-generic dimensions
    │
    ├── nabla-engine  CubeCL forward/adjoint kernels
    ├── nabla-mimic   observations, rewards, termination from the layout
    ├── nabla-po      policy dimensions and checkpoint metadata
    └── nabla-train   robot registry, data, retargeting, evaluation
```

### Crate responsibilities

| Crate | Responsibility | Must not depend on |
| --- | --- | --- |
| `nabla-model` | MJCF/URDF parse, canonical `EngineModel`, capability checks, explicit-pair export | Burn, CubeCL, G1 |
| `nabla-layout` | `EngineModel -> RobotLayout`, topology/Cholesky/contact tables, dimension validation | GPU runtime |
| `nabla-engine` | Generic CubeCL solver over `RobotLayout`; forward + adjoint | Robot names |
| `nabla-mimic` | Task spec derived from `RobotLayout`; observations/rewards/termination | Fixed 29/930/680 constants |
| `nabla-po` | Actor/critic shapes from task spec; checkpoints carry model hash | Fixed policy dims |
| `nabla-train` | `--robot` registry, data manifests, retargeting, eval | Per-robot code paths |

### Model IR

```rust
pub struct EngineModel {
    pub name: String,
    pub bodies: Vec<Body>,       // name, parent, pos, quat, mass, inertia, ipos, iquat
    pub joints: Vec<Joint>,      // free | hinge | slide, axis, range, armature, damping
    pub geoms: Vec<Geom>,        // plane | sphere | capsule | box | cylinder | mesh
    pub pairs: Vec<ContactPair>, // explicit, mixed parameters
    pub actuators: Vec<Actuator>,
    pub options: Options,        // timestep, gravity, cone, iterations
    pub keyframe: Option<Vec<f64>>,
}
```

The explicit `pairs` list is the key simplification: the engine never needs
`contype`/`conaffinity` broadphase semantics at runtime, and a new robot cannot
silently change the contact set.

### Layout IR

`RobotLayout` carries everything the kernels need, with no opaque words:

- `nb`, `nv`, `nq`, `nu`, `ngeom`, `npair`, `maxcon`, `maxdepth`;
- parent/depth/qpos/dof addressing, child lists, ancestor lists and masks;
- sparse Cholesky elimination order and solve schedule;
- contact pair dispatch table and per-pair `condim`/friction/solver parameters;
- scratch, hand, adjoint and tape offsets;
- `child_width`, `anc_width`, and the const-generic sizes used by kernels.

The layout is deterministic and can be snapshotted. A checkpoint records the
layout hash; loading a checkpoint with a different robot or model revision is a
hard error.

## Faithful port, not a runtime-generic shortcut

The target is a faithful Rust port of the upstream `forest_engine` pipeline, not
a new runtime-generic engine that only resembles it.

Upstream generates specialized CUDA per model. The Rust port must generate the
same specialized solver for CubeCL. Concretely:

- `forest_engine/source.py` is the specification for the generated model
  constants, headers and solver body;
- the generated artifact is a Rust module containing `#[cube]` kernels and
  model constants, not a hand-written generic kernel;
- `forest_engine/host.py`, `tape.py`, `step.py`, `adjoint.py` and the contact
  modules are ported as Rust runtime code with the same data layout;
- `scripts/robots/export_robot.py` and `model/capability.py` are ported as the
  Rust model-import layer.

A runtime-generic solver is not the goal: it would be a second implementation
with its own semantics, and it would not answer the question "can this project
ingest any model the upstream engine supports?" The generated-CubeCL path keeps
the upstream contract and makes the port checkable against upstream fixtures.

## Upstream -> Rust module map

Port in dependency order, bottom-up. Do not start with training.

| Upstream (NablaEngine) | Rust module | Responsibility |
| --- | --- | --- |
| `scripts/robots/export_robot.py` | `nabla-model::export` | MJCF/URDF -> explicit-pair engine model |
| `src/nablaengine/model/capability.py` | `nabla-model::capability` | supported-model class and diagnostics |
| `src/nablaengine/model/fields.py` | `nabla-model::fields` | model field access and validation |
| `src/nablaengine/forest_engine/source.py` | `nabla-codegen::constants`, `::header`, `::body` | model constants, layouts, generated solver body |
| `src/nablaengine/forest_engine/kinematics.py` | `nabla-layout::kinematics` | tree arrays, body ordering, DOF addressing |
| `src/nablaengine/forest_engine/sparse_pattern.py` | `nabla-layout::sparse` | mass-matrix sparsity pattern |
| `src/nablaengine/forest_engine/tree_chol.py` | `nabla-layout::chol` | tree Cholesky schedule |
| `src/nablaengine/forest_engine/step.py` | `nabla-engine::step` | forward dynamics and contact solve |
| `src/nablaengine/forest_engine/adjoint.py` | `nabla-engine::adjoint` | reverse pass |
| `src/nablaengine/forest_engine/tape.py` | `nabla-engine::tape` | recorded state and replay |
| `src/nablaengine/forest_engine/host.py` | `nabla-engine::host` | kernel launch and buffer packing |
| `src/nablaengine/forest_engine/model_hooks.py` | `nabla-codegen::hooks` | model-specific text/layout hooks |
| `src/nablaengine/forest_engine/{margin,dist_device,midphase,convex,cylinder,ellipsoid,elliptic,noslip}.py` | `nabla-engine::collision` | contact primitives and dispatch |
| `src/nablaengine/forest_engine/{spatial,body_params,world_params,world_forces}.py` | `nabla-engine::dynamics` | spatial algebra and body/world terms |
| `src/nablaengine/forest_engine/{motor_hooks,actuator_gains,muscle}.py` | `nabla-engine::actuator` | actuator models |
| `src/nablaengine/forest_engine/{equality,tendon,noslip,terrain}.py` | `nabla-engine::constraints` | optional model features |

The Rust port may keep several upstream modules in one crate, but the code
boundaries should stay recognizable. That makes it possible to diff behaviour
against upstream module by module.

## Port order

### Stage A — Model and validation

- Port `export_robot.py` semantics: visual mesh removal, explicit contact
  pairs, actuator force limits, `fusestatic`, feet-only/locomotion options,
  metadata.
- Port `capability.py`: supported joint/geom/contact classes, disabled flags,
  actuator types, unsupported-feature diagnostics.
- Golden test: export the same G1 scene as upstream and compare `OUT.xml`,
  `OUT.json` and all numeric fields.

### Stage B — Layout and generated constants

- Port `kinematics.py`, `sparse_pattern.py`, `tree_chol.py`.
- Port `source.py::CONST_LAYOUT` precisely, including `child_width`,
  `anc_width`, `c_jtype`, `c_root`, `c_kq`, `c_afrc`, `c_act`, `c_ctrlr`,
  `c_dqadr`, `c_damp`, `c_gcomp`.
- Emit a `RobotLayout` snapshot and a generated constants module.
- Golden test: G1 layout and constants match the existing `MODEL_WORDS` and
  `kinematics_dsl/model.rs` tables.

### Stage C — Generated solver

- Port the `source.py` templates and hooks to a Rust/CubeCL emitter.
- Emit the forward solver first (`step.py`), including contact dispatch for the
  model's actual pair types.
- Keep the generated module inspectable and diffable; do not hide it behind a
  macro that cannot be audited.
- Golden test: G1 forward step against `tests/mujoco-g1.json`; then RP1 forward
  against MuJoCo.

### Stage D — Adjoint, tape, host

- Port `adjoint.py`, `adjoint_contact.py`, `contact_vjp.py`, `tape.py`,
  `host.py`.
- Golden test: G1 analytic gradients against float64 central differences and
  the existing adjoint fixtures.

### Stage E — Task and policy layers

- Make `nabla-mimic`, `nabla-po`, `nabla-train` consume `RobotLayout` rather
  than G1 constants.
- Checkpoints carry `robot_id`, model hash, layout hash, substeps.
- Golden test: G1 50 updates through the ported path; then RP1 50 updates.

### Stage F — Coverage

- Add contact primitives, actuators and constraints in upstream order.
- Run the upstream robot corpus (`fixtures/robots`) as regression fixtures.
- Only then add A3, DR02, PM01, RP1 as ordinary imports.

## Validation gates

These gates prevent a "works on G1 only" regression:

1. **Layout parity.** Build `RobotLayout` for G1 and compare every table against
   the existing `MODEL_WORDS` and `kinematics_dsl/model.rs` table. The topology
   tables must match bit-for-bit; model arrays must match numerically.
2. **Dynamics parity.** G1 forward step and adjoint against
   `crates/nabla-engine/tests/mujoco-g1.json` within the existing tolerances.
3. **Training parity.** G1 50 updates through the generic path must match the
   recorded baseline (`runs/50up`) within expected nondeterminism.
4. **Second robot.** Import RP1 from its MJCF (28 DoF, no padding) and run
   forward, adjoint, and 50 updates.
5. **Upstream corpus.** Re-run a subset of the documented robots (Go1, H1, T1)
   from `fixtures/robots` to catch model-class assumptions.

A change that passes G1 but fails the second robot is not done.

## Roadmap

No stage is "make RP1 run". Each stage is finished only when its golden test
against upstream passes. Later stages may not start by skipping an earlier one.

| Stage | Deliverable | Golden test |
| --- | --- | --- |
| A. Model + capability | `nabla-model`: `EngineModel`, export, capability diagnostics | G1 export matches upstream `OUT.xml`/`OUT.json` |
| B. Layout + constants | `nabla-layout`: topology, sparsity, Cholesky, constants | G1 tables match `MODEL_WORDS` and `kinematics_dsl/model.rs` |
| C. Forward solver | generated CubeCL forward pass | G1 forward matches `tests/mujoco-g1.json`; RP1 matches MuJoCo |
| D. Adjoint + tape + host | reverse pass and host packing | G1 gradients match float64 central differences |
| E. Task + policy | dynamic observations/rewards/policy dims | G1 50 updates through the ported path |
| F. Coverage | remaining primitives/actuators/constraints | upstream `fixtures/robots` subset |

RP1, A3, DR02 and PM01 are **ordinary imports** in Stage F. They are not special
cases and they do not get their own port.

## Immediate next step

Start Stage A, not training and not RP1:

1. Read `export_robot.py`, `model/capability.py`, `model/fields.py` line by
   line and write down every behaviour that affects the engine model.
2. Create `nabla-model` with the canonical `EngineModel` and an exporter that
   produces explicit contact pairs and metadata.
3. Add the G1 export golden test against upstream's output.
4. Only after that move to Stage B (layout and constants).

The port is complete when a new robot is just another input to the same
`export -> layout -> codegen -> engine` path, and the Rust code can be diffed
against the upstream module it came from.
