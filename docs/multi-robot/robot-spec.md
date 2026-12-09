# RobotSpec

`crates/nabla-mimic/src/robot.rs` introduces `RobotSpec`, the single place that describes a
robot's geometry and motion-layer metadata. G1 behaviour is unchanged: `Model::new()` still
builds the embedded G1 model by default, and `TrackingTask::new()` still uses it.

## What RobotSpec contains

| Field | Purpose |
| --- | --- |
| `id`, `name` | Stable identifier and display name. |
| `joints` | Actuated joint count, excluding the free root. |
| `qpos`, `qvel` | Generalized position/velocity widths (`joints + 7` and `joints + 6`). |
| `links` | Parsed link tree from the robot JSON, including offsets, rotations, axes, limits, effort, and armature. |
| `feet` | Foot contact capsules (`body`, `radius`, `points`). |
| `tracked` | Link indices selected for tracking. |
| `tracked_bodies` | Tracked link names, parallel to `tracked`. |
| `joint_names`, `joint_limits` | Per-joint names and position limits in qpos order. |
| `default_pose` | Neutral joint pose. For G1 this doubles as the observation centering offset. |
| `torso` | Link index used as the torso reference by the anchor and reward terms. |

`RobotSpec::g1()` reads the embedded `assets/g1.json`, validates 30 links and 6 foot
capsules, resolves the 14 tracked body names, and derives the default pose from the G1 joint
name table that previously lived in `model.rs`.

`Model::from_spec(&RobotSpec)` builds the fixed-size model from a spec. `Model::new()` is
exactly `Model::from_spec(&RobotSpec::g1()?)`, so numerical behaviour and public constants
(`JOINTS`, `BODY_NAMES`) are preserved.

## What moved out of the motion/task layers

- `task.rs` reads `joints`, `qpos`, `qvel`, `proprio_channels`, `goal_channels`, and `torso`
  from the model instead of hardcoding `29`, `930`, `680`, and `links[14]`.
- The tracked torso index is resolved once in `TrackingTask::new` instead of using the
  literal tracked-body index `7`.
- `motion.rs` sizes its tensors and goal loop from the model and tracks every body in
  `model.tracked` rather than a fixed 14.

`Model` exposes `joints()`, `qpos()`, `qvel()`, `proprio_channels()`, and
`goal_channels()`; these are the supported ways for the task and motion layers to ask about
robot dimensions.

## Remaining robot-specific coupling

The abstraction is intentionally partial. These assumptions still exist:

1. **Fixed-size storage.** `Model` stores joint vectors as `[f64; JOINTS]` with
   `JOINTS = 29`, and `Model::from_spec` rejects any other joint count. Supporting a new
   robot requires making these arrays dynamic (or const-generic) first.
2. **Fixed body arrays.** `Model::bodies` and `foot_min` still use `[f64; 36]`,
   `[f64; 35]`, and `[Body; 30]`.
3. **Motion CSV layout.** `motion.rs` parses LAFAN1 rows as 36 values and computes 35-value
   velocities. The manifest check and error messages are G1-specific.
4. **Observation layout constants.** The task still assumes a single free root with a
   quaternion and the G1 limb topology in its 7/6 channel offsets. `proprio_channels` and
   `goal_channels` capture the derived widths, but the channel meaning (root pose, joint
   positions, gravity, previous action) is fixed.
5. **Torso semantics.** `RobotSpec::torso` names one link used as the root-relative anchor;
   robots without an equivalent waist link need a different observation design.
6. **Training/evaluation code.** `nabla-po`, `nabla-train`, and `xtask` import their own
   `JOINTS = 29` and fixed actor/critic dimensions. They are outside this change.

Adding a robot means adding a constructor analogous to `RobotSpec::g1`, then lifting the
fixed-size storage and CSV assumptions above.
