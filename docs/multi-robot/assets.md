# Multi-robot description assets

Public robot descriptions acquired for evaluating EngineAI PM01 and RoboParty RPO
(Roboto Origin) as additional bodies for this motion-tracking project. A newer
RoboParty RP1 description is included as a reference point because RP1 supersedes
RPO in RoboParty's lineup.

Retrieved: 2026-12-09. Network conditions: `git clone` and the GitHub API were
blocked; `raw.githubusercontent.com` worked intermittently (TLS failures, retried);
`codeload.github.com` tarballs were truncated by the 60 s timeout. All files below
were fetched over `raw.githubusercontent.com` at the recorded branch or commit.

## Summary

| Robot | Role | Actuated DoF | Mass (URDF sum) | Height (official) | License | MuJoCo XML | Local root |
|---|---|---:|---:|---|---|---|---|
| EngineAI PM01 (Edu) | Candidate | 24 | 40.921 kg | 1.38-1.40 m | **not stated** | no | `assets/robots/pm01/` |
| RoboParty RPO | Candidate | 23 | 33.757 kg | 1.25 m | CERN-OHL-W-2.0 | yes | `assets/robots/rpo/` |
| RoboParty RP1 | Newer reference | 28 (24 variant) | 40.726 kg (39.109 kg) | 1.35 m | not stated in description repo | yes | `assets/robots/rp1/` |

Both candidates are in the same size/DoF class as the existing bodies, but neither
shares a joint naming convention with the other, so integration needs an explicit
joint-order mapping rather than a drop-in swap.

## Source provenance

| Asset | Repository | Branch | Commit | Notes |
|---|---|---|---|---|
| PM01 | `engineai-robotics/engineai_robotics_description` | `master` | `c392a4dc95e3666db7fc746f3c4c3cd0e2dedb5e` | Verified: blob fetched at this commit matches the local file. `main` has no `README.md` (404). |
| RPO | `Roboparty/roboto_origin` | `master` | **not resolved** | Commit pages/API were blocked; files are from `master` on 2026-12-09. Snapshot module, not a standalone repo. |
| RP1 | `Roboparty/RP1_description` | `master` | `93cf6cd84316be6446e8f04e9013b4c0f6c40e45` | Verified against the local `rp1.urdf`. Default branch is `master`, not `main`. |

Exact source URLs are repeated in each robot section.

## EngineAI PM01

### Files and license

Local files:

```
assets/robots/pm01/
  README.md                    # Chinese repository README
  README_EN.md                 # English repository README
  serial_pm01_edu.urdf         # PM01 Edu v2, 31 links / 30 joints
  serial_pm01_lidar.urdf       # PM01 navigation v1, 32 links / 31 joints
```

Source URLs (branch `master`):

- README: <https://raw.githubusercontent.com/engineai-robotics/engineai_robotics_description/master/README.md>
- README EN: <https://raw.githubusercontent.com/engineai-robotics/engineai_robotics_description/master/README_EN.md>
- Edu URDF: <https://raw.githubusercontent.com/engineai-robotics/engineai_robotics_description/master/pm01_edu/urdf/serial_pm01_edu.urdf>
- Lidar URDF: <https://raw.githubusercontent.com/engineai-robotics/engineai_robotics_description/master/pm01_lidar/urdf/serial_pm01_edu.urdf>

The lidar model uses the same filename (`serial_pm01_edu.urdf`) under
`pm01_lidar/urdf/`; it was saved locally as `serial_pm01_lidar.urdf`.

License: **none found**. `LICENSE`, `LICENSE.txt`, `LICENSE.md`, `COPYING`, and
`pm01_edu/LICENSE` all returned 404, and neither README states a license.
EngineAI's separate SDK/training repositories are described elsewhere as
BSD-3-Clause, but that does not license this description repository. Treat PM01
meshes/URDF as unlicensed until clarified.

### Model facts

- Robot name: `engineai_pm01`
- Actuated joints: 24 revolute (12 leg, 1 waist, 10 arm, 1 head yaw)
- Fixed joints: 6 (`J_FIXED_FOOT_L/R`, `J_FIXED_ELBOW_END_L/R`,
  `J_FIXED_CAMERA_HEAD`, `J_FIXED_CAMERA_TORSO`)
- Links: 31 (32 in lidar variant, which adds `LIVOX_FRAME` fixed to
  `LINK_TORSO_YAW`)
- Pelvis/root link: `LINK_BASE`
- Torso/waist link: `LINK_TORSO_YAW`
- Foot links: `LINK_FOOT_L`, `LINK_FOOT_R` (fixed to the ankle-roll links)
- Mesh references: `package://resource/robot/pm01_edu/meshes/<LINK>.dae`
  (25 unique DAE files). These are **not relative paths**.
- Mass: 40.921 kg summed from URDF inertials (official spec is ~40-44.5 kg,
  depending on edition and whether the battery is included).
- Height: official 1.38 m (older manual) / 1.40 m (2026 product page). URDF
  forward kinematics gives 1.272 m from sole frame to head-camera frame; the
  URDF is a simplified kinematic tree and does not reach the full 1.4 m.
- Default/home pose: **not present**. URDF has no keyframe concept; no MuJoCo
  XML exists to carry one. Zero joint angles is the only defined pose.

### Joint order (URDF order)

| # | joint | type | parent -> child | axis | limit (rad) | effort | vel |
|---|---|---|---|---|---|---|---|
| 1 | `J00_HIP_PITCH_L` | revolute | `LINK_BASE` -> `LINK_HIP_PITCH_L` | `0 0.96593 -0.25882` | [-3.141, 2.443] | 164 | 26.3 |
| 2 | `J01_HIP_ROLL_L` | revolute | `LINK_HIP_PITCH_L` -> `LINK_HIP_ROLL_L` | `1 0 0` | [-0.436, 2.094] | 164 | 26.3 |
| 3 | `J02_HIP_YAW_L` | revolute | `LINK_HIP_ROLL_L` -> `LINK_HIP_YAW_L` | `0 0 1` | [-1.57, 4.014] | 61 | 35.2 |
| 4 | `J03_KNEE_PITCH_L` | revolute | `LINK_HIP_YAW_L` -> `LINK_KNEE_PITCH_L` | `0 1 0` | [-0.3491, 2.3911] | 164 | 26.3 |
| 5 | `J04_ANKLE_PITCH_L` | revolute | `LINK_KNEE_PITCH_L` -> `LINK_ANKLE_PITCH_L` | `0 1 0` | [-0.6807, 0.7243] | 61 | 35.2 |
| 6 | `J05_ANKLE_ROLL_L` | revolute | `LINK_ANKLE_PITCH_L` -> `LINK_ANKLE_ROLL_L` | `1 0 0` | [-0.2618, 0.2618] | 61 | 35.2 |
| 7 | `J06_HIP_PITCH_R` | revolute | `LINK_BASE` -> `LINK_HIP_PITCH_R` | `0 0.96593 0.25882` | [-3.141, 2.443] | 164 | 26.3 |
| 8 | `J07_HIP_ROLL_R` | revolute | `LINK_HIP_PITCH_R` -> `LINK_HIP_ROLL_R` | `1 0 0` | [-2.094, 0.436] | 164 | 26.3 |
| 9 | `J08_HIP_YAW_R` | revolute | `LINK_HIP_ROLL_R` -> `LINK_HIP_YAW_R` | `0 0 1` | [-4.014, 1.57] | 61 | 35.2 |
| 10 | `J09_KNEE_PITCH_R` | revolute | `LINK_HIP_YAW_R` -> `LINK_KNEE_PITCH_R` | `0 1 0` | [-0.3491, 2.3911] | 164 | 26.3 |
| 11 | `J10_ANKLE_PITCH_R` | revolute | `LINK_KNEE_PITCH_R` -> `LINK_ANKLE_PITCH_R` | `0 1 0` | [-0.6807, 0.7243] | 61 | 35.2 |
| 12 | `J11_ANKLE_ROLL_R` | revolute | `LINK_ANKLE_PITCH_R` -> `LINK_ANKLE_ROLL_R` | `1 0 0` | [-0.2618, 0.2618] | 61 | 35.2 |
| 13 | `J12_WAIST_YAW` | revolute | `LINK_BASE` -> `LINK_TORSO_YAW` | `0 0 1` | [-4.014, 1.57] | 61 | 35.2 |
| 14 | `J13_SHOULDER_PITCH_L` | revolute | `LINK_TORSO_YAW` -> `LINK_SHOULDER_PITCH_L` | `0 0.99803 0.062791` | [-2.9671, 2.7925] | 61 | 35.2 |
| 15 | `J14_SHOULDER_ROLL_L` | revolute | `LINK_SHOULDER_PITCH_L` -> `LINK_SHOULDER_ROLL_L` | `1 0 0` | [-0.6108, 2.3562] | 61 | 35.2 |
| 16 | `J15_SHOULDER_YAW_L` | revolute | `LINK_SHOULDER_ROLL_L` -> `LINK_SHOULDER_YAW_L` | `0 -0.062803 0.99803` | [-2.618, 2.618] | 61 | 35.2 |
| 17 | `J16_ELBOW_PITCH_L` | revolute | `LINK_SHOULDER_YAW_L` -> `LINK_ELBOW_PITCH_L` | `0.0027243 0.99802 0.062803` | [-2.1948, 0.7374] | 61 | 35.2 |
| 18 | `J17_ELBOW_YAW_L` | revolute | `LINK_ELBOW_PITCH_L` -> `LINK_ELBOW_YAW_L` | `-0.21479 -0.061921 0.9747` | [-2.618, 2.618] | 61 | 35.2 |
| 19 | `J18_SHOULDER_PITCH_R` | revolute | `LINK_TORSO_YAW` -> `LINK_SHOULDER_PITCH_R` | `0 0.99803 -0.062791` | [-2.9671, 2.7925] | 61 | 35.2 |
| 20 | `J19_SHOULDER_ROLL_R` | revolute | `LINK_SHOULDER_PITCH_R` -> `LINK_SHOULDER_ROLL_R` | `1 0 0` | [-2.3562, 0.6108] | 61 | 35.2 |
| 21 | `J20_SHOULDER_YAW_R` | revolute | `LINK_SHOULDER_ROLL_R` -> `LINK_SHOULDER_YAW_R` | `0 0.062791 0.99803` | [-2.618, 2.618] | 61 | 35.2 |
| 22 | `J21_ELBOW_PITCH_R` | revolute | `LINK_SHOULDER_YAW_R` -> `LINK_ELBOW_PITCH_R` | `0.0027243 0.99802 -0.06279` | [-2.1948, 0.7374] | 61 | 35.2 |
| 23 | `J22_ELBOW_YAW_R` | revolute | `LINK_ELBOW_PITCH_R` -> `LINK_ELBOW_YAW_R` | `-0.21479 0.061909 0.9747` | [-2.618, 2.618] | 61 | 35.2 |
| 24 | `J23_HEAD_YAW` | revolute | `LINK_TORSO_YAW` -> `LINK_HEAD_YAW` | `0 0 1` | [-0.6109, 0.6109] | 61 | 35.2 |

`effort` is in N·m, `velocity` in rad/s. The two actuator classes are 164 N·m /
26.3 rad/s for hip-pitch, hip-roll and knee; 61 N·m / 35.2 rad/s for everything
else.

### Body/link layout

- Root/pelvis: `LINK_BASE`
- Left leg: `LINK_HIP_PITCH_L` -> `LINK_HIP_ROLL_L` -> `LINK_HIP_YAW_L` ->
  `LINK_KNEE_PITCH_L` -> `LINK_ANKLE_PITCH_L` -> `LINK_ANKLE_ROLL_L` ->
  `LINK_FOOT_L` (fixed)
- Right leg: same pattern with `_R`
- Waist: `LINK_TORSO_YAW`
- Left arm: `LINK_SHOULDER_PITCH_L` -> `LINK_SHOULDER_ROLL_L` ->
  `LINK_SHOULDER_YAW_L` -> `LINK_ELBOW_PITCH_L` -> `LINK_ELBOW_YAW_L` ->
  `LINK_ELBOW_END_L` (fixed)
- Right arm: same pattern with `_R`
- Head: `LINK_HEAD_YAW`
- Sensors: `camera_link_head`, `camera_link_torso` (fixed); lidar variant adds
  `LIVOX_FRAME` fixed to `LINK_TORSO_YAW`

### Simulation gaps

- **No MuJoCo XML.** The repository README marks PM01 `XML` as absent (`✗`);
  probing `pm01_edu/xml/scene.xml`, `pm01_edu/xml/pm01.xml`,
  `pm01_edu/mjcf/scene.xml` returned 404. An MJCF must be authored or the URDF
  imported.
- **No actuator dynamics.** URDF only has `effort`/`velocity` limits. There is
  no rotor inertia, armature, damping, friction loss, gear ratio, or torque-speed
  curve.
- **No contact parameters.** No friction, solref/solimp, condim, or contact
  margin data.
- **Feet have no collision geometry.** `LINK_FOOT_L` and `LINK_FOOT_R` are
  visual-only; the ankle-roll link carries a `mesh` collision. Foot contact in
  simulation would be wrong unless collision is added.
- **Missing collision on 6 links total:** both feet, both shoulder-pitch links,
  and both camera links.
- **Mesh URIs are not relative.** Every mesh uses
  `package://resource/robot/pm01_edu/meshes/...`, which no standard URDF loader
  resolves without a package/URI rewrite.
- Mesh geometry exists in the repo and was spot-checked:
  `pm01_edu/meshes/LINK_BASE.dae` returned 200 with `Content-Length: 6668675`
  (6.6 MB). Meshes were not downloaded; 25 DAE files at this size are tens of MB.
  Download pattern:
  `https://raw.githubusercontent.com/engineai-robotics/engineai_robotics_description/master/pm01_edu/meshes/<LINK>.dae`
  (replace `<LINK>` with a link name such as `LINK_BASE`).
- **No license**, so redistribution/derivative use is legally unclear.

## RoboParty RPO (Roboto Origin)

### Files and license

Local files:

```
assets/robots/rpo/
  README.md                          # root snapshot README (aggregation repo)
  LICENSE.root                       # root GPL-3.0 (does NOT cover the module)
  LICENSES.md                        # per-module license scope map
  module_rpo_description_README.md   # module README
  LICENSE                            # module license: CERN-OHL-W-2.0
  urdf/rpo.urdf                      # 24 links / 23 joints
  mjcf/rpo.xml                       # main MuJoCo model + actuators
  mjcf/rpo_terrain.xml               # terrain scene
  mjcf/rpo_stairs.xml                # stairs scene
```

Source URLs (branch `master`):

- README: <https://raw.githubusercontent.com/Roboparty/roboto_origin/master/README.md>
- License scope map: <https://raw.githubusercontent.com/Roboparty/roboto_origin/master/LICENSES.md>
- Module README: <https://raw.githubusercontent.com/Roboparty/roboto_origin/master/modules/rpo_description/README.md>
- Module license: <https://raw.githubusercontent.com/Roboparty/roboto_origin/master/modules/rpo_description/LICENSE>
- URDF: <https://raw.githubusercontent.com/Roboparty/roboto_origin/master/modules/rpo_description/urdf/rpo.urdf>
- MJCF: <https://raw.githubusercontent.com/Roboparty/roboto_origin/master/modules/rpo_description/mjcf/rpo.xml>
- Scene XML: <https://raw.githubusercontent.com/Roboparty/roboto_origin/master/modules/rpo_description/mjcf/rpo_terrain.xml>,
  <https://raw.githubusercontent.com/Roboparty/roboto_origin/master/modules/rpo_description/mjcf/rpo_stairs.xml>

License: **CERN-OHL-W-2.0** for `modules/rpo_description/`. The root
`roboto_origin` repository is GPL-3.0-only for RoboParty-authored material, but
`LICENSES.md` explicitly says the module license wins for this directory. Meshes
and the URDF/MJCF fall under CERN-OHL-W-2.0.

### Model facts

- Robot name: `rpourdf` (URDF), `rpo` (MJCF)
- Actuated joints: 23 revolute (12 leg, 1 waist, 10 arm). No head joint.
- Links: 24
- Root/pelvis link: `base_link`
- Torso link: `torso_link`
- Foot/contact links: `left_ankle_roll_link`, `right_ankle_roll_link` (the model
  has no separate foot link; the ankle-roll body is the foot)
- Mesh references: `../meshes/<LINK>.STL` in the URDF and
  `meshdir="../meshes/"` in the MJCF. Both resolve correctly relative to
  `modules/rpo_description/{urdf,mjcf}/`; 24 STL files. Download pattern:
  `https://raw.githubusercontent.com/Roboparty/roboto_origin/master/modules/rpo_description/meshes/<LINK>.STL`.
- Mass: 33.757 kg from URDF inertials (official spec 34 kg).
- Height: official 1.25 m. URDF FK gives 0.982 m from ankle-roll to shoulder
  frame; the model has no head/neck, so it cannot reproduce the full 1.25 m.
- Default/home pose: **no keyframe**. The MJCF free joint (`floating_base_joint`)
  and body origin place the base at `z = 0.75 m`; all hinges default to zero.

### Joint order (URDF order)

| # | joint | type | parent -> child | axis | limit (rad) | effort | vel |
|---|---|---|---|---|---|---|---|
| 1 | `left_thigh_yaw_joint` | revolute | `base_link` -> `left_thigh_yaw_link` | `-0.5 0 -0.86603` | [-1, 0.2] | 120 | 25.0 |
| 2 | `left_thigh_roll_joint` | revolute | `left_thigh_yaw_link` -> `left_thigh_roll_link` | `0.86603 0 -0.5` | [-0.2, 1] | 120 | 25.0 |
| 3 | `left_thigh_pitch_joint` | revolute | `left_thigh_roll_link` -> `left_thigh_pitch_link` | `0 1 0` | [-2.094, 0.7854] | 120 | 25.0 |
| 4 | `left_knee_joint` | revolute | `left_thigh_pitch_link` -> `left_knee_link` | `0 1 0` | [-0.2, 2.5] | 120 | 25.0 |
| 5 | `left_ankle_pitch_joint` | revolute | `left_knee_link` -> `left_ankle_pitch_link` | `0 1 0` | [-0.6, 0.6] | 27 | 8.0 |
| 6 | `left_ankle_roll_joint` | revolute | `left_ankle_pitch_link` -> `left_ankle_roll_link` | `1 0 0` | [-0.5, 0.5] | 27 | 8.0 |
| 7 | `right_thigh_yaw_joint` | revolute | `base_link` -> `right_thigh_yaw_link` | `-0.5 0 -0.86603` | [-0.2, 1] | 120 | 25.0 |
| 8 | `right_thigh_roll_joint` | revolute | `right_thigh_yaw_link` -> `right_thigh_roll_link` | `0.86603 0 -0.5` | [-1, 0.2] | 120 | 25.0 |
| 9 | `right_thigh_pitch_joint` | revolute | `right_thigh_roll_link` -> `right_thigh_pitch_link` | `0 1 0` | [-2.094, 0.7854] | 120 | 25.0 |
| 10 | `right_knee_joint` | revolute | `right_thigh_pitch_link` -> `right_knee_link` | `0 1 0` | [-0.2, 2.5] | 120 | 25.0 |
| 11 | `right_ankle_pitch_joint` | revolute | `right_knee_link` -> `right_ankle_pitch_link` | `0 1 0` | [-0.6, 0.6] | 27 | 8.0 |
| 12 | `right_ankle_roll_joint` | revolute | `right_ankle_pitch_link` -> `right_ankle_roll_link` | `1 0 0` | [-0.5, 0.5] | 27 | 8.0 |
| 13 | `torso_joint` | revolute | `base_link` -> `torso_link` | `0 0 1` | [-3.14, 3.14] | 120 | 25.0 |
| 14 | `left_arm_pitch_joint` | revolute | `torso_link` -> `left_arm_pitch_link` | `0 1 0` | [-3.14, 1.57] | 27 | 8.0 |
| 15 | `left_arm_roll_joint` | revolute | `left_arm_pitch_link` -> `left_arm_roll_link` | `1 0 0` | [-0.25, 3.14] | 27 | 8.0 |
| 16 | `left_arm_yaw_joint` | revolute | `left_arm_roll_link` -> `left_arm_yaw_link` | `0 0 -1` | [-1.57, 1.57] | 27 | 8.0 |
| 17 | `left_elbow_pitch_joint` | revolute | `left_arm_yaw_link` -> `left_elbow_pitch_link` | `0 1 0` | [-0.6, 1.57] | 27 | 8.0 |
| 18 | `left_elbow_yaw_joint` | revolute | `left_elbow_pitch_link` -> `left_elbow_yaw_link` | `1 0 0` | [-1.57, 1.57] | 27 | 8.0 |
| 19 | `right_arm_pitch_joint` | revolute | `torso_link` -> `right_arm_pitch_link` | `0 1 0` | [-3.14, 1.57] | 27 | 8.0 |
| 20 | `right_arm_roll_joint` | revolute | `right_arm_pitch_link` -> `right_arm_roll_link` | `1 0 0` | [-3.14, 0.25] | 27 | 8.0 |
| 21 | `right_arm_yaw_joint` | revolute | `right_arm_roll_link` -> `right_arm_yaw_link` | `0 0 -1` | [-1.57, 1.57] | 27 | 8.0 |
| 22 | `right_elbow_pitch_joint` | revolute | `right_arm_yaw_link` -> `right_elbow_pitch_link` | `0 1 0` | [-0.6, 1.57] | 27 | 8.0 |
| 23 | `right_elbow_yaw_joint` | revolute | `right_elbow_pitch_link` -> `right_elbow_yaw_link` | `1 0 0` | [-1.57, 1.57] | 27 | 8.0 |

The URDF gives the ankle joints `effort=27` (the arm actuator class), which is
suspicious for a 34 kg robot and differs from the MJCF, which uses generic
`ctrlrange="-200 200"` motors for every joint. Neither file provides a reliable
ankle torque limit.

### Body/link layout

- Root/pelvis: `base_link`
- Left leg: `left_thigh_yaw_link` -> `left_thigh_roll_link` ->
  `left_thigh_pitch_link` -> `left_knee_link` -> `left_ankle_pitch_link` ->
  `left_ankle_roll_link`
- Right leg: same pattern with `right_`
- Torso: `torso_link` (single yaw joint)
- Left arm: `left_arm_pitch_link` -> `left_arm_roll_link` -> `left_arm_yaw_link`
  -> `left_elbow_pitch_link` -> `left_elbow_yaw_link`
- Right arm: same pattern with `right_`
- No head, no separate foot, no hand/finger links.

### Simulation readiness (best of the three)

The RPO MJCF is a complete MuJoCo model:

- `<compiler angle="radian" meshdir="../meshes/" eulerseq="zyx"/>`
- Free base joint `floating_base_joint`, 23 hinge joints, 23 motors
- Motor: `gear="1"`, `ctrllimited="true"`, `ctrlrange="-200 200"` (no
  `forcerange`, so torque saturation is not encoded)
- Joint defaults: `damping=0.01`, `frictionloss=0.01`, `armature=0.01`;
  ankle joints override `frictionloss=0.05`
- Contact: `condim=4`, `contype=1`, `conaffinity=0`, `solref="0.001 2"`,
  `friction="0.9 0.2 0.2"`
- `timestep=0.001`, `solver=PGS`, `iterations=100`, gravity -9.81
- IMU site at the base
- Scene variants: flat (`rpo.xml`), terrain (`rpo_terrain.xml`), stairs
  (`rpo_stairs.xml`)

Remaining gaps:

- **8 of 24 links have no collision geometry**: both thigh-yaw, both thigh-roll,
  both ankle-pitch, and both elbow-yaw links.
- The foot collision is a raw STL mesh on the ankle-roll link; it may need a
  convex hull or primitive replacement for stable contact.
- No keyframe/home pose.
- URDF ankle effort values look wrong (27 N·m).
- Meshes are not vendored locally (24 STL files under
  `modules/rpo_description/meshes/`).

## RoboParty RP1 (newer, reference only)

RP1 is RoboParty's successor to RPO: 1.35 m, ~39 kg, 24 active DoF in the
standard open edition (30 DoF Pro). The description repo also ships a 28-joint
variant with 3-axis wrists. An RP1-specific description exists, so RPO should be treated as the
*older open baseline*, not the current RoboParty platform.

Files fetched (branch `master`, commit
`93cf6cd84316be6446e8f04e9013b4c0f6c40e45`):

```
assets/robots/rp1/
  urdf/rp1.urdf              # 29 links / 28 revolute joints
  urdf/rp1_24dof.urdf        # 25 links / 24 revolute joints
  mjcf/robot.xml             # 28-motor MuJoCo model, timestep 0.005, Newton
  mjcf/robot_24dof.xml       # 24-joint variant
  mjcf/rp1_flat.xml          # flat scene
  mjcf/rp1_rough.xml         # rough-terrain scene
```

Source root: <https://github.com/Roboparty/RP1_description> (default branch
`master`; there is no README). URDF:
<https://raw.githubusercontent.com/Roboparty/RP1_description/master/urdf/rp1.urdf>;
MJCF:
<https://raw.githubusercontent.com/Roboparty/RP1_description/master/mjcf/robot.xml>.

Facts:

- 28 DoF model: 6 leg + 2 waist + 7 arm per side; arms include a 3-axis wrist.
- 24 DoF variant replaces each 3-axis wrist with one wrist joint.
- Mass: 40.726 kg (28 DoF), 39.109 kg (24 DoF) from URDF inertials.
- Root/pelvis `base_link`; foot link `left/right_ankle_roll_link`; torso chain
  `waist_roll_link` -> `waist_yaw_link`.
- Mesh refs: `../meshes/...` (relative, resolves to repo root `meshes/`).
  Meshes not fetched; pattern
  `https://raw.githubusercontent.com/Roboparty/RP1_description/master/meshes/<FILE>`.
- No keyframe/home pose.
- **No top-level license file** (LICENSE 404). RoboParty's umbrella `RP1` repo
  is GPL-3.0 and the hardware is CERN-OHL-W-2.0 per third-party sources, but the
  description repository itself does not state a license. Do not redistribute
  until clarified.

RP1 is a better long-term target than RPO (more DoF, wrists, actively
maintained), but the task scope here is PM01 and RPO. RP1 is recorded so the
choice of RPO as the RoboParty baseline is explicit and time-bounded.

## Cross-robot comparison

| Property | PM01 | RPO | RP1 (28 DoF) |
|---|---|---|---|
| Actuated DoF | 24 | 23 | 28 |
| Legs | 6 each | 6 each | 6 each |
| Waist | 1 yaw | 1 yaw | 2 (roll + yaw) |
| Arms | 5 each (no wrist) | 5 each (no wrist) | 7 each (3-axis wrist) |
| Head | 1 yaw | none | none in URDF |
| Pelvis link | `LINK_BASE` | `base_link` | `base_link` |
| Foot link | `LINK_FOOT_L/R` (no collision) | `*_ankle_roll_link` | `*_ankle_roll_link` |
| Joint naming | `J00_...` upper snake | `left_thigh_yaw_joint` lower snake | `left_hip_pitch_joint` lower snake |
| MuJoCo model | none | yes | yes |
| URDF mesh paths | `package://` | relative | relative |
| License | unknown | CERN-OHL-W-2.0 | unknown |

Integration implications:

- A per-robot joint index map is mandatory. PM01 orders left leg, right leg,
  waist, left arm, right arm, head. RPO orders left leg, right leg, torso, left
  arm, right arm. The first 13 entries happen to align by semantic group, but
  names, axes, and limits differ.
- PM01 hip/knee axes are tilted in the URDF (`0 0.96593 ±0.25882`), so naive
  axis assumptions from other humanoids will fail.
- RPO is the only candidate that can be simulated immediately in MuJoCo. PM01
  needs an MJCF (or a URDF-import path plus added foot collision and actuator
  parameters).
- Mass and height are close enough (34-41 kg, 1.25-1.4 m) that the same reward
  scales and motion-retargeting normalization are plausible, but torque limits
  differ substantially (PM01 164 N·m hip/knee vs RPO 120 N·m).

## Validity checks

Run on 2026-12-09 with `xmllint --noout`:

| File | Result |
|---|---|
| `assets/robots/pm01/serial_pm01_edu.urdf` | OK |
| `assets/robots/pm01/serial_pm01_lidar.urdf` | OK |
| `assets/robots/rpo/urdf/rpo.urdf` | OK |
| `assets/robots/rpo/mjcf/rpo.xml` | OK |
| `assets/robots/rpo/mjcf/rpo_terrain.xml` | OK |
| `assets/robots/rpo/mjcf/rpo_stairs.xml` | OK |
| `assets/robots/rp1/urdf/rp1.urdf` | OK |
| `assets/robots/rp1/urdf/rp1_24dof.urdf` | OK |
| `assets/robots/rp1/mjcf/robot.xml` | OK |
| `assets/robots/rp1/mjcf/robot_24dof.xml` | OK |
| `assets/robots/rp1/mjcf/rp1_flat.xml` | OK |
| `assets/robots/rp1/mjcf/rp1_rough.xml` | OK |

Mesh reference check:

- PM01: all 25 mesh references are `package://resource/robot/pm01_edu/meshes/*.dae`
  — absolute package URIs, **not relative**. Repo path exists
  (`pm01_edu/meshes/LINK_BASE.dae`, 6.6 MB, HTTP 200).
- RPO: all 24 references are `../meshes/*.STL`; MJCF uses `meshdir="../meshes/"`.
  Correct relative resolution from `urdf/` and `mjcf/`.
- RP1: all references are `../meshes/...`; MJCF uses `meshdir="../"`.

## Failures and unresolved items

No content was fabricated. Exact failed attempts:

| URL | Result |
|---|---|
| `raw.githubusercontent.com/engineai-robotics/engineai_robotics_description/main/README.md` | 404 (no `main` branch content) |
| `.../engineai_robotics_description/master/LICENSE` | 404; also `LICENSE.txt`, `LICENSE.md`, `COPYING`, `pm01_edu/LICENSE`, `pm01_edu/LICENSE.txt`, `pm01_edu/urdf/LICENSE` — 404 |
| `.../engineai_robotics_description/master/pm01_edu/xml/scene.xml` | 404 |
| `.../engineai_robotics_description/master/pm01_edu/xml/pm01.xml` | 404 |
| `.../engineai_robotics_description/master/pm01_edu/mjcf/scene.xml` | 404 |
| `.../engineai_robotics_description/master/pm01_edu/usd/pm01.usd` | 404 |
| `.../engineai_robotics_description/master/pm01_lidar/urdf/serial_pm01_lidar.urdf` | 404 (real filename is `serial_pm01_edu.urdf`) |
| `https://github.com/Roboparty/roboto_origin/commits/master.atom` | 404 (commit feed unavailable) |
| `https://github.com/Roboparty/roboto_origin/commits/master` | 200 but HTML shell without a resolvable HEAD commit; API blocked |
| `https://codeload.github.com/engineai-robotics/engineai_robotics_description/tar.gz/refs/heads/master` | timed out after 60 s at 319,522,297 bytes (partial, not used) |
| `https://data.jsdelivr.com/v1/packages/gh/...` | 403 "Package size exceeded the configured limit of 50 MB" for both PM01 and RPO |

RPO commit hash remains unresolved; the local RPO files correspond to branch
`master` as served on 2026-12-09. If exact reproducibility matters, re-fetch when
GitHub API access is available and record the commit.

## Notes on the RPO source

`Roboparty/roboto_origin` is an aggregation snapshot; `modules/rpo_description`
is a copy of the standalone `Roboparty/rpo_description` repository. A separate
`Roboparty/rpo_description` repo exists (README reachable), which may be easier to
track for a stable version. The snapshot was used here because the task named the
module path in `roboto_origin`.

RoboParty also lists `roboparty_train` (BSD-3-Clause) with Isaac Lab + MuJoCo
sim-to-sim support for RPO, which is the natural place to find task configs,
default joint angles, and PD gains that are absent from the description files.
