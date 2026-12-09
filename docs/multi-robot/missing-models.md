# Simulation assets for AgiBot A3 and DEEP Robotics DR02

Status as of **2026-12-09**. This note records what is publicly downloadable, what
each file actually contains, and what remains vendor-only. This note does not add
or vendor model files; the checks below were run against the public files.

## Verdict

**Neither target is a missing model as of 2026-12-09.**

| Target | Public description? | Formats | License | Verdict |
| --- | --- | --- | --- | --- |
| AgiBot Expedition A3 (远征 A3) | Yes — official `AgibotTech/A3-A3U-robot-model` | URDF, MJCF, STL | Mulan PSL v2 | Usable now. No base-A3 USD; optional hands are separate. |
| DEEP Robotics DR02 (Standard) | Yes — official `DeepRoboticsLab/deep_robotics_model` | URDF, MJCF, USD, STL | BSD-3-Clause | Usable now. High-res meshes are a separate public Drive download. |
| DEEP Robotics DR02 Pro | Yes — same repository | URDF, MJCF, USD, STL | BSD-3-Clause | Usable now. 31 DoF variant. |
| AgiBot A2 (prior generation) | No official model found | — | — | Still a genuine gap. Public X2 model is the closest AgiBot fallback. |
| EngineAI PM01 | Out of scope | — | — | Different vendor and different robot. Do not substitute for DR02. |

The earlier assumption that DEEP Robotics only publishes quadrupeds is outdated.
Its model repository now contains Lite3, X30, M20, M20S, M20_Piper, S10,
S10_Piper, **DR02 Standard, and DR02 Pro**.

## Naming corrections

- **DR2 → DR02.** DEEP Robotics names the product `DR02`; `DR02 Pro` is the
  31-DoF variant. There is no DEEP Robotics product called `DR2` in the current
  catalogue.
- **PB01 → PM01 (probably).** `PM01` is an **EngineAI** humanoid, not a DEEP
  Robotics robot. It is 138–140 cm, about 40–44.5 kg, and 24 DoF. If the intent
  was PM01, it needs a separate EngineAI asset request. It must not be used as a
  stand-in for DR02.
- **A3 exists.** AgiBot lists A3 as a current product and publishes AimDK A3
  documentation. The public model repository is now available and was last
  updated on 2026-12-08, so older A2/A3 availability discussions are stale for
  A3.
- **A2 is still not public.** GMR issue #124 asks for A2 URDF/USD assets, is
  still open, and has no vendor reply. The public AgiBot description is the X2
  series, not A2/A3.

## Official identity and specifications

| Robot | Variant | Actuated body DoF | Height | Mass | Source |
| --- | --- | ---: | ---: | ---: | --- |
| AgiBot A3 | A3 | 31 (2 neck + 14 arms + 12 legs + 3 waist), excluding hands | 173 cm | ≈55 kg | AgiBot A3 product page; AimDK A3 overview |
| AgiBot A3 | A3 model MJCF | 31 hinge joints + 1 free root | — | 57.98 kg sum of `<inertial mass>` | `a3_t2d5/mjcf/a3_t2d5.xml` |
| AgiBot A3 | A3 sim model | 31 | — | 56.800 kg | `aimrt_mujoco_sim_a3` README |
| DEEP Robotics DR02 | Standard | 21 (2×4 arms + 2×6 legs + 1 waist) | 180 cm | 68 kg | DEEP Robotics product page; developer docs |
| DEEP Robotics DR02 | Standard model MJCF | 21 joints + 21 motors | — | 67.58 kg sum of `<inertial mass>` | `DR02_std.xml` |
| DEEP Robotics DR02 | Pro | 31 (2×7 arms + 2×6 legs + 3 waist + 2 neck) | 180 cm | 78 kg | DEEP Robotics product page; developer docs |

The DR02 PDF datasheet in circulation quotes 175 cm / 65 kg (Standard) and
175 cm / 75 kg (Pro); the current official product page and developer docs quote
180 cm / 68 kg and 180 cm / 78 kg. Treat the web product page and developer docs
as current, and confirm the exact hardware revision before using mass in a
controller.

## Source table

All URLs were accessed on **2026-12-09**.

| # | Source | URL | What it proves |
| ---: | --- | --- | --- |
| 1 | AgiBot A3 product page | https://www.agibot.com/products/A3 | A3 exists; 173 cm, 55 kg, 10 h, stage/entertainment positioning |
| 2 | AgiBot A3 Chinese product page | https://www.agibot.com.cn/products/A3 | Same product in the domestic catalogue |
| 3 | AimDK A3 overview (v3.1) | https://open.agibot.com/docs/en/aimdk/a3/v3_1/dev_guide/01-a3_overview | Official 31-DoF breakdown, joint ranges, 173 cm, 55 kg, controller/sensor spec |
| 4 | AimDK A3 latest docs (v3.3) | https://open.agibot.com/docs/en/aimdk/a3/v3_3/dev_guide | Current SDK documentation; confirms A3 is a supported product line |
| 5 | AimDK download centre | https://open.agibot.com/docs/aimdk/downloads | SDK/AimSim downloads require login (“当前页面需要用户登录才可查看”) |
| 6 | AgiBot A3 model repository | https://github.com/AgibotTech/A3-A3U-robot-model | Official public URDF/MJCF/meshes for A3 and A3 Ultra |
| 7 | A3 model README (English) | https://github.com/AgibotTech/A3-A3U-robot-model/blob/main/README_EN.md | Eight variants; 31 movable joints; T2.0→T2.5→T3.0→P1.0; Mulan PSL v2 |
| 8 | A3 T2.5 URDF | https://github.com/AgibotTech/A3-A3U-robot-model/blob/main/a3_t2d5/urdf/model.urdf | 38 joint elements: 31 revolute + 7 fixed; effort and velocity limits |
| 9 | A3 T2.5 MJCF | https://github.com/AgibotTech/A3-A3U-robot-model/blob/main/a3_t2d5/mjcf/a3_t2d5.xml | 31 motors, standing keyframe, inertials, foot collision spheres, contact friction |
| 10 | A3 latest P1.0 MJCF | https://github.com/AgibotTech/A3-A3U-robot-model/blob/main/a3_p1d0/mjcf/a3_p1d0.xml | Same 31-joint topology; latest published revision |
| 11 | A3/A3U MuJoCo simulation | https://github.com/AgibotTech/aimrt_mujoco_sim_a3 | Bench-calibrated motor parameters, standing keyframe, 65 collision shapes, 31-axis HAL order |
| 12 | A3 simulation asset notes | https://github.com/AgibotTech/aimrt_mujoco_sim_a3/blob/main/docs/ASSETS.md | Per-motor `armature`, `damping`, `frictionloss`; ankle/waist closed-chain geometry; head spring |
| 13 | A3 Ultra USD only | https://github.com/AgibotTech/A3_Ultra_usd | USD exists for A3 Ultra T3D0, not for the base A3 |
| 14 | GMR issue #124 (A2 assets) | https://github.com/YanjieZe/GMR/issues/124 | A2 URDF/USD request; open since 2025-12-17; no reply |
| 15 | AgiBot X2 URDF fallback | https://github.com/AgibotTech/agibot_x2_urdf | Public X2 Ultra/EDU URDF; Mulan PSL v2; not A2/A3 |
| 16 | DEEP Robotics DR02 product page | https://www.deeprobotics.cn/en/products/detail/5.html | DR02 21 DoF/68 kg; DR02 Pro 31 DoF/78 kg; 180 cm class |
| 17 | DEEP Robotics DR02 developer docs | https://developer.deeprobotics.cn/docs/dr02/guide/product-introduction/ | Official 21/31 DoF, 68/78 kg, 180 cm, joint configuration |
| 18 | DEEP Robotics download/resources page | https://developer.deeprobotics.cn/docs/dr02/sdk/appendix/resources/ | Public URDF links; public SDK2, simulation, retarget, mimic, RL repos |
| 19 | DEEP Robotics model repository | https://github.com/DeepRoboticsLab/deep_robotics_model | Nine robot models; DR02 Standard/Pro in URDF, MJCF, USD; BSD-3-Clause |
| 20 | DR02 Standard URDF | https://github.com/DeepRoboticsLab/deep_robotics_model/blob/main/DR02/urdf/standard/DR02-std.urdf | 23 joint elements: 21 revolute + 2 fixed; effort/velocity limits |
| 21 | DR02 Standard MJCF | https://github.com/DeepRoboticsLab/deep_robotics_model/blob/main/DR02/mjcf/standard/DR02_std.xml | 21 joints, 21 motors, inertials, primitive foot collision |
| 22 | DR02 simulation repository | https://github.com/DeepRoboticsLab/deep-robotics-simulation | Runnable MuJoCo scene; default standing keyframe; uniform joint armature/damping |
| 23 | DR02 Standard simulation model | https://github.com/DeepRoboticsLab/deep-robotics-simulation/blob/main/dr02_std/model/dr02_std.xml | `default` keyframe at base z = 0.905 m; armature 0.01; damping 0.1; frictionloss 0.1 |
| 24 | EngineAI PM01 product page | https://en.engineai.com.cn/product-pm01.html | PM01 is EngineAI’s 138–140 cm, 24-DoF robot, not DEEP Robotics |

## AgiBot Expedition A3

### What is public

Repository: **`AgibotTech/A3-A3U-robot-model`**
(commit `4a7d69bd5d09a1d4f92e3954dcd60bfbb98d2a77` on `main` when checked).
License: **Mulan Permissive Software License v2** (`LICENSE.txt`).

The repository contains eight variants:

| Series | Revision | Directory | Contents |
| --- | --- | --- | --- |
| A3 | T2.0 | `a3_t2d0/` | URDF, MJCF (including closed-loop variant), meshes, RViz |
| A3 | T2.5 | `a3_t2d5/` | Base URDF, MJCF, meshes, RViz |
| A3 | T3.0 | `a3_t3d0/` | Adds head stereo-camera model |
| A3 | P1.0 | `a3_p1d0/` | Latest base URDF, MJCF, meshes, RViz |
| A3 Ultra | T2.0 / T2.5 / T3.0 / P1.0 | `a3_ultra_*` | Additional sensors, dexterous hands, planning URDF/SRDF |

For the base A3, `a3_t2d5` and `a3_p1d0` are the useful directories. Each contains:

- `urdf/model.urdf`
- `mjcf/a3_t2d5.xml` or `mjcf/a3_p1d0.xml`
- `meshes/*.STL`
- `rviz/display.rviz`

### What the files contain

Verified directly from `a3_t2d5`:

- **URDF:** 38 `<joint>` elements — 31 `revolute`, 7 `fixed`. The 31 revolute
  joints are the body DoF; fixed joints attach hands, cameras, and IMU frames.
- **MJCF:** 32 `<joint>` elements — 31 hinge plus one free root. 31 `<motor>`
  actuators. A `<keyframe>` supplies the standing pose as a `qpos` vector.
- **Mass/inertia:** 32 `<inertial>` elements, summing to 57.98 kg. Every body has
  a diagonal inertia and a center of mass.
- **Joint limits:** MJCF carries `range` and `actuatorfrcrange` per joint. URDF
  additionally carries `velocity` limits. Examples: knee ±320 N·m effort,
  hip ±220 N·m, waist yaw ±220 N·m, head ±6 N·m; knee velocity ≈ 14.66 rad/s,
  shoulder pitch ≈ 13.61 rad/s.
- **Foot contact:** each ankle has a `site` (`left_foot` / `right_foot`) plus
  13 sphere colliders with radius 0.005 m, sampled across the sole. Contact
  friction is `1.5 0.005 0.0001`, with `solref="0.005 1"`.
- **Actuator dynamics in the plain model repo:** joints carry `damping` and
  `frictionloss`, but no `armature`.

### The A3 actuator gap is closed publicly

`AgibotTech/aimrt_mujoco_sim_a3` is the official MuJoCo 4.0 simulation repo. Its
`docs/ASSETS.md` publishes bench-fitted values at the gearbox output shaft:

| Motor family | armature (kg·m²) | damping (N·m·s/rad) | frictionloss (N·m) | Axes |
| --- | ---: | ---: | ---: | --- |
| PFP41 | 0.00065 | 0.0046 | 0.067 | wrist pitch/yaw, head pitch/yaw |
| PFP59 | 0.0043 | 0.032 | 0.36 | shoulder yaw, elbow, wrist roll |
| PFP78 | 0.0085 | 0.031 | 0.48 | shoulder pitch/roll, ankle cranks, waist cranks |
| PFP93 | 0.060 | 0.035 | 1.3 | hip pitch/roll/yaw, waist yaw |
| PFP110 | 0.11 | 0.077 | 1.4 | knee |

The same repo also documents the ankle and waist closed chains, the head pitch
return spring, a standing keyframe, 65 collision shapes, and the 31-axis HAL
order. That is enough to build a simulation model with actuator dynamics, not
just a kinematic description.

### What is missing or gated for A3

| Item | Status | Consequence |
| --- | --- | --- |
| Base-A3 USD | **Not published** | `A3_Ultra_usd` contains only `raise_a3_ultra_t3d0`, an A3 Ultra T3D0 USD. Convert the A3 URDF/MJCF if a USD-native pipeline is required. |
| AimDK SDK / AimSim wheel | **Login-gated** at `open.agibot.com/docs/aimdk/downloads` | Needed to run AgiBot’s own controller or hardware-compatible topics. Not needed to import the model. The public `aimrt_mujoco_sim_a3` covers simulation. |
| Optional dexterous hands | **Separate** | Base A3 model has fixed hand links. Agile 2026 / Professional 2026 hands are separate AgiLink description repos or a vendor request. |
| High-resolution visual meshes | **Not separately advertised** | The published STL set is what the model repo ships. There is no A3 “high-res” Drive link comparable to DEEP Robotics’. |
| Hardware validation | **Not public** | The model and bench-fitted motor data are simulation assets, not a hardware safety case. |

### A3 request path

- Public model issues: https://github.com/AgibotTech/A3-A3U-robot-model/issues
- SDK / AimSim: https://open.agibot.com/docs/aimdk/downloads (login required)
- Documentation entry: https://open.agibot.com/docs/en/aimdk/a3/v3_3/dev_guide
- Sales / configuration: https://www.agibot.com/products/A3 (contact-sales flow)
- China: https://www.agibot.com.cn/products/A3

For a model-only Rust integration, **no vendor request is required**. Use the
GitHub repo and the public simulation repo.

## DEEP Robotics DR02

### What is public

Repository: **`DeepRoboticsLab/deep_robotics_model`**
(commit `d87167d022441480821c5b952781b51ff7521b4c` on `main` when checked).
License: **BSD-3-Clause**.

The repository README lists nine robots: Lite3, M20, M20S, X30, M20_Piper,
DR02 Pro, DR02 Standard, S10, S10_Piper. This directly refutes “only quadrupeds
are public.”

DR02 files:

| Variant | URDF | MJCF | USD |
| --- | --- | --- | --- |
| Standard (21 DoF) | `DR02/urdf/standard/DR02-std.urdf` | `DR02/mjcf/standard/DR02_std.xml` | `DR02/usd/standard/DR02-std.usd` + `configuration/` |
| Pro (31 DoF) | `DR02/urdf/pro/DR02-pro.urdf` | `DR02/mjcf/pro/DR02_pro.xml` | `DR02/usd/pro/DR02-pro.usd` + `configuration/` |

Mesh files sit next to each format. The README also links a Google Drive folder
for high-resolution meshes intended for Isaac Sim/Isaac Lab:

https://drive.google.com/drive/folders/1EOELXUYSBPEJeD0rUIkJxnlLMDr6IHBV

### What the files contain

Verified from `DR02-std.urdf` and `DR02_std.xml`:

- **URDF:** 23 `<joint>` elements — 21 `revolute` and 2 `fixed`. The 21 revolute
  joints are the actuated body DoF.
- **MJCF:** 21 `<joint>` elements and 21 `<motor>` actuators.
- **Mass/inertia:** 22 `<inertial>` elements, summing to 67.58 kg for the
  Standard. Full inertia tensors (`fullinertia`) are used, not just diagonal
  values.
- **Joint limits:** URDF has `lower`, `upper`, `effort`, and `velocity`.
  Examples: shoulder/elbow classes at 137 N·m and 19.38 rad/s; hip/knee classes
  at 363 N·m and 20 rad/s; ankle roll at 50 N·m and 23.76 rad/s.
- **Foot contact:** each ankle has a box collider, half-extents
  `0.15 0.055 0.03`, offset `0.045 0 -0.045`. Other collision geometry is
  primitive cylinders, boxes, and spheres. This is a simplified collision model,
  not the visual mesh.
- **Default pose:** the model-repository MJCF has **no `<keyframe>`**. The
  official simulation repo’s `dr02_std/model/dr02_std.xml` adds a `default`
  keyframe at base `z = 0.905 m` with all 21 joints at zero, plus uniform
  `armature="0.01"`, `damping="0.1"`, `frictionloss="0.1"`.

### What is missing or separate for DR02

| Item | Status | Consequence |
| --- | --- | --- |
| High-resolution meshes | **Separate public Drive download** | The GitHub meshes are the low-resolution compatibility set. |
| Per-joint identified actuator dynamics | **Partial** | The simulation model uses uniform armature/damping/friction. It is not presented as a per-motor bench identification. Request motor datasheets / identified parameters for high-fidelity torque control. |
| End effectors | **Not modeled** | Standard arms end in round caps; the Pro’s optional gripper/dexterous hand is not part of the base model. Request the specific end-effector description if tracking or manipulating with it. |
| Default pose in model repo | **Missing there** | Available from the simulation repo keyframe, or set zero pose explicitly. |
| Hardware SDK | **Public** | `deep-robotics-sdk2`, `deep-robotics-msg`, simulation, retarget, mimic, teleoperate, and RL repos are linked from the official resources page. |

### DR02 request path

- Public model issues: https://github.com/DeepRoboticsLab/deep_robotics_model/issues
- Developer centre: https://developer.deeprobotics.cn/docs/dr02/
- SDK2: https://github.com/DeepRoboticsLab/deep-robotics-sdk2
- Simulation: https://github.com/DeepRoboticsLab/deep-robotics-simulation
- Motion retargeting: https://github.com/DeepRoboticsLab/deep-robotics-retarget
- Motion tracking / mimic: https://github.com/DeepRoboticsLab/deep-robotics-mimic
- Sales / configuration: https://www.deeprobotics.cn/en/products/detail/5.html
- US product page: https://www.deeprobotics.us/products/dr02/

For a model-only Rust integration, **no vendor request is required**. The URDF,
MJCF, USD, meshes, limits, inertias, contacts, and a simulation keyframe are all
public.

## A2 and the X2 fallback

A2 is the one real AgiBot gap:

- No A2 description repository exists in the `AgibotTech` organization. The
  organization’s public description repos are `agibot_x2_urdf`,
  `A3-A3U-robot-model`, `A3_Ultra_usd`, and hand-only AgiLink repos.
- GMR issue #124 (opened 2025-12-17) explicitly asks for A2 URDF/USD, notes that
  the official website had no public download, and remains open with no comments.
- A2 AimDK documentation exists, but documentation is not a model.

If an AgiBot fallback is needed while A2 assets remain unavailable, use
`AgibotTech/agibot_x2_urdf` (Mulan PSL v2). It covers X2 Ultra and X2 EDU, not
A2. For the A3 target, use the A3 repository instead; X2 is a different robot.

## Minimal manifest for the Rust motion-tracking stack

`crates/nabla-mimic/src/robot.rs` currently exposes a `RobotSpec` seam but only
constructs the G1 layout: 29 joints, 30 links, 6 foot capsules, 14 tracked
bodies. A3 and DR02 need a derived `geometry.json`, a new `RobotSpec`
constructor, and the fixed-size 29-joint storage lifted (see
[`robot-spec.md`](robot-spec.md)). No Rust source was changed for this note.

| Asset / spec | A3 | DR02 Standard | DR02 Pro | Notes |
| --- | --- | --- | --- | --- |
| URDF | Public | Public | Public | Primary kinematic tree |
| MJCF | Public | Public | Public | Includes actuators/contacts |
| USD | Base A3 missing; Ultra only | Public | Public | A3 can be converted |
| STL meshes | Public | Public (low-res) | Public (low-res) | DR02 high-res on Drive |
| Joint names/order | Public | Public | Public | Must match SDK order if deploying |
| Position limits | Public | Public | Public | MJCF `range`; URDF `limit` |
| Velocity limits | Public (URDF) | Public (URDF) | Public (URDF) | MJCF alone may omit them |
| Effort limits | Public | Public | Public | MJCF `actuatorfrcrange`; URDF `effort` |
| Mass / COM / inertia | Public | Public | Public | A3 57.98 kg model sum; DR02 67.58 kg |
| Armature / damping / friction | Public, calibrated | Public, uniform | Public, uniform | A3 `aimrt_mujoco_sim_a3`; DR02 sim |
| Foot/contact geometry | Public spheres + sites | Public box | Public box | Convert to capsules for `RobotSpec` |
| Default standing pose | Public keyframe | Public sim keyframe | Public sim keyframe | A3 keyframe in model repo too |
| Optional hands/end effectors | Separate | Not modeled | Not modeled | Request only if needed |
| SDK / hardware interface | Login-gated | Public | Public | Not required for model import |

### Mapping notes

- **A3:** 31 actuated joints, qpos width 38, qvel width 37. Candidate tracked
  bodies: `pelvis_link`, `torso_Link`, knees, ankles, shoulders, elbows, wrists.
  Torso reference: `torso_Link`. Feet are sphere-sampled soles; `left_foot` and
  `right_foot` sites give the contact frame.
- **DR02 Standard:** 21 actuated joints, qpos width 28, qvel width 27. Candidate
  tracked bodies: `base_link`, `body`, knees, ankles, shoulders, elbows. Torso
  reference: `body`. Feet are boxes on `left_ankle_x_link` /
  `right_ankle_x_link`.
- **DR02 Pro:** 31 actuated joints, qpos width 38, qvel width 37. Adds neck and
  wrist joints; use the Pro URDF/MJCF, not the Standard one.
- **Quaternion order:** verify the expected order against
  `crates/nabla-mimic/assets/g1.json` before writing a converter. URDF and MJCF
  both store `w x y z`, but the Rust struct’s convention should be checked
  rather than assumed.
- **Joint sign/order:** the MuJoCo model, URDF, SDK, and HAL may disagree on
  serial joint order. Use the vendor’s documented order only for hardware; for
  simulation, preserve the MJCF order used by the source model.

### If a vendor request becomes necessary

For the base simulation model, neither vendor needs to be contacted. The
following list is the minimum to ask for only when the public assets do not cover
the use case.

**AgiBot A3**

1. A base-A3 USD for the exact hardware revision (T3.0 or P1.0), if the pipeline
   cannot consume URDF/MJCF.
2. The optional Agile 2026 or Professional 2026 hand description: URDF, meshes,
   joint limits, mimic constraints, masses, and inertias.
3. AimDK/AimSim credentials or an offline package, if AgiBot’s own controller and
   hardware-compatible topics are required.
4. Full-resolution visual meshes, only if the published STL set is insufficient
   for rendering or perception.
5. Motor datasheets or identified torque-speed/thermal limits, only for fidelity
   beyond the published bench-fitted `armature`/`damping`/`frictionloss`.

**DEEP Robotics DR02**

1. A versioned high-resolution mesh archive, if the public Google Drive link is
   not acceptable as a dependency. The low-resolution meshes are already in the
   GitHub repository.
2. The end-effector description for the specific gripper or dexterous hand, if it
   must be modeled. The base URDF/MJCF does not include it.
3. Per-joint motor datasheets and identified actuator parameters (armature,
   torque-speed curve, thermal limits) for high-fidelity torque control. The
   public simulation uses uniform armature/damping/friction.
4. Confirmation of the exact hardware revision’s mass, inertia, and joint
   zero/sign convention if the deployed unit differs from the published model.

## Reproduction checks

The counts and masses above come from the raw public files, not from the
vendors’ prose:

```sh
# A3
curl -sL https://raw.githubusercontent.com/AgibotTech/A3-A3U-robot-model/main/a3_t2d5/mjcf/a3_t2d5.xml
grep -c "<joint "        # 32 = 31 hinge + free root
grep -c "<motor "        # 31
grep -c "<inertial"      # 32; sum mass = 57.98 kg
grep -n "<keyframe"      # standing qpos

# DR02 Standard
curl -sL https://raw.githubusercontent.com/DeepRoboticsLab/deep_robotics_model/main/DR02/urdf/standard/DR02-std.urdf
grep -c "<joint"         # 23 = 21 revolute + 2 fixed
curl -sL https://raw.githubusercontent.com/DeepRoboticsLab/deep_robotics_model/main/DR02/mjcf/standard/DR02_std.xml
grep -c "<motor "        # 21
grep -c "<inertial"      # 22; sum mass = 67.58 kg

# DR02 simulation default pose and actuator parameters
curl -sL https://raw.githubusercontent.com/DeepRoboticsLab/deep-robotics-simulation/main/dr02_std/model/dr02_std.xml
grep -n "<keyframe\|armature"   # default keyframe; armature 0.01
```

## What this note does not claim

- It does not claim hardware validation of either model.
- It does not claim the published collision models are exact enough for
  safety-critical control.
- It does not copy or vendor any vendor mesh or model file into this repository.
- It does not treat a third-party re-host (ARMOR, Global Robot Index, etc.) as a
  primary source; all availability claims above point at vendor-controlled
  repositories or documentation.
