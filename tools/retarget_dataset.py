#!/usr/bin/env python3
"""Unified robot-agnostic dataset preparation script (LAFAN1 + OmniXtreme -> 50 Hz wxyz .npz).

Supports any robot registered in HHTools + exported in `runs/models/<robot>.json`
(currently preconfigured for `rp1` and `g1`).

- `lafan1`: Retargets canonical 40 (or all 77) Ubisoft LAFAN1 BVH clips via HHTools FRAX/EMR
  (with floor & self-collision barriers), applies Qiayuan-Liao-style clean time cuts for known
  non-flat bad segments (e.g. `walk3_subject3` after 155 s), resamples to 50 Hz `wxyz` `.npz`.
- `omnixtreme`:
  - For `g1`: splits native 50 Hz `datasets/raw/omnixtreme_g1/motion.npz` directly (zero 30 Hz roundtrip).
  - For `rp1` (or any non-G1 robot): runs HHTools Robot-to-Robot (R2R) FRAX/EMR directly at
    native 50 Hz from the 14 G1 OmniXtreme clips -> target robot 50 Hz `wxyz` `.npz`.

Run with HHTools' uv environment:
  datasets/tools/human-humanoid-tools/.venv/bin/python tools/retarget_dataset.py \
      --robot rp1 --dataset omnixtreme
  datasets/tools/human-humanoid-tools/.venv/bin/python tools/retarget_dataset.py \
      --robot rp1 --dataset lafan1
  datasets/tools/human-humanoid-tools/.venv/bin/python tools/retarget_dataset.py \
      --robot g1 --dataset lafan1 --apply-cuts-only
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent

# Canonical 40 LAFAN1 clips (matches Unitree / BeyondMimic / XMimic benchmark).
CANONICAL_LAFAN1_40: Tuple[str, ...] = (
    "dance1_subject1",
    "dance1_subject2",
    "dance1_subject3",
    "dance2_subject1",
    "dance2_subject2",
    "dance2_subject3",
    "dance2_subject4",
    "dance2_subject5",
    "fallAndGetUp1_subject1",
    "fallAndGetUp1_subject4",
    "fallAndGetUp1_subject5",
    "fallAndGetUp2_subject2",
    "fallAndGetUp2_subject3",
    "fallAndGetUp3_subject1",
    "fight1_subject2",
    "fight1_subject3",
    "fight1_subject5",
    "fightAndSports1_subject1",
    "fightAndSports1_subject4",
    "jumps1_subject1",
    "jumps1_subject2",
    "jumps1_subject5",
    "run1_subject2",
    "run1_subject5",
    "run2_subject1",
    "run2_subject4",
    "sprint1_subject2",
    "sprint1_subject4",
    "walk1_subject1",
    "walk1_subject2",
    "walk1_subject5",
    "walk2_subject1",
    "walk2_subject3",
    "walk2_subject4",
    "walk3_subject1",
    "walk3_subject2",
    "walk3_subject3",
    "walk3_subject4",
    "walk3_subject5",
    "walk4_subject1",
)

# Robot-agnostic time cuts (seconds) for known non-flat floating segments in raw LAFAN1 mocap.
# Timestamps come from the original human BVH, so they apply identically to G1, RP1, etc.
LAFAN1_FLAT_CUTS_SEC: Dict[str, Tuple[float, float]] = {
    # 173..246 s is kneeling/crawling on an obstacle -> 8..20 cm sustained floating on flat ground.
    "walk3_subject3": (0.0, 155.0),
    # 200.7..203.2 s has 2.4 s sustained floating (>11 cm) during low crouch transition.
    "fight1_subject3": (0.0, 199.0),
    # 209..240 s has a 3.3 s floating platform/crawl transition + heavy ground penetration.
    "jumps1_subject2": (0.0, 208.0),
}

ROBOT_DEFAULTS: Dict[str, Dict[str, str]] = {
    "rp1": {
        "hhtools_preset": "rp1",
        "model_json": "runs/models/rp1.json",
        "dataset_dir": "datasets/retargeted/roboparty_rp1",
    },
    "g1": {
        "hhtools_preset": "g1_29dof",
        "model_json": "runs/models/g1.json",
        "dataset_dir": "datasets/retargeted/unitree_g1",
    },
}


def load_model_joint_names(model_json: Path) -> List[str]:
    m = json.loads(model_json.read_text(encoding="utf-8"))
    return [j["name"] for j in m["joints"] if j["kind"] != "Free"]


def normalize_quat_wxyz(q: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    norm = np.maximum(norm, 1e-12)
    q = q / norm
    # Canonical hemisphere continuity
    for i in range(1, len(q)):
        if float(np.dot(q[i - 1], q[i])) < 0.0:
            q[i] = -q[i]
    return q


def slerp_batch(qa: np.ndarray, qb: np.ndarray, w: np.ndarray) -> np.ndarray:
    dot = np.sum(qa * qb, axis=-1, keepdims=True)
    qb = np.where(dot < 0.0, -qb, qb)
    dot = np.clip(np.abs(dot), 0.0, 1.0)
    theta = np.arccos(dot)
    sin_t = np.sin(theta)
    w_col = w[:, None]
    small = sin_t < 1e-6
    wa = np.where(small, 1.0 - w_col, np.sin((1.0 - w_col) * theta) / np.where(small, 1.0, sin_t))
    wb = np.where(small, w_col, np.sin(w_col * theta) / np.where(small, 1.0, sin_t))
    out = wa * qa + wb * qb
    out /= np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-12)
    return out


def resample_qpos_wxyz(qpos: np.ndarray, src_fps: float, dst_fps: float) -> np.ndarray:
    if abs(src_fps - dst_fps) < 1e-4:
        return qpos.astype(np.float32, copy=True)
    t_src = qpos.shape[0]
    duration = (t_src - 1) / src_fps
    dt = 1.0 / dst_fps
    # mjlab endpoint-preserving grid count
    n = max(2, int(math.floor(duration / dt + 1e-6)) + 1)
    x = (np.arange(n, dtype=np.float64) * dt) * src_fps
    i0 = np.minimum(np.floor(x).astype(np.int64), t_src - 2)
    i1 = i0 + 1
    w = np.clip(x - i0, 0.0, 1.0)

    out = (1.0 - w[:, None]) * qpos[i0] + w[:, None] * qpos[i1]
    out[:, 3:7] = slerp_batch(qpos[i0, 3:7], qpos[i1, 3:7], w)
    return out.astype(np.float32)


def slice_qpos_time(qpos: np.ndarray, fps: float, cut: Optional[Tuple[float, float]]) -> np.ndarray:
    if cut is None:
        return qpos
    t0, t1 = cut
    i0 = max(0, int(round(t0 * fps)))
    i1 = min(qpos.shape[0], int(round(t1 * fps)) + 1)
    if i1 - i0 < 2:
        raise ValueError(f"time cut {cut} leaves fewer than 2 frames ({i1 - i0})")
    return qpos[i0:i1]


def retargeted_to_qpos_wxyz(
    retargeted,
    target_joint_names: Sequence[str],
    dst_fps: float,
    cut: Optional[Tuple[float, float]],
) -> np.ndarray:
    jq = np.asarray(retargeted.joint_q, dtype=np.float64)
    dof_names = list(retargeted.dof_names)
    dof_idx = {name: idx for idx, name in enumerate(dof_names)}
    missing = [name for name in target_joint_names if name not in dof_idx]
    if missing:
        raise ValueError(f"target model joints missing from HHTools output: {missing}")

    # HHTools RetargetedMotion.joint_q stores root as [px, py, pz, qx, qy, qz, qw]
    pos = jq[:, 0:3]
    q_wxyz = np.stack([jq[:, 6], jq[:, 3], jq[:, 4], jq[:, 5]], axis=-1)
    q_wxyz = normalize_quat_wxyz(q_wxyz)
    joints = np.stack([jq[:, 7 + dof_idx[name]] for name in target_joint_names], axis=-1)

    qpos = np.concatenate([pos, q_wxyz, joints], axis=-1)
    src_fps = float(retargeted.sample_rate)
    qpos = slice_qpos_time(qpos, src_fps, cut)
    qpos = resample_qpos_wxyz(qpos, src_fps, dst_fps)
    return qpos


def save_surprise_npz(path: Path, qpos: np.ndarray, fps: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        qpos=np.asarray(qpos, dtype=np.float32),
        fps=np.float32(fps),
    )


def ensure_g1_omnixtreme_csvs(g1_npz_dir: Path, csv_dir: Path, g1_model_json: Path) -> None:
    jnames = load_model_joint_names(g1_model_json)
    header = "time,root_x,root_y,root_z,root_qx,root_qy,root_qz,root_qw," + ",".join(
        f"dof_{n}" for n in jnames
    )
    csv_dir.mkdir(parents=True, exist_ok=True)
    for npz_path in sorted(g1_npz_dir.glob("*.npz")):
        out_csv = csv_dir / f"{npz_path.stem}.csv"
        if out_csv.exists():
            continue
        with np.load(npz_path) as data:
            qpos = np.asarray(data["qpos"], dtype=np.float64)
            fps = float(data["fps"]) if "fps" in data else 50.0
        dt = 1.0 / fps
        with out_csv.open("w", encoding="utf-8") as fh:
            fh.write(f"# num_dofs: {len(jnames)}\n# robot: g1_29dof\n# sample_rate: {fps:.6f}\n")
            fh.write(header + "\n")
            for t in range(qpos.shape[0]):
                r = qpos[t]
                vals = [
                    f"{t * dt:.6f}",
                    f"{r[0]:.6f}",
                    f"{r[1]:.6f}",
                    f"{r[2]:.6f}",
                    f"{r[4]:.6f}",
                    f"{r[5]:.6f}",
                    f"{r[6]:.6f}",
                    f"{r[3]:.6f}",
                ]
                vals.extend(f"{v:.6f}" for v in r[7:])
                fh.write(",".join(vals) + "\n")


def run_lafan1(
    *,
    hhtools_preset: str,
    model_json: Path,
    in_bvh_dir: Path,
    out_dir: Path,
    clips: Sequence[str],
    dst_fps: float,
    apply_cuts: bool,
    skip_existing: bool,
) -> int:
    from hhtools.io.datasets import get_dataset
    from hhtools.retarget.calibration import load_calibration, resolve_calibration_file
    from hhtools.retarget.frax_backend import FraxPipeline
    from hhtools.robot.loader import load_robot
    from hhtools.robot.registry import get as get_preset
    from hhtools.robot.registry import refresh
    from hhtools.robot.retarget_profile import (
        build_feet_stabilizer_config,
        build_pipeline_config_for_preset,
        build_scaler_config_for_robot,
    )

    refresh()
    preset = get_preset(hhtools_preset)
    robot_model = load_robot(preset)
    cal_path = resolve_calibration_file(preset.urdf_path.parent, "lafan_bvh")
    if cal_path is None:
        raise RuntimeError(f"missing lafan_bvh calibration for {hhtools_preset}")
    calibration = load_calibration(cal_path)
    target_joint_names = load_model_joint_names(model_json)

    adapter = get_dataset("lafan")(root=in_bvh_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    todo = []
    for stem in clips:
        out_path = out_dir / f"{stem}.npz"
        if skip_existing and out_path.exists():
            continue
        bvh_path = in_bvh_dir / f"{stem}.bvh"
        if not bvh_path.exists():
            print(f"WARN: missing {bvh_path}, skipping", file=sys.stderr)
            continue
        todo.append(stem)

    print(
        f"[LAFAN1] robot={hhtools_preset} ({len(target_joint_names)} DoF) -> {out_dir} "
        f"({len(todo)}/{len(clips)} clips to run, fps={dst_fps:g}, cuts={'on' if apply_cuts else 'off'})"
    )
    t_all = time.perf_counter()
    ok = 0
    for idx, stem in enumerate(todo, start=1):
        t0 = time.perf_counter()
        cut = LAFAN1_FLAT_CUTS_SEC.get(stem) if apply_cuts else None
        motion = adapter.load_motion(f"{stem}.bvh")
        # Slice raw motion BEFORE IK when cutting a trailing bad segment -> saves compute too!
        if cut is not None:
            src_fps = float(getattr(motion, "framerate", getattr(motion, "fps", 30.0)))
            i0 = max(0, int(round(cut[0] * src_fps)))
            i1 = min(motion.num_frames, int(round(cut[1] * src_fps)) + 1)
            motion.positions = motion.positions[i0:i1]
            motion.quaternions = motion.quaternions[i0:i1]
            cut_post = None
        else:
            cut_post = None

        scaler_cfg = build_scaler_config_for_robot(
            calibration, robot_model, motion, human_height=None
        )
        pipeline_cfg = build_pipeline_config_for_preset(preset, "lafan_bvh", ik_iterations=50)
        feet_cfg = (
            build_feet_stabilizer_config(preset, "lafan_bvh", model=robot_model)
            if pipeline_cfg.apply_feet_stabilizer
            else None
        )
        pipe = FraxPipeline(
            robot_model,
            scaler_config=scaler_cfg,
            feet_stabilizer_config=feet_cfg,
            pipeline_config=pipeline_cfg,
        )
        retargeted = pipe.run(motion)
        qpos = retargeted_to_qpos_wxyz(retargeted, target_joint_names, dst_fps, cut_post)
        save_surprise_npz(out_dir / f"{stem}.npz", qpos, dst_fps)
        ok += 1
        dt = time.perf_counter() - t0
        print(
            f"  [{idx:2d}/{len(todo)}] {stem:30s} -> {qpos.shape[0]:5d} frames "
            f"({qpos.shape[0] / dst_fps:5.1f}s @ {dst_fps:g} Hz) in {dt:.1f}s",
            flush=True,
        )

    print(f"[LAFAN1] Done: {ok} clip(s) written in {time.perf_counter() - t_all:.1f}s")
    return 0


def run_omnixtreme_r2r(
    *,
    hhtools_preset: str,
    model_json: Path,
    g1_npz_dir: Path,
    g1_csv_cache: Path,
    out_dir: Path,
    clips: Optional[Sequence[str]],
    dst_fps: float,
    skip_existing: bool,
) -> int:
    from hhtools.retarget import robot_to_robot as r2r
    from hhtools.robot.loader import load_robot
    from hhtools.robot.registry import get as get_preset
    from hhtools.robot.registry import refresh

    ensure_g1_omnixtreme_csvs(g1_npz_dir, g1_csv_cache, REPO_ROOT / "runs/models/g1.json")

    refresh()
    src_preset = get_preset("g1_29dof")
    tgt_preset = get_preset(hhtools_preset)
    src_model = load_robot(src_preset)
    tgt_model = load_robot(tgt_preset)
    target_joint_names = load_model_joint_names(model_json)

    # Load or build zero-pose R2R calibration (both G1 and RP1 share arms-down rest pose).
    cal_path = tgt_preset.urdf_path.parent / "r2r_calibration_g1_29dof.yaml"
    if cal_path.exists():
        import yaml

        raw_cal = yaml.safe_load(cal_path.read_text(encoding="utf-8"))
        calib = {str(k): float(v) for k, v in raw_cal.get("calibrated_joint_q", {}).items()}
    else:
        calib = {name: 0.0 for name in tgt_model.dof_names}

    csv_paths = sorted(g1_csv_cache.glob("*.csv"))
    if clips:
        wanted = set(clips)
        csv_paths = [p for p in csv_paths if p.stem in wanted]
    todo = [p for p in csv_paths if not (skip_existing and (out_dir / f"{p.stem}.npz").exists())]

    print(
        f"[OmniXtreme R2R] g1_29dof -> {hhtools_preset} ({len(target_joint_names)} DoF) -> {out_dir} "
        f"({len(todo)}/{len(csv_paths)} clips, native {dst_fps:g} Hz)"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    ok = 0
    for idx, csv_path in enumerate(todo, start=1):
        t0 = time.perf_counter()
        traj = r2r.load_source_trajectory(csv_path, source_model=src_model, source_fps=50.0)
        motion = r2r.source_trajectory_to_motion(
            src_model,
            np.asarray(traj.joint_q, dtype=np.float32),
            traj.dof_names,
            framerate=float(traj.framerate),
            name=csv_path.stem,
        )
        retargeted = r2r.retarget_robot_to_robot(
            src_model,
            tgt_model,
            calibrated_joint_q=calib,
            source_motion=motion,
            backend="frax",
        )
        qpos = retargeted_to_qpos_wxyz(retargeted, target_joint_names, dst_fps, None)
        save_surprise_npz(out_dir / f"{csv_path.stem}.npz", qpos, dst_fps)
        ok += 1
        dt = time.perf_counter() - t0
        print(
            f"  [{idx:2d}/{len(todo)}] {csv_path.stem:36s} -> {qpos.shape[0]:4d} frames "
            f"({qpos.shape[0] / dst_fps:4.1f}s @ {dst_fps:g} Hz) in {dt:.1f}s",
            flush=True,
        )

    print(f"[OmniXtreme R2R] Done: {ok} clip(s) written in {time.perf_counter() - t_all:.1f}s")
    return 0


def run_apply_cuts_in_place(npz_dir: Path, dst_fps: float) -> int:
    changed = 0
    for stem, cut in LAFAN1_FLAT_CUTS_SEC.items():
        path = npz_dir / f"{stem}.npz"
        if not path.exists():
            continue
        with np.load(path) as data:
            qpos = np.asarray(data["qpos"], dtype=np.float32)
            fps = float(data["fps"]) if "fps" in data else dst_fps
        trimmed = slice_qpos_time(qpos, fps, cut)
        if trimmed.shape[0] != qpos.shape[0]:
            save_surprise_npz(path, trimmed, fps)
            changed += 1
            print(
                f"  trimmed {path.name}: {qpos.shape[0]} -> {trimmed.shape[0]} frames "
                f"({qpos.shape[0]/fps:.1f}s -> {trimmed.shape[0]/fps:.1f}s)"
            )
    print(f"[cuts] Applied flat cuts to {changed} clip(s) in {npz_dir}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", required=True, help="Robot ID (e.g. rp1, g1)")
    parser.add_argument(
        "--dataset",
        required=True,
        choices=("lafan1", "omnixtreme", "all"),
        help="Dataset to generate (lafan1, omnixtreme, or all)",
    )
    parser.add_argument("--hhtools-preset", default=None, help="Override HHTools robot preset name")
    parser.add_argument("--model", type=Path, default=None, help="Override runs/models/<robot>.json")
    parser.add_argument("--out", type=Path, default=None, help="Override output directory")
    parser.add_argument("--fps", type=float, default=50.0, help="Target output FPS (default: 50)")
    parser.add_argument("--all-77", action="store_true", help="For lafan1: use all 77 BVHs instead of canonical 40")
    parser.add_argument("--no-cuts", action="store_true", help="Disable flat-ground time cuts on known floating segments")
    parser.add_argument("--skip-existing", action="store_true", help="Skip clips whose output .npz already exists")
    parser.add_argument("--clip", action="append", help="Process only this clip stem (repeatable)")
    parser.add_argument(
        "--apply-cuts-only",
        action="store_true",
        help="Apply LAFAN1_FLAT_CUTS_SEC in-place to existing 50 Hz .npz files without re-retargeting",
    )
    args = parser.parse_args(argv)

    defaults = ROBOT_DEFAULTS.get(args.robot)
    if defaults is None and (args.hhtools_preset is None or args.model is None or args.out is None):
        parser.error(f"unknown robot {args.robot!r}; pass --hhtools-preset, --model, and --out")

    preset = args.hhtools_preset or defaults["hhtools_preset"]
    model_json = args.model or (REPO_ROOT / defaults["model_json"])
    base_out = args.out or (REPO_ROOT / defaults["dataset_dir"])

    datasets_to_run = ["lafan1", "omnixtreme"] if args.dataset == "all" else [args.dataset]
    for ds in datasets_to_run:
        out_dir = base_out if (args.out is not None and args.dataset != "all") else (base_out / ds)
        if ds == "lafan1":
            if args.apply_cuts_only:
                run_apply_cuts_in_place(out_dir, args.fps)
                continue
            in_bvh = REPO_ROOT / "datasets/raw/lafan1_bvh"
            if args.clip:
                clips = list(args.clip)
            elif args.all_77:
                clips = sorted(p.stem for p in in_bvh.glob("*.bvh"))
            else:
                clips = list(CANONICAL_LAFAN1_40)
            run_lafan1(
                hhtools_preset=preset,
                model_json=model_json,
                in_bvh_dir=in_bvh,
                out_dir=out_dir,
                clips=clips,
                dst_fps=args.fps,
                apply_cuts=not args.no_cuts,
                skip_existing=args.skip_existing,
            )
        elif ds == "omnixtreme":
            if args.robot == "g1":
                raw_src = REPO_ROOT / "datasets/raw/omnixtreme_g1/motion.npz"
                if not raw_src.exists():
                    alt = REPO_ROOT / "datasets/retargeted/unitree_g1/omnixtreme/source/motion.npz"
                    if alt.exists():
                        raw_src.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(alt), str(raw_src))
                        try:
                            alt.parent.rmdir()
                        except OSError:
                            pass
                import subprocess

                subprocess.run(
                    [
                        sys.executable,
                        str(REPO_ROOT / "tools/split_omnixtreme_npz.py"),
                        str(raw_src),
                        str(out_dir),
                    ],
                    check=True,
                )
            else:
                run_omnixtreme_r2r(
                    hhtools_preset=preset,
                    model_json=model_json,
                    g1_npz_dir=REPO_ROOT / "datasets/retargeted/unitree_g1/omnixtreme",
                    g1_csv_cache=REPO_ROOT / "datasets/raw/g1_omnixtreme_50hz_csv",
                    out_dir=out_dir,
                    clips=args.clip,
                    dst_fps=args.fps,
                    skip_existing=args.skip_existing,
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
