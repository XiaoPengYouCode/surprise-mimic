#!/usr/bin/env python3
"""Read-only FK ground-contact & floating audit for 50 Hz wxyz `.npz` motion datasets.

Uses the exact collision geometry in an exported `runs/models/<robot>.json` (robot-agnostic:
works for RP1, RPO, G1, A3, PM01, DR02, Beni, etc.) to inspect foot/body ground clearance
without modifying any motion data. Reports sustained floating (>5 cm for >=0.5 s) and
severe ground penetration (<-5 cm for >=0.5 s) with exact 1-based `--frame-range` windows so
bad segments can be cleanly trimmed with `tools/convert_csv_to_npz.py`.

Pure Python 3 standard library (no NumPy / MuJoCo required).

Example:
  python3 tools/audit_npz.py --model runs/models/g1.json datasets/retargeted/unitree_g1/lafan1
  python3 tools/audit_npz.py --model runs/models/rp1.json datasets/retargeted/roboparty_rp1/lafan1
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import struct
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple


def qmul(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def qrot(q: Tuple[float, float, float, float], v: Sequence[float]) -> Tuple[float, float, float]:
    w, x, y, z = q
    vx, vy, vz = v[0], v[1], v[2]
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return (
        vx + w * tx + (y * tz - z * ty),
        vy + w * ty + (z * tx - x * tz),
        vz + w * tz + (x * ty - y * tx),
    )


def qaxis(axis: Sequence[float], ang: float) -> Tuple[float, float, float, float]:
    h = 0.5 * ang
    s = math.sin(h)
    return (math.cos(h), axis[0] * s, axis[1] * s, axis[2] * s)


def geom_min_z(g: Dict[str, Any], bx: Tuple[float, float, float], bq: Tuple[float, float, float, float]) -> float:
    gp = qrot(bq, g["pos"])
    cz = bx[2] + gp[2]
    kind = g["kind"]
    sz = g["size"]
    if kind == "Sphere":
        return cz - sz[0]
    if kind == "Capsule":
        gq = qmul(bq, tuple(g["quat"]))
        return cz - abs(qrot(gq, (0.0, 0.0, 1.0))[2]) * sz[1] - sz[0]
    if kind == "Box":
        gq = qmul(bq, tuple(g["quat"]))
        ex = abs(qrot(gq, (1.0, 0.0, 0.0))[2]) * sz[0]
        ey = abs(qrot(gq, (0.0, 1.0, 0.0))[2]) * sz[1]
        ez = abs(qrot(gq, (0.0, 0.0, 1.0))[2]) * sz[2]
        return cz - (ex + ey + ez)
    if kind == "Cylinder":
        gq = qmul(bq, tuple(g["quat"]))
        ax_z = abs(qrot(gq, (0.0, 0.0, 1.0))[2])
        sin_t = math.sqrt(max(0.0, 1.0 - ax_z * ax_z))
        return cz - ax_z * sz[1] - sin_t * sz[0]
    return cz


class ModelFk:
    def __init__(self, model_path: Path) -> None:
        m = json.loads(model_path.read_text(encoding="utf-8"))
        self.robot: str = m["robot"]
        self.bodies: List[Dict[str, Any]] = m["bodies"]
        self.joints: List[Dict[str, Any]] = m["joints"]
        self.geoms: List[Dict[str, Any]] = m["geoms"]
        self.init_qpos: List[float] = m["init_qpos"]
        self.nq: int = len(self.init_qpos)

        self.body_joints: List[List[Dict[str, Any]]] = [[] for _ in range(len(self.bodies))]
        for j in self.joints:
            self.body_joints[j["body"]].append(j)

        foot_names = set(m.get("foot_geoms", []))
        self.foot_geoms = [g for g in self.geoms if g["name"] in foot_names]
        self.coll_geoms = [g for g in self.geoms if g["body"] != 0]
        if not self.foot_geoms:
            self.foot_geoms = self.coll_geoms

    def min_z(self, qpos: Sequence[float]) -> Tuple[float, float]:
        nb = len(self.bodies)
        xpos: List[Tuple[float, float, float]] = [(0.0, 0.0, 0.0)] * nb
        xquat: List[Tuple[float, float, float, float]] = [(1.0, 0.0, 0.0, 0.0)] * nb
        for bi in range(1, nb):
            b = self.bodies[bi]
            p = b["parent"]
            px, pq = xpos[p], xquat[p]
            js = self.body_joints[bi]
            if js and js[0]["kind"] == "Free":
                a = js[0]["qposadr"]
                xpos[bi] = (qpos[a], qpos[a + 1], qpos[a + 2])
                xquat[bi] = (qpos[a + 3], qpos[a + 4], qpos[a + 5], qpos[a + 6])
            else:
                dp = qrot(pq, b["pos"])
                bx = (px[0] + dp[0], px[1] + dp[1], px[2] + dp[2])
                bq = qmul(pq, tuple(b["quat"]))
                for j in js:
                    if j["kind"] == "Hinge":
                        ang = qpos[j["qposadr"]]
                        jp = j["pos"]
                        if jp[0] != 0.0 or jp[1] != 0.0 or jp[2] != 0.0:
                            aw = qrot(bq, jp)
                            aw = (bx[0] + aw[0], bx[1] + aw[1], bx[2] + aw[2])
                            bq = qmul(bq, qaxis(j["axis"], ang))
                            na = qrot(bq, jp)
                            bx = (aw[0] - na[0], aw[1] - na[1], aw[2] - na[2])
                        else:
                            bq = qmul(bq, qaxis(j["axis"], ang))
                xpos[bi] = bx
                xquat[bi] = bq
        foot_z = min(geom_min_z(g, xpos[g["body"]], xquat[g["body"]]) for g in self.foot_geoms)
        all_z = min(geom_min_z(g, xpos[g["body"]], xquat[g["body"]]) for g in self.coll_geoms)
        return foot_z, all_z


def read_npz_qpos(path: Path) -> Tuple[int, int, float, Tuple[float, ...]]:
    with zipfile.ZipFile(path, "r") as zf:
        names = set(zf.namelist())
        if "qpos.npy" not in names:
            raise ValueError("missing qpos.npy")
        data = zf.read("qpos.npy")
        fps = 50.0
        if "fps.npy" in names:
            fdata = zf.read("fps.npy")
            fmaj = fdata[6]
            fhlen = struct.unpack("<H", fdata[8:10])[0] if fmaj == 1 else struct.unpack("<I", fdata[8:12])[0]
            foff = 10 if fmaj == 1 else 12
            fhdr = ast.literal_eval(fdata[foff : foff + fhlen].decode("latin1").strip())
            ffmt = {"<f4": "f", "<f8": "d", "<i4": "i", "<i8": "q"}[fhdr["descr"]]
            fps = float(struct.unpack("<" + ffmt, fdata[foff + fhlen : foff + fhlen + struct.calcsize("<" + ffmt)])[0])
    maj = data[6]
    hlen = struct.unpack("<H", data[8:10])[0] if maj == 1 else struct.unpack("<I", data[8:12])[0]
    off = 10 if maj == 1 else 12
    hdr = ast.literal_eval(data[off : off + hlen].decode("latin1").strip())
    fmt = {"<f4": "f", "<f8": "d"}[hdr["descr"]]
    t_len, nq = hdr["shape"]
    vals = struct.unpack("<" + fmt * (t_len * nq), data[off + hlen :])
    return t_len, nq, fps, vals


def iter_npz_files(root: Path) -> Iterable[Path]:
    if root.is_file():
        yield root
        return
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for fn in sorted(filenames):
            if fn.endswith(".npz") and not fn.startswith("."):
                yield Path(dirpath) / fn


def find_runs(
    values: Sequence[float],
    predicate,
    stride: int,
    fps: float,
    min_sec: float,
) -> List[Tuple[int, int, float, float]]:
    min_samples = max(1, int(math.ceil(min_sec * fps / stride)))
    runs: List[Tuple[int, int, float, float]] = []
    i = 0
    n = len(values)
    while i < n:
        if predicate(values[i]):
            j = i
            while j < n and predicate(values[j]):
                j += 1
            if j - i >= min_samples:
                seg = values[i:j]
                f_start = i * stride + 1  # 1-based inclusive
                f_end = (j - 1) * stride + 1
                runs.append((f_start, f_end, sum(seg) / len(seg), max(seg, key=abs)))
            i = j
        else:
            i += 1
    return runs


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only FK ground-contact audit for 50 Hz wxyz .npz motions.")
    parser.add_argument("--model", type=Path, required=True, help="Exported robot model JSON (e.g. runs/models/rp1.json)")
    parser.add_argument("path", type=Path, help="Single .npz file or directory tree")
    parser.add_argument("--stride", type=int, default=5, help="Evaluate every N frames (default: 5 = 10 Hz at 50 Hz)")
    parser.add_argument("--float-m", type=float, default=0.05, help="Sustained floating threshold in meters (default: 0.05)")
    parser.add_argument("--float-sec", type=float, default=0.6, help="Minimum floating duration in seconds (default: 0.6)")
    parser.add_argument("--pen-m", type=float, default=-0.05, help="Sustained penetration threshold in meters (default: -0.05)")
    parser.add_argument("--pen-sec", type=float, default=0.6, help="Minimum penetration duration in seconds (default: 0.6)")
    args = parser.parse_args(argv)

    fk = ModelFk(args.model)
    init_fz, init_az = fk.min_z(fk.init_qpos)
    print(f"Model: {fk.robot} (nq={fk.nq}, foot_geoms={len(fk.foot_geoms)}, init_foot_z={init_fz:+.4f}m, init_all_z={init_az:+.4f}m)")

    files = list(iter_npz_files(args.path))
    if not files:
        print(f"No .npz files found in {args.path}", file=sys.stderr)
        return 1

    print(
        f"\n{'clip':42s} {'T':>6s} {'dur(s)':>7s} {'f_p15':>7s} {'f_p50':>7s} {'f_p95':>7s} {'a_p05':>7s} {'flags'}"
    )
    flagged: List[Tuple[Path, int, float, List[Tuple[int, int, float, float]], List[Tuple[int, int, float, float]]]] = []

    for path in files:
        rel = path.name if args.path.is_file() else str(path.relative_to(args.path))
        try:
            t_len, nq, fps, vals = read_npz_qpos(path)
        except Exception as exc:
            print(f"{rel:42s}  SKIP ({exc})")
            continue
        if nq != fk.nq:
            print(f"{rel:42s}  MISMATCH (nq={nq}, expected {fk.nq})")
            continue
        fzs: List[float] = []
        azs: List[float] = []
        for t in range(0, t_len, args.stride):
            fz, az = fk.min_z(vals[t * nq : (t + 1) * nq])
            fzs.append(fz)
            azs.append(az)

        sf = sorted(fzs)
        sa = sorted(azs)
        n = len(sf)
        f15 = sf[min(n - 1, int(0.15 * n))]
        f50 = sf[min(n - 1, int(0.50 * n))]
        f95 = sf[min(n - 1, int(0.95 * n))]
        a05 = sa[min(n - 1, int(0.05 * n))]

        float_runs = find_runs(azs, lambda v: v > args.float_m, args.stride, fps, args.float_sec)
        pen_runs = find_runs(azs, lambda v: v < args.pen_m, args.stride, fps, args.pen_sec)
        tags: List[str] = []
        if abs(f15) > 0.015:
            tags.append(f"z_bias={f15:+.3f}m")
        if float_runs:
            tags.append(f"FLOAT({len(float_runs)})")
        if pen_runs:
            tags.append(f"PEN({len(pen_runs)})")
        print(f"{rel:42s} {t_len:6d} {t_len / fps:7.1f} {f15:+7.3f} {f50:+7.3f} {f95:+7.3f} {a05:+7.3f} {' '.join(tags)}")
        if float_runs or pen_runs:
            flagged.append((path, t_len, fps, float_runs, pen_runs))

    if flagged:
        print(f"\nDetailed sustained anomalies ({len(flagged)} clip(s)):")
        for path, t_len, fps, float_runs, pen_runs in flagged:
            rel = path.name if args.path.is_file() else str(path.relative_to(args.path))
            print(f"  {rel} (T={t_len}, {t_len / fps:.1f}s @ {fps:g} Hz):")
            for a, b, avg, peak in float_runs:
                print(
                    f"    FLOAT >{args.float_m*100:.0f}cm: frames [{a}, {b}] "
                    f"({(a-1)/fps:.1f}s..{(b-1)/fps:.1f}s, dur={(b-a)/fps:.1f}s, avg={avg:+.3f}m, peak={peak:+.3f}m)"
                )
            for a, b, avg, peak in pen_runs:
                print(
                    f"    PEN   <{args.pen_m*100:.0f}cm: frames [{a}, {b}] "
                    f"({(a-1)/fps:.1f}s..{(b-1)/fps:.1f}s, dur={(b-a)/fps:.1f}s, avg={avg:+.3f}m, peak={peak:+.3f}m)"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
