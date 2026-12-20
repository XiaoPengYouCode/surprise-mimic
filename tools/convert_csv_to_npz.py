#!/usr/bin/env python3
"""Preprocess CSV or `.npz` motion clips into training-ready 50 Hz `wxyz` `.npz` archives.

Follows Qiayuan Liao's BeyondMimic (`whole_body_tracking`) / `mjlab` `csv_to_npz.py` philosophy:
- No hidden per-frame Z clamping or envelope hacks that distort dynamics.
- Explicit `--frame-range START END` (alias `--line-range`, 1-based inclusive) or
  `--time-range T0 T1` (seconds) to cut out bad segments cleanly offline.
- Optional constant `--z-offset` (meters, default 0.0) when calibrating a robot's base height.
- Pure Python 3 standard library (no NumPy / IsaacLab / MuJoCo required).

Output `.npz` schema:
  - `qpos`: float32 [T, 7 + nj] at 50 Hz in MuJoCo `wxyz` root quaternion order:
            [px, py, pz, qw, qx, qy, qz, j_0, ..., j_{nj-1}]
  - `fps`:  float32 scalar (50.0)

Examples:
  # Slice a 30 Hz xyzw CSV (1-based inclusive frames, BeyondMimic / mjlab style) -> 50 Hz wxyz .npz:
  python3 tools/convert_csv_to_npz.py walk3_subject3.csv walk3_subject3.npz \
      --input-fps 30 --output-fps 50 --frame-range 1 4650

  # Slice an existing 50 Hz wxyz .npz in-place by frame range or time range (seconds):
  python3 tools/convert_csv_to_npz.py datasets/retargeted/unitree_g1/lafan1/walk3_subject3.npz \
      datasets/retargeted/unitree_g1/lafan1/walk3_subject3.npz --time-range 0 155

  # Batch-convert a directory tree of 30 Hz xyzw CSVs -> 50 Hz wxyz .npz:
  python3 tools/convert_csv_to_npz.py raw_csv_dir out_npz_dir --input-fps 30 --output-fps 50
"""

from __future__ import annotations

import argparse
import ast
import math
import os
import struct
import sys
import zipfile
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple


def normalize_quat(w: float, x: float, y: float, z: float) -> Tuple[float, float, float, float]:
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12 or not math.isfinite(n):
        raise ValueError(f"degenerate quaternion ({w}, {x}, {y}, {z})")
    inv = 1.0 / n
    return (w * inv, x * inv, y * inv, z * inv)


def slerp(
    qa: Tuple[float, float, float, float],
    qb: Tuple[float, float, float, float],
    w: float,
) -> Tuple[float, float, float, float]:
    aw, ax, ay, az = qa
    bw, bx, by, bz = qb
    dot = aw * bw + ax * bx + ay * by + az * bz
    if dot < 0.0:
        bw, bx, by, bz = -bw, -bx, -by, -bz
        dot = -dot
    dot = max(-1.0, min(1.0, dot))
    theta = math.acos(dot)
    if theta < 1e-6:
        rw = aw * (1.0 - w) + bw * w
        rx = ax * (1.0 - w) + bx * w
        ry = ay * (1.0 - w) + by * w
        rz = az * (1.0 - w) + bz * w
    else:
        s = math.sin(theta)
        wa = math.sin((1.0 - w) * theta) / s
        wb = math.sin(w * theta) / s
        rw = aw * wa + bw * wb
        rx = ax * wa + bx * wb
        ry = ay * wa + by * wb
        rz = az * wa + bz * wb
    return normalize_quat(rw, rx, ry, rz)


def read_npy(data: bytes) -> Tuple[Tuple[int, ...], Tuple[float, ...]]:
    if len(data) < 10 or data[:6] != b"\x93NUMPY":
        raise ValueError("invalid .npy magic header")
    major = data[6]
    if major == 1:
        hlen = struct.unpack("<H", data[8:10])[0]
        off = 10
    elif major in (2, 3):
        hlen = struct.unpack("<I", data[8:12])[0]
        off = 12
    else:
        raise ValueError(f"unsupported .npy version {major}")
    hdr = ast.literal_eval(data[off : off + hlen].decode("latin1").strip())
    fmt_map = {"<f4": "f", "<f8": "d", "<i4": "i", "<i8": "q", "<u4": "I", "<u8": "Q"}
    descr = hdr["descr"]
    if descr not in fmt_map:
        raise ValueError(f"unsupported .npy dtype {descr}")
    shape = tuple(hdr["shape"])
    count = 1
    for dim in shape:
        count *= dim
    vals = struct.unpack("<" + fmt_map[descr] * count, data[off + hlen :])
    return shape, vals


def parse_npz(path: Path) -> Tuple[List[List[float]], float | None]:
    with zipfile.ZipFile(path, "r") as zf:
        names = set(zf.namelist())
        if "qpos.npy" not in names:
            raise ValueError(f"{path}: missing qpos.npy")
        shape, vals = read_npy(zf.read("qpos.npy"))
        fps: float | None = None
        if "fps.npy" in names:
            _, fps_vals = read_npy(zf.read("fps.npy"))
            if fps_vals:
                fps = float(fps_vals[0])
        elif "dt.npy" in names:
            _, dt_vals = read_npy(zf.read("dt.npy"))
            if dt_vals and dt_vals[0] > 0:
                fps = 1.0 / float(dt_vals[0])
    if len(shape) != 2 or shape[0] < 2 or shape[1] < 8:
        raise ValueError(f"{path}: invalid qpos shape {shape}")
    rows_n, cols_n = shape
    rows: List[List[float]] = []
    for i in range(rows_n):
        row = list(vals[i * cols_n : (i + 1) * cols_n])
        if any(not math.isfinite(v) for v in row):
            raise ValueError(f"{path}: non-finite value at frame {i}")
        qw, qx, qy, qz = normalize_quat(row[3], row[4], row[5], row[6])
        row[3], row[4], row[5], row[6] = qw, qx, qy, qz
        rows.append(row)
    return rows, fps


def parse_csv(path: Path, quat_order: str) -> List[List[float]]:
    rows: List[List[float]] = []
    width = None
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            s = line.strip()
            if not s:
                continue
            vals = [float(tok.strip()) for tok in s.split(",")]
            if width is None:
                width = len(vals)
                if width < 8:
                    raise ValueError(f"{path}:{line_no}: expected >= 8 columns, got {width}")
            elif len(vals) != width:
                raise ValueError(f"{path}:{line_no}: expected {width} columns, got {len(vals)}")
            if any(not math.isfinite(v) for v in vals):
                raise ValueError(f"{path}:{line_no}: non-finite number")
            if quat_order == "xyzw":
                qx, qy, qz, qw = vals[3], vals[4], vals[5], vals[6]
            elif quat_order == "wxyz":
                qw, qx, qy, qz = vals[3], vals[4], vals[5], vals[6]
            else:
                raise ValueError(f"unsupported quat_order: {quat_order}")
            qw, qx, qy, qz = normalize_quat(qw, qx, qy, qz)
            vals[3], vals[4], vals[5], vals[6] = qw, qx, qy, qz
            rows.append(vals)
    if len(rows) < 2:
        raise ValueError(f"{path}: clip needs at least 2 frames, got {len(rows)}")
    return rows


def slice_frames(
    rows: List[List[float]],
    src_fps: float,
    frame_range: Tuple[int, int] | None,
    time_range: Tuple[float, float] | None,
    path: Path,
) -> List[List[float]]:
    if frame_range is None and time_range is None:
        return rows
    total = len(rows)
    if frame_range is not None:
        start_1, end_1 = frame_range
        if start_1 < 1 or end_1 < start_1 or end_1 > total:
            raise ValueError(
                f"{path}: --frame-range {start_1} {end_1} out of bounds for {total} frames (1-based inclusive)"
            )
        sliced = rows[start_1 - 1 : end_1]
    else:
        assert time_range is not None
        t0, t1 = time_range
        if t0 < 0.0 or t1 <= t0:
            raise ValueError(f"{path}: invalid --time-range {t0} {t1}")
        i0 = max(0, int(round(t0 * src_fps)))
        i1 = min(total, int(round(t1 * src_fps)) + 1)
        sliced = rows[i0:i1]
    if len(sliced) < 2:
        raise ValueError(f"{path}: sliced clip has fewer than 2 frames ({len(sliced)})")
    return sliced


def resample_wxyz(
    raw: Sequence[Sequence[float]],
    src_fps: float,
    dst_fps: float,
) -> List[List[float]]:
    if abs(src_fps - dst_fps) < 1e-6:
        return [list(r) for r in raw]
    width = len(raw[0])
    duration = (len(raw) - 1) / src_fps
    output_dt = 1.0 / dst_fps
    # Matches mjlab MotionLoader._interpolate_motion: preserve exact endpoint when it lands on grid.
    n = max(2, int(math.floor(duration / output_dt + 1e-6)) + 1)
    out: List[List[float]] = []
    max_t = len(raw) - 2
    for i in range(n):
        x = (i * output_dt) * src_fps
        t = min(int(math.floor(x)), max_t)
        w = max(0.0, min(1.0, x - t))
        a = raw[t]
        b = raw[t + 1]
        q = [a[j] * (1.0 - w) + b[j] * w for j in range(width)]
        qa = (a[3], a[4], a[5], a[6])
        qb = (b[3], b[4], b[5], b[6])
        qw, qx, qy, qz = slerp(qa, qb, w)
        q[3], q[4], q[5], q[6] = qw, qx, qy, qz
        out.append(q)
    return out


def encode_npy_f32(values: Sequence[float], shape: Tuple[int, ...]) -> bytes:
    if not shape:
        shape_str = "()"
    elif len(shape) == 1:
        shape_str = f"({shape[0]},)"
    else:
        shape_str = "(" + ", ".join(str(d) for d in shape) + ")"
    header = f"{{'descr': '<f4', 'fortran_order': False, 'shape': {shape_str}, }}"
    preamble = 10
    pad = (64 - (preamble + len(header) + 1) % 64) % 64
    header_bytes = (header + (" " * pad) + "\n").encode("ascii")
    return (
        b"\x93NUMPY\x01\x00"
        + struct.pack("<H", len(header_bytes))
        + header_bytes
        + struct.pack(f"<{len(values)}f", *values)
    )


def write_npz(path: Path, poses: Sequence[Sequence[float]], fps: float, compressed: bool) -> None:
    rows = len(poses)
    cols = len(poses[0])
    flat = [v for row in poses for v in row]
    qpos_npy = encode_npy_f32(flat, (rows, cols))
    fps_npy = encode_npy_f32([fps], ())
    path.parent.mkdir(parents=True, exist_ok=True)
    comp = zipfile.ZIP_DEFLATED if compressed else zipfile.ZIP_STORED
    with zipfile.ZipFile(path, "w", compression=comp) as zf:
        zf.writestr("qpos.npy", qpos_npy)
        zf.writestr("fps.npy", fps_npy)


def iter_input_files(root: Path) -> Iterable[Path]:
    if root.is_file():
        yield root
        return
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for fn in sorted(filenames):
            if (fn.endswith(".csv") or fn.endswith(".npz")) and not fn.startswith("."):
                yield Path(dirpath) / fn


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert/slice CSV or .npz motion clips into preprocessed 50 Hz wxyz .npz files."
    )
    parser.add_argument("input", type=Path, help="Input .csv/.npz file or directory tree")
    parser.add_argument("output", type=Path, help="Output .npz file or directory")
    parser.add_argument(
        "--input-fps",
        "--src-fps",
        dest="src_fps",
        type=float,
        default=None,
        help="Source frame rate (default: 30 for .csv; read from file or 50 for .npz)",
    )
    parser.add_argument(
        "--output-fps",
        "--dst-fps",
        dest="dst_fps",
        type=float,
        default=50.0,
        help="Target NPZ frame rate (default: 50)",
    )
    parser.add_argument(
        "--frame-range",
        "--line-range",
        dest="frame_range",
        nargs=2,
        type=int,
        metavar=("START", "END"),
        help="1-based inclusive frame range [START, END] in source clip (BeyondMimic / mjlab style)",
    )
    parser.add_argument(
        "--time-range",
        nargs=2,
        type=float,
        metavar=("T0_SEC", "T1_SEC"),
        help="Time range [T0, T1] in seconds in source clip (mutually exclusive with --frame-range)",
    )
    parser.add_argument(
        "--z-offset",
        type=float,
        default=0.0,
        help="Optional constant root Z offset in meters added to every frame (default: 0.0)",
    )
    parser.add_argument(
        "--quat-order",
        choices=("xyzw", "wxyz"),
        default="xyzw",
        help="Root quaternion column order in input CSV (default: xyzw; ignored for .npz)",
    )
    parser.add_argument(
        "--tail-sec",
        type=float,
        default=0.0,
        help="Optional static hold seconds appended to each clip end after resampling (default: 0)",
    )
    parser.add_argument(
        "--uncompressed",
        action="store_true",
        help="Write ZIP_STORED (.npz) instead of ZIP_DEFLATED",
    )
    args = parser.parse_args(argv)

    if args.frame_range is not None and args.time_range is not None:
        parser.error("--frame-range and --time-range are mutually exclusive")
    if (args.frame_range is not None or args.time_range is not None) and not args.input.is_file():
        parser.error("--frame-range / --time-range can only be used with a single input file")
    if args.src_fps is not None and args.src_fps <= 0:
        parser.error("--input-fps must be positive")
    if args.dst_fps <= 0:
        parser.error("--output-fps must be positive")
    if args.tail_sec < 0:
        parser.error("--tail-sec must be >= 0")

    files = list(iter_input_files(args.input))
    if not files:
        print(f"No .csv or .npz files found in {args.input}", file=sys.stderr)
        return 1

    tail_frames = int(round(args.tail_sec * args.dst_fps))
    total_in = 0
    total_out = 0
    effective_src_fps = args.src_fps
    for src in files:
        if args.input.is_file():
            dst = args.output if args.output.suffix == ".npz" else args.output / f"{src.stem}.npz"
        else:
            rel = src.relative_to(args.input).with_suffix(".npz")
            dst = args.output / rel

        if src.suffix == ".npz":
            raw, detected_fps = parse_npz(src)
            src_fps = args.src_fps if args.src_fps is not None else (detected_fps or 50.0)
        else:
            raw = parse_csv(src, args.quat_order)
            src_fps = args.src_fps if args.src_fps is not None else 30.0
        effective_src_fps = src_fps

        sliced = slice_frames(
            raw,
            src_fps,
            tuple(args.frame_range) if args.frame_range is not None else None,
            tuple(args.time_range) if args.time_range is not None else None,
            src,
        )
        poses = resample_wxyz(sliced, src_fps, args.dst_fps)
        if args.z_offset != 0.0:
            for row in poses:
                row[2] += args.z_offset
        if tail_frames > 0:
            last_pose = list(poses[-1])
            poses.extend([list(last_pose) for _ in range(tail_frames)])
        write_npz(dst, poses, args.dst_fps, compressed=not args.uncompressed)
        total_in += len(sliced)
        total_out += len(poses)

    print(
        f"Converted {len(files)} clip(s): {total_in} frames @ {effective_src_fps:g} Hz -> "
        f"{total_out} frames @ {args.dst_fps:g} Hz (wxyz .npz) into {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
