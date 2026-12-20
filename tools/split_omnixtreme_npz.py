#!/usr/bin/env python3
"""Directly split a native 50 Hz OmniXtreme G1 ``motion.npz`` into per-clip 50 Hz wxyz ``.npz`` files.

Avoids any 50 Hz -> 30 Hz -> 50 Hz resampling roundtrip:
- Reads ``body_pos_w`` (root body 0), ``body_quat_w`` (root body 0, wxyz), and ``joint_pos`` (Isaac Lab order)
  directly at native 50 Hz.
- Reorders the 29 joints from Isaac Lab BFS order to MuJoCo G1 DFS order.
- Recenters each clip's initial root XY to (0, 0) and aligns initial root yaw to +X (preserving Z).
- Writes standard compressed ``.npz`` files containing ``qpos`` (``[T, 36]`` float32, wxyz) and ``fps`` (50.0).

Pure Python 3 standard library (no NumPy required).
"""

from __future__ import annotations

import argparse
import ast
import math
import struct
import zipfile
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

# Isaac Lab (BFS) -> MuJoCo G1 29-DoF (DFS) joint index mapping.
ISAAC_TO_MUJOCO_G1_29: Tuple[int, ...] = (
    0, 3, 6, 9, 13, 17,       # left leg (6)
    1, 4, 7, 10, 14, 18,      # right leg (6)
    2, 5, 8,                  # waist (3)
    11, 15, 19, 21, 23, 25, 27,  # left arm (7)
    12, 16, 20, 22, 24, 26, 28,  # right arm (7)
)

# (clip_name, start_frame_50hz, end_frame_50hz_exclusive, tail_hold_frames_50hz)
OMNIXTREME_14_CLIPS: Tuple[Tuple[str, int, int, int], ...] = (
    ("01_combo_hand_supported_flips", 0, 859, 0),
    ("02_backward_twisting_cartwheel", 729, 1344, 0),
    ("03_backward_cartwheel_handstand", 1200, 1737, 0),
    ("04_standing_backflip", 1593, 2202, 0),
    ("05_spin_kick_turn", 2045, 2616, 0),
    ("06_backward_roll_to_stand", 2471, 3119, 0),
    ("07_seated_backward_roll_to_stand", 2975, 3601, 0),
    ("09_front_handspring_walkover", 3666, 4311, 0),
    ("10_running_front_flip", 4167, 4784, 0),
    ("11_one_hand_cartwheel", 4640, 5148, 0),
    ("12_webster_flip", 5003, 5721, 0),
    ("13_continuous_cartwheel", 5577, 6131, 0),
    ("14_russian_squat_dance", 5987, 6892, 0),
    ("15_standing_backflip_to_crouch", 6892, 7468, 125),  # +2.5 s crouch landing hold
)


def read_npy(data: bytes) -> Tuple[Tuple[int, ...], Tuple[float, ...]]:
    if len(data) < 10 or data[:6] != b"\x93NUMPY":
        raise ValueError("invalid .npy magic")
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
    fmt_map = {"<f4": "f", "<f8": "d", "<i8": "q", "<i4": "i"}
    descr = hdr["descr"]
    if descr not in fmt_map:
        raise ValueError(f"unsupported dtype {descr}")
    shape = tuple(hdr["shape"])
    count = 1
    for dim in shape:
        count *= dim
    vals = struct.unpack("<" + fmt_map[descr] * count, data[off + hlen :])
    return shape, vals


def encode_npy_f32(shape: Sequence[int], flat_values: Sequence[float]) -> bytes:
    if len(shape) == 0:
        shape_str = "()"
    elif len(shape) == 1:
        shape_str = f"({shape[0]},)"
    else:
        shape_str = "(" + ", ".join(str(d) for d in shape) + ")"
    header_dict = f"{{'descr': '<f4', 'fortran_order': False, 'shape': {shape_str}, }}"
    header_bytes = header_dict.encode("ascii")
    preamble = 10
    pad_len = (64 - ((preamble + len(header_bytes) + 1) % 64)) % 64
    full_header = header_bytes + (b" " * pad_len) + b"\n"
    magic = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(full_header))
    payload = struct.pack(f"<{len(flat_values)}f", *flat_values)
    return magic + full_header + payload


def write_npz(path: Path, arrays: Dict[str, Tuple[Sequence[int], Sequence[float]]], compress: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED
    with zipfile.ZipFile(path, mode="w", compression=mode) as zf:
        for name, (shape, values) in arrays.items():
            zf.writestr(f"{name}.npy", encode_npy_f32(shape, values))


def qmul(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def qnorm(q: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
    n = math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    if n < 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    return (q[0] / n, q[1] / n, q[2] / n, q[3] / n)


def yaw_of_wxyz(q: Tuple[float, float, float, float]) -> float:
    w, x, y, z = q
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_npz", type=Path, help="Native 50 Hz OmniXtreme motion.npz")
    parser.add_argument("output_dir", type=Path, help="Output directory for per-clip 50 Hz wxyz .npz files")
    parser.add_argument("--uncompressed", action="store_true", help="Write ZIP_STORED instead of ZIP_DEFLATED")
    args = parser.parse_args()

    with zipfile.ZipFile(args.source_npz, "r") as zf:
        _, fps_v = read_npy(zf.read("fps.npy"))
        bp_shape, bp_v = read_npy(zf.read("body_pos_w.npy"))
        bq_shape, bq_v = read_npy(zf.read("body_quat_w.npy"))
        jp_shape, jp_v = read_npy(zf.read("joint_pos.npy"))

    fps = float(fps_v[0])
    if abs(fps - 50.0) > 1e-3:
        raise ValueError(f"expected 50 Hz source motion.npz, got fps={fps}")
    total_frames, num_bodies, _ = bp_shape
    if bq_shape[:2] != (total_frames, num_bodies) or jp_shape != (total_frames, 29):
        raise ValueError(f"unexpected source shapes: bp={bp_shape}, bq={bq_shape}, jp={jp_shape}")

    total_written_frames = 0
    for name, start, end, tail_hold in OMNIXTREME_14_CLIPS:
        if not (0 <= start < end <= total_frames):
            raise ValueError(f"clip {name} range [{start}, {end}) out of bounds for T={total_frames}")
        p0_off = start * num_bodies * 3
        q0_off = start * num_bodies * 4
        p0x, p0y = bp_v[p0_off], bp_v[p0_off + 1]
        q0 = qnorm((bq_v[q0_off], bq_v[q0_off + 1], bq_v[q0_off + 2], bq_v[q0_off + 3]))
        yaw0 = yaw_of_wxyz(q0)
        c, sn = math.cos(-yaw0), math.sin(-yaw0)
        q_rot = (math.cos(-0.5 * yaw0), 0.0, 0.0, math.sin(-0.5 * yaw0))

        flat: List[float] = []
        last_frame: List[float] = []
        for t in range(start, end):
            p_off = t * num_bodies * 3
            q_off = t * num_bodies * 4
            j_off = t * 29
            dx = bp_v[p_off] - p0x
            dy = bp_v[p_off + 1] - p0y
            rx = c * dx - sn * dy
            ry = sn * dx + c * dy
            rz = bp_v[p_off + 2]
            qt = qnorm((bq_v[q_off], bq_v[q_off + 1], bq_v[q_off + 2], bq_v[q_off + 3]))
            rq = qnorm(qmul(q_rot, qt))
            if rq[0] < 0.0:
                rq = (-rq[0], -rq[1], -rq[2], -rq[3])
            frame = [rx, ry, rz, rq[0], rq[1], rq[2], rq[3]]
            frame.extend(jp_v[j_off + ISAAC_TO_MUJOCO_G1_29[k]] for k in range(29))
            flat.extend(frame)
            last_frame = frame

        for _ in range(tail_hold):
            flat.extend(last_frame)

        n_frames = (end - start) + tail_hold
        total_written_frames += n_frames
        out_path = args.output_dir / f"{name}.npz"
        write_npz(
            out_path,
            {
                "qpos": ((n_frames, 36), flat),
                "fps": ((), [50.0]),
            },
            compress=not args.uncompressed,
        )

    print(
        f"Split {len(OMNIXTREME_14_CLIPS)} native 50 Hz clips ({total_written_frames} frames, "
        f"{total_written_frames / 50.0:.2f} s) directly from {args.source_npz} -> {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
