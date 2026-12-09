#!/usr/bin/env python3
"""Convert the RoboParty RP1 MuJoCo model into the geometry JSON used by nabla-mimic.

The RP1 has 28 actuated joints: 6 per leg, 2 waist, 7 per arm. G1 has 29: the
same chains with a 3-joint waist. Inserting one locked waist joint makes the RP1
body tree isomorphic to G1's parent array, so the existing kernel layout and
Cholesky schedule can be reused.

Usage:
    python3 tools/rp1_to_geometry.py \
        assets/robots/rp1/mjcf/robot.xml \
        crates/nabla-mimic/assets/rp1.json
"""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path


def vec(text: str | None, default: tuple[float, ...]) -> list[float]:
    if not text:
        return list(default)
    return [float(x) for x in text.split()]


def num(text: str | None, default: float = 0.0) -> float:
    return default if text is None else float(text)


@dataclass
class Body:
    index: int
    name: str
    parent: int
    offset: list[float]
    rotation: list[float]
    joint: str
    axis: list[float]
    limit: list[float]
    effort: float
    armature: float
    element: ET.Element | None


TRACKED = [
    "base_link",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "waist_yaw_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
]

G1_PARENT = [
    0, 0, 1, 2, 3, 4, 5, 0, 7, 8, 9, 10, 11,
    0, 13, 14, 15, 16, 17, 18, 19, 20, 21, 15, 23, 24, 25, 26, 27, 28,
]


def parse_motors(root: ET.Element) -> dict[str, float]:
    effort: dict[str, float] = {}
    for motor in root.iter("motor"):
        joint = motor.get("joint")
        if not joint:
            continue
        ctrl = vec(motor.get("ctrlrange"), (0.0, 0.0))
        effort[joint] = max(abs(ctrl[0]), abs(ctrl[1]))
    return effort


def build_tree(root: ET.Element) -> list[Body]:
    world = root.find("worldbody")
    if world is None:
        raise SystemExit("missing <worldbody>")
    roots = world.findall("body")
    if len(roots) != 1:
        raise SystemExit(f"expected one root body, found {len(roots)}")

    motors = parse_motors(root)
    flat: list[Body] = []

    def add(element: ET.Element, parent: int) -> Body:
        index = len(flat)
        joint_elements = [
            j for j in element.findall("joint") if j.get("type", "hinge") == "hinge"
        ]
        joint = joint_elements[0] if joint_elements else None
        name = element.get("name", f"body_{index}")
        body = Body(
            index=index,
            name=name,
            parent=parent,
            offset=vec(element.get("pos"), (0.0, 0.0, 0.0)),
            rotation=vec(element.get("quat"), (1.0, 0.0, 0.0, 0.0)),
            joint=joint.get("name", "") if joint is not None else "",
            axis=vec(joint.get("axis"), (0.0, 0.0, 0.0)) if joint is not None else [0.0, 0.0, 0.0],
            limit=vec(joint.get("range"), (0.0, 0.0)) if joint is not None else [0.0, 0.0],
            effort=motors.get(joint.get("name", ""), 0.0) if joint is not None else 0.0,
            armature=num(joint.get("armature"), 0.0) if joint is not None else 0.0,
            element=element,
        )
        flat.append(body)
        return body

    def visit(body: Body, element: ET.Element, insert_waist_dummy: bool) -> None:
        children = element.findall("body")
        if insert_waist_dummy and body.name == "waist_roll_link":
            # G1's waist chain is three bodies.  Lock a pitch joint between
            # waist_roll and waist_yaw to match that chain length.
            dummy = Body(
                index=len(flat),
                name="waist_pitch_dummy_link",
                parent=body.index,
                offset=[0.0, 0.0, 0.0],
                rotation=[1.0, 0.0, 0.0, 0.0],
                joint="waist_pitch_dummy_joint",
                axis=[0.0, 1.0, 0.0],
                limit=[0.0, 0.0],
                effort=0.0,
                armature=1e-6,
                element=None,
            )
            flat.append(dummy)
            for child in children:
                child_body = add(child, dummy.index)
                visit(child_body, child, insert_waist_dummy=True)
            return
        for child in children:
            child_body = add(child, body.index)
            visit(child_body, child, insert_waist_dummy)

    root_body = add(roots[0], 0)
    visit(root_body, roots[0], insert_waist_dummy=True)
    return flat


def foot_capsules(flat: list[Body]) -> list[dict]:
    feet: list[dict] = []
    for body in flat:
        if body.name not in ("left_ankle_roll_link", "right_ankle_roll_link"):
            continue
        assert body.element is not None
        for geom in body.element.findall("geom"):
            if geom.get("type") != "capsule" or geom.get("class") != "collision":
                continue
            fromto = vec(geom.get("fromto"), (0.0,) * 6)
            feet.append(
                {
                    "body": body.index,
                    "radius": num(geom.get("size"), 0.0),
                    "points": [fromto[0:3], fromto[3:6]],
                }
            )
    return feet


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mjcf", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    flat = build_tree(ET.parse(args.mjcf).getroot())
    names = [body.name for body in flat]
    parents = [body.parent for body in flat]
    if parents != G1_PARENT:
        raise SystemExit(f"parent array does not match G1:\n{parents}\n{G1_PARENT}")

    geometry = {
        "name": "RoboParty RP1",
        "joints": len(flat) - 1,
        "tracked": [names.index(name) for name in TRACKED],
        "torso": names.index("waist_yaw_link"),
        "links": [
            {
                "name": body.name,
                "parent": body.parent,
                "offset": body.offset,
                "rotation": body.rotation,
                "axis": body.axis,
                "joint": body.joint,
                "limit": body.limit,
                "effort": body.effort,
                "armature": body.armature,
            }
            for body in flat
        ],
        "feet": foot_capsules(flat),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(geometry, indent=2) + "\n")
    print(
        f"wrote {args.output}: {len(flat)} links, {len(flat) - 1} joints, "
        f"{len(geometry['feet'])} foot capsules"
    )


if __name__ == "__main__":
    main()
