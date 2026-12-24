#!/usr/bin/env python3
"""Build the CVTE CARM D3 + Sharpa Wave MuJoCo scene.

The checked-in scene has no runtime dependency on the reference assembly
study: rebuild it any time from

    assets/arm_body/cvte_carm_d3_sharpa/source/urdf/D3_Sharpa_B.urdf

    python tools/build_cvte_carm_d3_sharpa_scene.py
    python tools/build_cvte_carm_d3_sharpa_scene.py --check

Only the interface and hand meshes are new; the D3 arm and base meshes are the
vendor ones already used by ``scene_cvte_carm_d3.xml`` (verified geometrically
identical to the reference copies).  Collision elements are dropped: this
project's CVTE scenes run with all robot collisions disabled, and every link
carries an explicit ``<inertial>``, so mass properties are unaffected.
"""

from __future__ import annotations

import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.robots.cvte_carm_d3_sharpa import CVTECArmD3SharpaSpec  # noqa: E402

ASSET_ROOT = ROOT / "assets" / "arm_body" / "cvte_carm_d3_sharpa"
SOURCE_URDF = ASSET_ROOT / "source" / "urdf" / "D3_Sharpa_B.urdf"
SCENE_PATH = ROOT / "example" / "scene_config" / "scene_cvte_carm_d3_sharpa.xml"
CVTE_MESH_DIR_REL = "../../assets/arm_body/cvte_carm_d3/meshes"
SHARPA_MESH_DIR_REL = "../../assets/arm_body/cvte_carm_d3_sharpa/meshes"
CVTE_MESHES = {"base_link.STL"} | {
    f"link{index}-{side}.STL" for index in range(1, 8) for side in ("LEFT", "RIGHT")
}

# (first_joint_index, last_joint_index, actuator class, kp, kv)
# 4x the gripper pair's kp (kv x2 keeps the same damping ratio): a 0.3 rad
# joint step reaches 90% in ~0.11-0.12 s instead of ~0.17-0.23 s.
ARM_JOINT_TIERS = (
    (1, 2, "cvte_arm_heavy", "2400", "120"),
    (3, 4, "cvte_arm_mid", "1600", "80"),
    (5, 7, "cvte_arm_light", "600", "30"),
)
HAND_CLASS = "cvte_hand"
# Finger torque limits are the URDF efforts x this factor. At 1x the light
# PIP/DIP joints (0.19-0.64 N*m) sit on their limit and lag/overshoot.
HAND_TORQUE_SCALE = 10.0

# The vendor kinematics hang both arms straight down (-Z) from base_link, as
# designed for a shoulder-height overhead mount. Raise base_link so the
# elbows-90 home pose keeps the hands comfortably above a floor/tabletop.
MOUNT_HEIGHT = 1.3
MODEL_NAME = "cvte_carm_d3_sharpa"
SIDES = ("left", "right")
# 14 arm + 2 * 22 hand joints, each with a position actuator.
EXPECTED_DIMENSIONS = (58, 58, 58)

# Fixed wrench-to-hand chain, measured from the reference assembly study
# (README: arm_flange_link -> +3.19 -> d3_tool_plate -> 180 deg -> adapter ->
# +14 -> hand_flange -> +0.5 -> hand_wrist -> +29 -> hand_C_MC, all in mm
# along the local +Z).
CHAIN_OFFSETS_MM = {
    "d3_tool_plate": 3.19,
    "adapter": 0.0,
    "hand_flange": 14.0,
    "hand_wrist": 0.5,
    "hand_C_MC": 29.0,
}
# Forward-kinematics cross-check at the elbows-90 pose, in mm in the base_link
# frame. Values are the reference study's docs/checks.json; the hands only
# count as attached correctly if the palms, fingertips and thumb land here.
REFERENCE_FRAMES_MM = {
    "left_adapter": (339.003, 202.0, -330.5),
    "left_hand_C_MC": (382.503, 202.0003, -330.5),
    "left_thumb_fingertip": (492.7245, 78.6957, -345.8917),
    "left_index_fingertip": (582.9125, 171.7022, -331.5),
    "right_adapter": (339.003, -202.0, -330.5),
    "right_hand_C_MC": (382.503, -201.9997, -330.5),
    "right_thumb_fingertip": (492.7227, -78.6934, -345.8925),
    "right_index_fingertip": (582.9118, -171.6977, -331.5001),
}
# Index MCP flexion by 10 deg, same reference: the fingertip drops toward the
# palm, which is also what proves the palms face down.
REFERENCE_FLEXION_MM = (-1.5877, -0.0001, -18.1478)
FLEXION_RAD = np.radians(10.0)
# Per-side mass of the parts outboard of link7 (hand, adapter, tool plate).
EXPECTED_TOOL_MASS_KG = {"left": 1.448606, "right": 1.446606}


def _fmt(values) -> str:
    return " ".join(f"{float(value):.10g}" for value in values)


def _write_xml(root: ET.Element, path: Path) -> None:
    ET.indent(root, space="  ")
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def _find_named(root: ET.Element, tag: str, name: str) -> ET.Element:
    for element in root.iter(tag):
        if element.get("name") == name:
            return element
    raise ValueError(f"Missing <{tag} name='{name}'>")


def _convert_urdf_to_mjcf(urdf_path: Path, body_path: Path) -> None:
    model = mujoco.MjModel.from_xml_path(str(urdf_path))
    mujoco.mj_saveLastXML(str(body_path), model)


def _arm_tier_for_index(index: int) -> str:
    for lo, hi, cls, _, _ in ARM_JOINT_TIERS:
        if lo <= index <= hi:
            return cls
    raise ValueError(f"No actuator tier configured for joint index {index}")


def _add_defaults(root: ET.Element, insert_at: int) -> None:
    defaults = ET.Element("default")
    for _, _, cls, kp, kv in ARM_JOINT_TIERS:
        child = ET.SubElement(defaults, "default", {"class": cls})
        ET.SubElement(child, "position", {"kp": kp, "kv": kv})
    # One gain for all 22 finger joints: with HAND_TORQUE_SCALE limits, 30/0.5
    # reaches 90% of a step in ~36-50 ms without overshoot.
    hand = ET.SubElement(defaults, "default", {"class": HAND_CLASS})
    ET.SubElement(hand, "position", {"kp": "30", "kv": "0.5"})
    root.insert(insert_at, defaults)


def _add_scene_dressing(root: ET.Element, insert_at: int) -> None:
    asset = root.find("asset")
    assert asset is not None
    asset.insert(
        0,
        ET.Element(
            "texture",
            {
                "type": "skybox",
                "builtin": "gradient",
                "rgb1": "0.55 0.58 0.62",
                "rgb2": "0.06 0.07 0.08",
                "width": "512",
                "height": "3072",
            },
        ),
    )
    asset.insert(
        1,
        ET.Element(
            "texture",
            {
                "type": "2d",
                "name": "groundplane",
                "builtin": "checker",
                "mark": "edge",
                "rgb1": "0.45 0.47 0.47",
                "rgb2": "0.28 0.30 0.30",
                "markrgb": "0.38 0.40 0.40",
                "width": "300",
                "height": "300",
            },
        ),
    )
    asset.insert(
        2,
        ET.Element(
            "material",
            {
                "name": "groundplane",
                "texture": "groundplane",
                "texuniform": "true",
                "texrepeat": "6 6",
                "reflectance": "0.18",
            },
        ),
    )

    visual = ET.Element("visual")
    ET.SubElement(
        visual,
        "headlight",
        {"diffuse": "0.7 0.7 0.7", "ambient": "0.28 0.28 0.28", "specular": "0.2 0.2 0.2"},
    )
    ET.SubElement(visual, "rgba", {"haze": "0.15 0.20 0.26 1"})
    ET.SubElement(
        visual,
        "global",
        {"azimuth": "135", "elevation": "-18", "offwidth": "1600", "offheight": "1200"},
    )
    root.insert(insert_at, visual)


def _rewrite_mesh_paths(root: ET.Element) -> None:
    asset = root.find("asset")
    if asset is None:
        raise ValueError("Converted MJCF is missing its asset section")
    for mesh in asset.findall("mesh"):
        basename = Path(mesh.get("file", "")).name
        directory = CVTE_MESH_DIR_REL if basename in CVTE_MESHES else SHARPA_MESH_DIR_REL
        mesh.set("file", f"{directory}/{basename}")


def _strip_collision_geoms(root: ET.Element) -> None:
    """Drop every non-visual geom, then the meshes only they referenced.

    The URDF importer tags visual geoms ``group="1"`` (with ``density="0"``,
    ``contype="0"``); collision geoms keep the default contact group.  This
    project's CVTE scenes run with all robot collisions disabled, so carrying
    the simplified collision meshes would only add compile time.
    """
    removed = 0
    for body in root.iter("body"):
        for geom in list(body.findall("geom")):
            if geom.get("group") != "1":
                body.remove(geom)
                removed += 1
    if removed == 0:
        raise ValueError("No collision geoms found; the importer layout changed")

    asset = root.find("asset")
    assert asset is not None
    referenced = {geom.get("mesh") for geom in root.iter("geom")}
    for mesh in list(asset.findall("mesh")):
        if mesh.get("name") not in referenced:
            asset.remove(mesh)


def _assemble_scene(body_path: Path, scene_path: Path) -> None:
    root = ET.parse(body_path).getroot()
    root.set("model", MODEL_NAME)

    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.Element("compiler")
        root.insert(0, compiler)
    compiler.attrib.clear()
    compiler.set("angle", "radian")
    compiler.set("balanceinertia", "true")
    compiler_index = list(root).index(compiler)

    root.insert(
        compiler_index + 1,
        ET.Element("statistic", {"center": "0 0 0.9", "extent": "1.8"}),
    )
    root.insert(
        compiler_index + 2,
        ET.Element("option", {"integrator": "implicitfast"}),
    )
    _add_scene_dressing(root, compiler_index + 3)
    _add_defaults(root, compiler_index + 4)

    _rewrite_mesh_paths(root)
    _strip_collision_geoms(root)

    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError("Converted MJCF is missing worldbody")

    base = _find_named(worldbody, "body", "base_link")
    worldbody.remove(base)
    mount = ET.Element("body", {"name": "cvte_mount", "pos": f"0 0 {MOUNT_HEIGHT:g}"})
    mount.append(base)
    worldbody.insert(0, mount)

    worldbody.insert(
        0,
        ET.Element("light", {"pos": "0 -1.2 2.2", "dir": "0 0.4 -1", "directional": "true"}),
    )
    worldbody.insert(
        1,
        ET.Element(
            "geom",
            {"name": "floor", "size": "0 0 0.05", "type": "plane", "material": "groundplane"},
        ),
    )
    ET.SubElement(
        worldbody,
        "camera",
        {"name": "scene_cam", "pos": "1.8 0.0 0.70", "xyaxes": "0 1 0 0 0 1", "fovy": "45"},
    )
    ET.SubElement(
        worldbody,
        "camera",
        {
            "name": "front_cam",
            "pos": "1.3 1.3 1.0",
            "xyaxes": "-0.71 0.71 0 -0.1 -0.1 0.99",
            "fovy": "45",
        },
    )

    _add_actuators(root)
    _write_xml(root, scene_path)


def _fmt_num(value: float) -> str:
    return f"{value:.6g}"


def _add_actuators(root: ET.Element) -> None:
    spec = CVTECArmD3SharpaSpec()
    joint_info: dict[str, tuple[str, str]] = {}
    joints: dict[str, ET.Element] = {}
    for joint in root.iter("joint"):
        name = joint.get("name")
        if name and joint.get("range"):
            joint_info[name] = (joint.get("range"), joint.get("actuatorfrcrange", ""))
            joints[name] = joint

    actuator = ET.SubElement(root, "actuator")

    def add(cls: str, name: str) -> None:
        if name not in joint_info:
            raise ValueError(f"Joint {name} has no range; cannot size its actuator")
        ctrlrange, forcerange = joint_info[name]
        attrs = {"class": cls, "name": name, "joint": name, "ctrlrange": ctrlrange}
        if forcerange:
            attrs["forcerange"] = forcerange
        ET.SubElement(actuator, "position", attrs)

    for side in SIDES:
        for index in range(1, spec.arm_joint_count + 1):
            add(_arm_tier_for_index(index), f"{side}_arm_joint{index}")
        for name in spec.hand_joint_names(side):
            ctrlrange, forcerange = joint_info[name]
            scaled = " ".join(_fmt_num(float(v) * HAND_TORQUE_SCALE) for v in forcerange.split())
            joint_info[name] = (ctrlrange, scaled)
            joints[name].set("actuatorfrcrange", scaled)
            add(HAND_CLASS, name)


def _add_home_keyframe(scene_path: Path) -> None:
    model = mujoco.MjModel.from_xml_path(str(scene_path))
    if (model.nq, model.nv, model.nu) != EXPECTED_DIMENSIONS or model.neq:
        raise ValueError(
            f"Expected (nq, nv, nu, neq) == {EXPECTED_DIMENSIONS + (0,)}, got "
            f"({model.nq}, {model.nv}, {model.nu}, {model.neq})"
        )
    data = mujoco.MjData(model)
    spec = CVTECArmD3SharpaSpec()
    for side in SIDES:
        for name, value in zip(spec.arm_joint_names(side), spec.arm_home_qpos(side)):
            joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if joint_id == -1:
                raise ValueError(f"Missing joint while building home keyframe: {name}")
            lower, upper = model.jnt_range[joint_id]
            if not lower <= value <= upper:
                raise ValueError(f"Home value {value} for {name} is outside [{lower}, {upper}]")
            data.qpos[model.jnt_qposadr[joint_id]] = value
    mujoco.mj_forward(model, data)

    ctrl = np.zeros(model.nu, dtype=np.float64)
    for actuator_id in range(model.nu):
        joint_id = int(model.actuator_trnid[actuator_id, 0])
        if joint_id >= 0:
            ctrl[actuator_id] = data.qpos[model.jnt_qposadr[joint_id]]

    root = ET.parse(scene_path).getroot()
    old_keyframe = root.find("keyframe")
    if old_keyframe is not None:
        root.remove(old_keyframe)
    keyframe = ET.SubElement(root, "keyframe")
    ET.SubElement(
        keyframe,
        "key",
        {"name": "home", "qpos": _fmt(data.qpos), "ctrl": _fmt(ctrl)},
    )
    _write_xml(root, scene_path)


def _home_data(model: mujoco.MjModel) -> mujoco.MjData:
    data = mujoco.MjData(model)
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    if key_id == -1:
        raise ValueError("Generated scene is missing the home keyframe")
    mujoco.mj_resetDataKeyframe(model, data, key_id)
    mujoco.mj_forward(model, data)
    return data


def _subtree_mass(model: mujoco.MjModel, root_name: str) -> float:
    root_id = model.body(root_name).id
    mass = float(model.body_mass[root_id])
    stack = [root_id]
    while stack:
        body = stack.pop()
        for child in np.flatnonzero(model.body_parentid == body):
            if child == 0:
                continue
            mass += float(model.body_mass[child])
            stack.append(int(child))
    return mass


def _check(scene_path: Path) -> None:
    """Verify the hands sit on the D3 flange exactly as the reference says."""
    model = mujoco.MjModel.from_xml_path(str(scene_path))
    if (model.nq, model.nv, model.nu) != EXPECTED_DIMENSIONS or model.neq:
        raise ValueError(
            f"Expected (nq, nv, nu, neq) == {EXPECTED_DIMENSIONS + (0,)}, got "
            f"({model.nq}, {model.nv}, {model.nu}, {model.neq})"
        )
    # The floor stays collidable; every robot geom must be visual-only.
    robot_geoms = [geom for geom in range(model.ngeom) if model.body(int(model.geom_bodyid[geom])).name != "world"]
    if any(model.geom_contype[geom] or model.geom_conaffinity[geom] for geom in robot_geoms):
        raise ValueError("Scene still carries colliding robot geoms; CVTE scenes run collision-free")

    # 1. Wrench chain offsets along each local +Z.
    for side in SIDES:
        for body, expected_mm in CHAIN_OFFSETS_MM.items():
            x, y, z = model.body(f"{side}_{body}").pos
            if max(abs(x), abs(y), abs(z - expected_mm / 1000.0)) > 1e-9:
                raise ValueError(
                    f"{side}_{body} sits at ({x:.6f}, {y:.6f}, {z:.6f}); "
                    f"expected +Z {expected_mm} mm"
                )
        w, qx, qy, qz = model.body(f"{side}_adapter").quat
        if max(abs(w), abs(qx), abs(qy), abs(abs(qz) - 1.0)) > 1e-9:
            raise ValueError(f"{side}_adapter is not clocked by 180 deg about Z: {model.body(f'{side}_adapter').quat}")
    print(f"  chain offsets per side: {', '.join(f'{k} {v:g} mm' for k, v in CHAIN_OFFSETS_MM.items())}")

    # 2. The reference forward kinematics at elbows 90, in base_link (mm).
    data = _home_data(model)
    base = model.body("base_link").id
    origin = data.xpos[base].copy()

    def frame(name: str) -> np.ndarray:
        return (data.xpos[model.body(name).id] - origin) * 1000.0

    worst = 0.0
    for name, expected in REFERENCE_FRAMES_MM.items():
        error = float(np.max(np.abs(frame(name) - np.array(expected))))
        worst = max(worst, error)
        if error > 0.3:
            raise ValueError(f"{name} is {error:.2f} mm off the reference assembly: {frame(name).round(3).tolist()}")
    print(f"  forward kinematics match the reference within {worst:.3f} mm")

    # 3. Fingers forward, palms down, thumbs inboard, and the mirrored pair.
    for side in SIDES:
        sign = 1.0 if side == "left" else -1.0
        palm = frame(f"{side}_hand_C_MC")
        thumb = frame(f"{side}_thumb_fingertip")
        index = frame(f"{side}_index_fingertip")
        if not index[0] > palm[0] + 150.0:
            raise ValueError(f"{side} fingers do not point forward: index {index.round(1).tolist()}")
        if not sign * thumb[1] < sign * palm[1] - 100.0:
            raise ValueError(f"{side} thumb is not inboard: thumb {thumb.round(1).tolist()}")

    index_joint = "left_index_MCP_FE"
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, index_joint)
    before = data.xpos[model.body("left_index_fingertip").id].copy()
    data.qpos[model.jnt_qposadr[joint_id]] += FLEXION_RAD
    mujoco.mj_forward(model, data)
    travel = (data.xpos[model.body("left_index_fingertip").id] - before) * 1000.0
    error = float(np.max(np.abs(travel - np.array(REFERENCE_FLEXION_MM))))
    if error > 0.05:
        raise ValueError(
            f"10 deg index flexion moves the fingertip {travel.round(3).tolist()} mm, "
            f"reference {list(REFERENCE_FLEXION_MM)} mm"
        )
    if travel[2] > 0.0:
        raise ValueError(f"Flexion lifts the fingertip; the palm is not facing down: {travel.round(2).tolist()}")
    print(f"  10 deg index flexion drops the fingertip {travel[2]:.2f} mm (reference {REFERENCE_FLEXION_MM[2]:.2f} mm)")

    # 4. Nothing but the vendor parts on the flange: the reference tool mass.
    for side in SIDES:
        mass = _subtree_mass(model, f"{side}_d3_tool_plate")
        if abs(mass - EXPECTED_TOOL_MASS_KG[side]) > 5e-4:
            raise ValueError(
                f"{side} tool mass {mass:.6f} kg, reference {EXPECTED_TOOL_MASS_KG[side]} kg"
            )
        print(f"  {side:5s} tool mass {mass:.4f} kg")


def build() -> None:
    if not SOURCE_URDF.is_file():
        raise FileNotFoundError(f"Missing source URDF: {SOURCE_URDF}")
    import tempfile

    with tempfile.TemporaryDirectory(prefix="cvte_carm_d3_sharpa_build_") as temp_string:
        body_mjcf = Path(temp_string) / "body.xml"
        _convert_urdf_to_mjcf(SOURCE_URDF, body_mjcf)
        _assemble_scene(body_mjcf, SCENE_PATH)
        _add_home_keyframe(SCENE_PATH)
    print(f"Wrote {SCENE_PATH.relative_to(ROOT)}")
    _check(SCENE_PATH)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="Validate the checked-in scene instead of rebuilding")
    args = parser.parse_args()
    if args.check:
        _check(SCENE_PATH)
        print("Checked.")
    else:
        build()


if __name__ == "__main__":
    main()
