#!/usr/bin/env python3
"""Build the CVTE CARM D3 + BrainCo Revo3 MuJoCo scene.

The combined URDF is assembled from two checked-in sources:

* the D3 arm portion of ``assets/arm_body/cvte_carm_d3_sharpa/source/urdf/
  D3_Sharpa_B.urdf`` (vendor CVTE arm links, inertials and meshes, unchanged);
* the BrainCo Revo3 hand URDFs under ``assets/dex_hand/revo3_hand/``.

    python tools/build_cvte_carm_d3_revo3_scene.py
    python tools/build_cvte_carm_d3_revo3_scene.py --check

No Revo3-specific adapter CAD was supplied, so the hand base is bolted
directly onto the D3 tool plate (+3.19 mm along the flange +Z) and clocked
180 deg about Z, the same convention as the Sharpa reference assembly.  That
puts the fingers forward, palms down and thumbs inboard at the elbows-90 home
pose.  Collision elements are stripped: like the other CVTE scenes, all robot
collisions are disabled and the links keep their explicit inertials.
"""

from __future__ import annotations

import argparse
import copy
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.robots.cvte_carm_d3_revo3 import (  # noqa: E402
    HAND_MOUNT_OFFSET,
    HAND_MOUNT_YAW,
    CVTECArmD3Revo3Spec,
)

ASSET_ROOT = ROOT / "assets" / "arm_body" / "cvte_carm_d3_revo3"
SOURCE_URDF = ASSET_ROOT / "source" / "urdf" / "D3_Revo3.urdf"
SCENE_PATH = ROOT / "example" / "scene_config" / "scene_cvte_carm_d3_revo3.xml"
D3_ARM_URDF = ROOT / "assets" / "arm_body" / "cvte_carm_d3_sharpa" / "source" / "urdf" / "D3_Sharpa_B.urdf"
REVO3_URDF_DIR = ROOT / "assets" / "dex_hand" / "revo3_hand"
CVTE_MESH_DIR_REL = "../../assets/arm_body/cvte_carm_d3/meshes"
REVO3_MESH_DIR_REL = "../../assets/dex_hand/revo3_hand/meshes"
REVO3_URDF_MESH_PREFIX = "../../../../dex_hand/revo3_hand/meshes"
CVTE_MESHES = {"base_link.STL"} | {
    f"link{index}-{side}.STL" for index in range(1, 8) for side in ("LEFT", "RIGHT")
}

# Same D3 arm gains as the Sharpa scene.
ARM_JOINT_TIERS = (
    (1, 2, "cvte_arm_heavy", "2400", "120"),
    (3, 4, "cvte_arm_mid", "1600", "80"),
    (5, 7, "cvte_arm_light", "600", "30"),
)
HAND_CLASS = "cvte_hand"
# The Revo3 URDF leaves <limit effort="0">, which MuJoCo reads as "no actuator
# force limit". Any explicit effort is scaled by this factor, like the Sharpa
# hand, so a supplied effort stays generous enough for position tracking.
HAND_TORQUE_SCALE = 10.0

# Raise base_link so the elbows-90 home pose keeps the hands above a floor.
MOUNT_HEIGHT = 1.3
MODEL_NAME = "cvte_carm_d3_revo3"
SIDES = ("left", "right")
# 14 arm + 2 * 21 hand joints, each with a position actuator.
EXPECTED_DIMENSIONS = (56, 56, 56)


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


def _name_visuals(link: ET.Element) -> None:
    for index, visual in enumerate(link.findall("visual")):
        if visual.get("name") is None:
            visual.set("name", f"{link.get('name')}_visual_{index}")


def _ensure_inertial(link: ET.Element) -> None:
    """Give massless fixed Revo3 links a negligible inertial.

    MuJoCo's URDF importer keeps fixed links as bodies when ``fusestatic`` is
    off and refuses zero-mass bodies during conversion. The official Revo3
    URDFs leave pad/frame links without ``<inertial>``; 0.1 g is far below
    anything that affects teleoperation dynamics.
    """
    if link.find("inertial") is not None:
        return
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
    ET.SubElement(inertial, "mass", {"value": "1e-4"})
    ET.SubElement(
        inertial,
        "inertia",
        {"ixx": "1e-8", "ixy": "0", "ixz": "0", "iyy": "1e-8", "iyz": "0", "izz": "1e-8"},
    )


def _build_combined_urdf() -> None:
    """Assemble the D3 arm + both Revo3 hands into one checked-in URDF."""
    root = ET.Element("robot", {"name": "cvte_d3_revo3"})
    ET.SubElement(root, "mujoco").append(
        ET.Element(
            "compiler",
            {
                "strippath": "false",
                "balanceinertia": "true",
                "discardvisual": "false",
                "fusestatic": "false",
            },
        )
    )

    arm = ET.parse(D3_ARM_URDF).getroot()
    keep_links = {"base_link"}
    for side in SIDES:
        keep_links |= {f"{side}_arm_link{i}" for i in range(1, 8)}
        keep_links.add(f"{side}_arm_flange_link")
    for link in arm.findall("link"):
        if link.get("name") in keep_links:
            copied = copy.deepcopy(link)
            _name_visuals(copied)
            root.append(copied)
    for joint in arm.findall("joint"):
        if joint.find("child").get("link") in keep_links:
            root.append(copy.deepcopy(joint))

    seen_materials = set()
    for side in SIDES:
        hand = ET.parse(REVO3_URDF_DIR / f"revo3_{side}.urdf").getroot()
        for material in hand.findall("material"):
            name = material.get("name")
            if name not in seen_materials:
                seen_materials.add(name)
                root.append(copy.deepcopy(material))
        for link in hand.findall("link"):
            if link.get("name") == "world":
                continue
            copied = copy.deepcopy(link)
            _name_visuals(copied)
            _ensure_inertial(copied)
            for mesh in copied.iter("mesh"):
                basename = Path(mesh.get("filename", "")).name
                mesh.set("filename", f"{REVO3_URDF_MESH_PREFIX}/{side}/{basename}")
            root.append(copied)
        for joint in hand.findall("joint"):
            if joint.get("name") == f"{side}_hand_base_joint":
                continue
            root.append(copy.deepcopy(joint))

        mount = ET.SubElement(root, "joint", {"name": f"{side}_revo3_mount", "type": "fixed"})
        ET.SubElement(
            mount,
            "origin",
            {
                "xyz": _fmt(HAND_MOUNT_OFFSET),
                "rpy": f"0 0 {HAND_MOUNT_YAW:.16g}",
            },
        )
        ET.SubElement(mount, "parent", {"link": f"{side}_arm_flange_link"})
        ET.SubElement(mount, "child", {"link": f"{side}_hand_base_link"})

    names = [link.get("name") for link in root.findall("link")]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"Duplicate link names in combined URDF: {duplicates}")
    _write_xml(root, SOURCE_URDF)


def _add_defaults(root: ET.Element, insert_at: int) -> None:
    defaults = ET.Element("default")
    for _, _, cls, kp, kv in ARM_JOINT_TIERS:
        child = ET.SubElement(defaults, "default", {"class": cls})
        ET.SubElement(child, "position", {"kp": kp, "kv": kv})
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
        if basename in CVTE_MESHES:
            mesh.set("file", f"{CVTE_MESH_DIR_REL}/{basename}")
        elif basename.startswith("left_"):
            mesh.set("file", f"{REVO3_MESH_DIR_REL}/left/{basename}")
        elif basename.startswith("right_"):
            mesh.set("file", f"{REVO3_MESH_DIR_REL}/right/{basename}")
        else:
            raise ValueError(f"Unexpected mesh in converted scene: {basename}")


def _strip_collision_geoms(root: ET.Element) -> None:
    """Drop every non-visual geom, then the meshes only they referenced."""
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
    spec = CVTECArmD3Revo3Spec()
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
        if forcerange and any(abs(float(v)) > 0.0 for v in forcerange.split()):
            attrs["forcerange"] = forcerange
        ET.SubElement(actuator, "position", attrs)

    for side in SIDES:
        for index in range(1, spec.arm_joint_count + 1):
            add(_arm_tier_for_index(index), f"{side}_arm_joint{index}")
        for name in spec.hand_joint_names(side):
            ctrlrange, forcerange = joint_info[name]
            if forcerange and any(abs(float(v)) > 0.0 for v in forcerange.split()):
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
    spec = CVTECArmD3Revo3Spec()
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


def _check(scene_path: Path) -> None:
    """Verify the Revo3 hands sit on the D3 flange with the expected pose."""
    model = mujoco.MjModel.from_xml_path(str(scene_path))
    spec = CVTECArmD3Revo3Spec()
    if (model.nq, model.nv, model.nu) != EXPECTED_DIMENSIONS or model.neq:
        raise ValueError(
            f"Expected (nq, nv, nu, neq) == {EXPECTED_DIMENSIONS + (0,)}, got "
            f"({model.nq}, {model.nv}, {model.nu}, {model.neq})"
        )
    robot_geoms = [
        geom for geom in range(model.ngeom) if model.body(int(model.geom_bodyid[geom])).name != "world"
    ]
    if any(model.geom_contype[geom] or model.geom_conaffinity[geom] for geom in robot_geoms):
        raise ValueError("Scene still carries colliding robot geoms; CVTE scenes run collision-free")

    # 1. Wrench-to-hand mounting: flange -> +3.19 mm -> 180 deg clock -> hand base.
    for side in SIDES:
        hand = model.body(f"{side}_hand_base_link")
        expected_pos = np.asarray(HAND_MOUNT_OFFSET, dtype=np.float64)
        if np.max(np.abs(hand.pos - expected_pos)) > 1e-9:
            raise ValueError(
                f"{side}_hand_base_link sits at {hand.pos.tolist()}, expected {expected_pos.tolist()}"
            )
        w, qx, qy, qz = hand.quat
        if max(abs(w), abs(qx), abs(qy), abs(abs(qz) - 1.0)) > 1e-9:
            raise ValueError(f"{side}_hand_base_link is not clocked by 180 deg about Z: {hand.quat}")
    print(f"  hand mount: +{HAND_MOUNT_OFFSET[2] * 1000:g} mm, 180 deg clock about flange Z")

    # 2. Home pose: fingers forward, palms down, thumbs inboard, mirrored pair.
    data = _home_data(model)
    for side in SIDES:
        base_id = model.body(f"{side}_hand_base_link").id
        xmat = data.xmat[base_id].reshape(3, 3)
        palm_normal = xmat[:, 0]
        finger_axis = xmat[:, 2]
        if not palm_normal[2] < -0.999:
            raise ValueError(f"{side} palm normal is not down: {palm_normal.round(4).tolist()}")
        if not finger_axis[0] > 0.999:
            raise ValueError(f"{side} fingers are not forward: {finger_axis.round(4).tolist()}")
        base_pos = data.xpos[base_id]
        index_id = model.body(f"{side}_index_retarget_tip").id
        thumb_id = model.body(f"{side}_thumb_retarget_tip").id
        index = data.xpos[index_id]
        thumb = data.xpos[thumb_id]
        if not index[0] > base_pos[0] + 0.15:
            raise ValueError(f"{side} fingers do not extend forward: {index.round(4).tolist()}")
        sign = 1.0 if side == "left" else -1.0
        if not sign * thumb[1] < sign * base_pos[1] - 0.10:
            raise ValueError(f"{side} thumb is not inboard: {thumb.round(4).tolist()}")

    left_index = data.xpos[model.body("left_index_retarget_tip").id]
    right_index = data.xpos[model.body("right_index_retarget_tip").id]
    if not np.allclose(left_index[[0, 2]], right_index[[0, 2]], atol=1e-3) or left_index[1] <= 0.0 < right_index[1]:
        raise ValueError(
            f"hands are not mirrored: left {left_index.round(4).tolist()}, right {right_index.round(4).tolist()}"
        )

    # 3. Index flexion curls the fingertip down toward the palm.
    index_joint = "left_index_MCP_joint"
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, index_joint)
    before = data.xpos[model.body("left_index_retarget_tip").id].copy()
    data.qpos[model.jnt_qposadr[joint_id]] += np.radians(10.0)
    mujoco.mj_forward(model, data)
    travel = (data.xpos[model.body("left_index_retarget_tip").id] - before) * 1000.0
    if travel[2] > -5.0:
        raise ValueError(f"Index flexion does not drop the fingertip: {travel.round(2).tolist()} mm")
    print(f"  10 deg index flexion moves the fingertip {travel.round(2).tolist()} mm")

    # 4. Every hand joint/actuator declared by the spec exists with its range.
    for side in SIDES:
        for name in spec.arm_joint_names(side) + spec.hand_joint_names(side):
            if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) == -1:
                raise ValueError(f"Missing joint {name}")
            if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) == -1:
                raise ValueError(f"Missing actuator {name}")
    print(f"  hand joints: {len(spec.hand_joint_names('left'))} per side; visual geoms: {len(robot_geoms)}")


def build() -> None:
    for path in (D3_ARM_URDF, REVO3_URDF_DIR):
        if not path.exists():
            raise FileNotFoundError(f"Missing source: {path}")
    _build_combined_urdf()
    with tempfile.TemporaryDirectory(prefix="cvte_carm_d3_revo3_build_") as temp_string:
        body_mjcf = Path(temp_string) / "body.xml"
        _convert_urdf_to_mjcf(SOURCE_URDF, body_mjcf)
        _assemble_scene(body_mjcf, SCENE_PATH)
        _add_home_keyframe(SCENE_PATH)
    print(f"Wrote {SOURCE_URDF.relative_to(ROOT)}")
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
