"""CVTE CARM D3 + BrainCo Revo3 scene, spec, and AnyDex hand mapping."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from example import teleop_sim
from utils.core.arm_controller import TeleopArmController
from utils.robots.cvte_carm_d3_revo3 import (
    ARM_HOME_QPOS,
    HAND_MOUNT_OFFSET,
    CVTECArmD3Revo3Spec,
)

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "example" / "scene_config" / "scene_cvte_carm_d3_revo3.xml"
BUILDER = ROOT / "tools" / "build_cvte_carm_d3_revo3_scene.py"
ANYDEX_ROOT = ROOT / "third_party" / "AnyDexRetarget"
ANYDEX_CONFIG = (
    ANYDEX_ROOT / "example" / "config" / "adaptive" / "pico4" / "pico4_revo3_hand.yaml"
)


@pytest.fixture(scope="module")
def spec() -> CVTECArmD3Revo3Spec:
    return CVTECArmD3Revo3Spec()


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(str(SCENE))


def _object_id(model: mujoco.MjModel, object_type, name: str) -> int:
    object_id = mujoco.mj_name2id(model, object_type, name)
    assert object_id != -1, f"Missing {name}"
    return object_id


def _home_data(model: mujoco.MjModel) -> mujoco.MjData:
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(
        model, data, _object_id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    )
    mujoco.mj_forward(model, data)
    return data


def _arm_controller(model: mujoco.MjModel, data: mujoco.MjData, spec, side: str) -> TeleopArmController:
    return TeleopArmController(
        model,
        data,
        mujoco.MjData(model),
        side,
        SimpleNamespace(
            position_scale=1.0,
            ema_alpha=1.0,
            rot_weight=1.0,
            ik_damping=1e-3,
            ik_current_weight=0.1,
        ),
        hand_config=None,
        hand_type=spec.hand_type,
        home_qpos=spec.arm_home_qpos(side),
        robot_label="cvte+revo3",
        arm_joint_names=spec.arm_joint_names(side),
        hand_joint_names=spec.hand_joint_names(side),
        ee_body_name=spec.ee_body_name(side),
        ee_flange_offset=spec.ee_flange_offset(side),
        base_body_name=spec.base_body_name,
        hand_qpos_mapping=spec.hand_qpos_mapping,
    )


def test_scene_loads_cvte_revo3_combination(model: mujoco.MjModel, spec) -> None:
    # 7 arm joints + 21 hand joints per side, each with a position actuator.
    assert (model.nq, model.nv, model.nu) == (56, 56, 56)
    assert model.neq == 0
    assert spec.hand_type == "revo3_hand"
    assert spec.retarget_hand_type == "revo3_hand"
    assert spec.torso_joint_names == ()
    assert spec.head_joint_names == ()

    for side in ("left", "right"):
        assert len(spec.hand_joint_names(side)) == 21
        for joint_name in spec.arm_joint_names(side) + spec.hand_joint_names(side):
            _object_id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
            _object_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, joint_name)
        _object_id(model, mujoco.mjtObj.mjOBJ_BODY, spec.ee_body_name(side))
        _object_id(model, mujoco.mjtObj.mjOBJ_BODY, spec.flange_body_name(side))
    _object_id(model, mujoco.mjtObj.mjOBJ_BODY, spec.base_body_name)

    # The Revo3 hand joints are declared in the scene's own order.
    declared = tuple(
        model.joint(i).name
        for i in range(model.njnt)
        if model.joint(i).name in set(spec.hand_joint_names("left"))
    )
    assert declared == spec.hand_joint_names("left")


def test_home_keyframe_is_within_limits(model: mujoco.MjModel, spec) -> None:
    data = _home_data(model)
    for side in ("left", "right"):
        for joint_name in spec.arm_joint_names(side) + spec.hand_joint_names(side):
            joint_id = _object_id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
            value = data.qpos[model.jnt_qposadr[joint_id]]
            lower, upper = model.jnt_range[joint_id]
            assert lower <= value <= upper, f"{joint_name}={value} outside [{lower}, {upper}]"
        np.testing.assert_allclose(
            [
                data.qpos[model.jnt_qposadr[_object_id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]]
                for n in spec.arm_joint_names(side)
            ],
            ARM_HOME_QPOS[side],
            atol=1e-12,
        )
        for joint_name in spec.hand_joint_names(side):
            joint_id = _object_id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
            assert data.qpos[model.jnt_qposadr[joint_id]] == 0.0


def test_hand_mounts_on_the_d3_tool_plate_with_180_clock(model: mujoco.MjModel) -> None:
    for side in ("left", "right"):
        hand = model.body(f"{side}_hand_base_link")
        x, y, z = hand.pos
        assert (x, y, z) == pytest.approx(HAND_MOUNT_OFFSET, abs=1e-9)
        w, qx, qy, qz = hand.quat
        assert (w, qx, qy) == pytest.approx((0.0, 0.0, 0.0), abs=1e-9)
        assert abs(qz) == pytest.approx(1.0, abs=1e-9)


def test_home_pose_fingers_forward_palms_down_thumbs_inboard(model: mujoco.MjModel) -> None:
    data = _home_data(model)
    for side in ("left", "right"):
        base_id = model.body(f"{side}_hand_base_link").id
        xmat = data.xmat[base_id].reshape(3, 3)
        np.testing.assert_allclose(xmat[:, 0], [0.0, 0.0, -1.0], atol=1e-5)  # palm down
        np.testing.assert_allclose(xmat[:, 2], [1.0, 0.0, 0.0], atol=1e-5)  # fingers +X

        base_pos = data.xpos[base_id]
        index = data.xpos[model.body(f"{side}_index_retarget_tip").id]
        thumb = data.xpos[model.body(f"{side}_thumb_retarget_tip").id]
        assert index[0] > base_pos[0] + 0.15
        sign = 1.0 if side == "left" else -1.0
        assert sign * thumb[1] < sign * base_pos[1] - 0.10

    left_index = data.xpos[model.body("left_index_retarget_tip").id]
    right_index = data.xpos[model.body("right_index_retarget_tip").id]
    assert left_index[0] == pytest.approx(right_index[0], abs=1e-3)
    assert left_index[2] == pytest.approx(right_index[2], abs=1e-3)
    assert left_index[1] == pytest.approx(-right_index[1], abs=1e-3)


def test_index_flexion_drops_the_fingertip(model: mujoco.MjModel) -> None:
    data = _home_data(model)
    joint_id = _object_id(model, mujoco.mjtObj.mjOBJ_JOINT, "left_index_MCP_joint")
    before = data.xpos[model.body("left_index_retarget_tip").id].copy()
    data.qpos[model.jnt_qposadr[joint_id]] += np.radians(10.0)
    mujoco.mj_forward(model, data)
    travel = (data.xpos[model.body("left_index_retarget_tip").id] - before) * 1000.0
    np.testing.assert_allclose(travel, (-1.38, 1.12, -18.0), atol=0.1)


def test_only_visual_geoms_are_shipped(model: mujoco.MjModel) -> None:
    robot_geoms = [
        geom for geom in range(model.ngeom) if model.body(int(model.geom_bodyid[geom])).name != "world"
    ]
    assert len(robot_geoms) > 0
    assert all(model.geom_contype[geom] == 0 for geom in robot_geoms)
    assert all(model.geom_conaffinity[geom] == 0 for geom in robot_geoms)


def _anydex_joint_names(side: str) -> tuple[str, ...]:
    sys.path.insert(0, str(ANYDEX_ROOT))
    try:
        from anydexretarget import Retargeter
    finally:
        sys.path.pop(0)

    retargeter = Retargeter.from_yaml(str(ANYDEX_CONFIG), side)
    return tuple(retargeter.optimizer.robot.dof_joint_names)


def test_hand_mapping_matches_current_anydex_revo3_order(spec) -> None:
    for side in ("left", "right"):
        source = _anydex_joint_names(side)
        expected = tuple(source.index(name) for name in spec.hand_joint_names(side))
        assert spec.hand_qpos_mapping == expected
    assert sorted(spec.hand_qpos_mapping) == list(range(21))


def test_retargeted_hand_angles_land_on_the_mapped_joints(model: mujoco.MjModel, spec) -> None:
    data = _home_data(model)
    controller = _arm_controller(model, data, spec, "left")
    controller.latest_hand_qpos = np.arange(21, dtype=np.float64)
    controller.write_solution_to_data(np.concatenate([data.qpos, np.zeros(model.nq)])[: model.nq])
    for index, joint_name in enumerate(spec.hand_joint_names("left")):
        joint_id = _object_id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        assert data.qpos[model.jnt_qposadr[joint_id]] == pytest.approx(
            float(spec.hand_qpos_mapping[index]), abs=1e-12
        )


def test_pinch_does_not_drive_a_21_dof_hand(model: mujoco.MjModel, spec) -> None:
    data = _home_data(model)
    controller = _arm_controller(model, data, spec, "left")
    assert len(controller.hand_dof_indices) == 21
    assert controller.update_hand_from_pinch(0.05) is False
    assert controller.latest_hand_qpos is None


def test_hand_config_resolves_for_every_input_source(spec) -> None:
    for source in ("pico4", "avp", "quest3"):
        path = spec.hand_config_path(source)
        assert path.is_file(), f"missing retarget config {path}"
        assert path.name == f"{source}_revo3_hand.yaml"


def test_revo3_overrides_mirror_the_left_rotation_and_match_arm_filter(spec) -> None:
    assert spec.hand_lp_alpha == pytest.approx(0.4)
    for source, right_x in (("pico4", -10.0), ("avp", -7.0), ("quest3", -7.0)):
        right = spec.hand_retarget_overrides(source, "right")
        left = spec.hand_retarget_overrides(source, "left")
        assert right["lp_alpha"] == pytest.approx(spec.hand_lp_alpha)
        assert left["lp_alpha"] == pytest.approx(spec.hand_lp_alpha)
        assert right["mediapipe_rotation"]["x"] == pytest.approx(right_x)
        assert left["mediapipe_rotation"]["x"] == pytest.approx(-right_x)


def test_revo3_controller_builds_a_side_aware_retargeter(model: mujoco.MjModel, spec) -> None:
    for side, expected_x in (("left", 10.0), ("right", -10.0)):
        data = _home_data(model)
        controller = TeleopArmController(
            model,
            data,
            mujoco.MjData(model),
            side,
            SimpleNamespace(
                position_scale=1.0,
                ema_alpha=1.0,
                rot_weight=1.0,
                ik_damping=1e-3,
                ik_current_weight=0.1,
            ),
            hand_config=str(spec.hand_config_path("pico4", side)),
            hand_type=spec.hand_type,
            hand_retarget_overrides=spec.hand_retarget_overrides("pico4", side),
            home_qpos=spec.arm_home_qpos(side),
            robot_label="cvte+revo3",
            arm_joint_names=spec.arm_joint_names(side),
            hand_joint_names=spec.hand_joint_names(side),
            ee_body_name=spec.ee_body_name(side),
            base_body_name=spec.base_body_name,
            hand_qpos_mapping=spec.hand_qpos_mapping,
        )
        retargeter = controller.hand_retargeter._retargeter
        assert retargeter.lp_filter.alpha == pytest.approx(spec.hand_lp_alpha)
        assert retargeter.rotation_xyz["x"] == pytest.approx(expected_x)
        assert retargeter.num_joints == 21


def test_cvte_revo3_registered_in_teleop_sim_cli(monkeypatch) -> None:
    assert teleop_sim._normalize_hand("cvte", "revo3") == "revo3"
    assert teleop_sim._normalize_hand("cvte", "revo3_hand") == "revo3"
    assert teleop_sim._normalize_hand("cvte", "brainco_revo3") == "revo3"
    assert teleop_sim._ROBOT_HAND_SPECS[("cvte", "revo3")] is teleop_sim._CVTE_CARM_D3_REVO3_SPEC

    captured = {}
    monkeypatch.setattr(sys, "argv", ["teleop_sim.py", "--robot", "cvte", "--hand", "revo3"])
    monkeypatch.setattr(teleop_sim, "_run_bimanual", lambda args: captured.update(vars(args)))

    teleop_sim.main()

    assert captured["robot"] == "cvte"
    assert captured["hand"] == "revo3"


def test_checked_in_revo3_scene_passes_the_builder_checks() -> None:
    module_spec = importlib.util.spec_from_file_location("build_cvte_carm_d3_revo3_scene", BUILDER)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    module._check(SCENE)


def test_default_hand_for_cvte_is_still_the_gripper() -> None:
    assert teleop_sim._normalize_hand("cvte", None) == "gripper"
