"""CVTE CARM D3 + Sharpa Wave scene, spec, and AnyDex hand mapping."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from example import teleop_sim
from utils.core.arm_controller import TeleopArmController
from utils.robots.cvte_carm_d3_sharpa import ARM_HOME_QPOS, CVTECArmD3SharpaSpec

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "example" / "scene_config" / "scene_cvte_carm_d3_sharpa.xml"
BUILDER = ROOT / "tools" / "build_cvte_carm_d3_sharpa_scene.py"
ANYDEX_ROOT = ROOT / "third_party" / "AnyDexRetarget"
ANYDEX_CONFIG = ANYDEX_ROOT / "example" / "config" / "adaptive" / "pico4" / "pico4_sharpa_hand.yaml"


@pytest.fixture(scope="module")
def spec() -> CVTECArmD3SharpaSpec:
    return CVTECArmD3SharpaSpec()


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(str(SCENE))


def _object_id(model: mujoco.MjModel, object_type, name: str) -> int:
    object_id = mujoco.mj_name2id(model, object_type, name)
    assert object_id != -1, f"Missing {name}"
    return object_id


def _home_data(model: mujoco.MjModel) -> mujoco.MjData:
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, _object_id(model, mujoco.mjtObj.mjOBJ_KEY, "home"))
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
        robot_label="cvte+sharpa",
        arm_joint_names=spec.arm_joint_names(side),
        hand_joint_names=spec.hand_joint_names(side),
        ee_body_name=spec.ee_body_name(side),
        base_body_name=spec.base_body_name,
        hand_qpos_mapping=spec.hand_qpos_mapping,
    )


def _frame_mm(model, data, name: str) -> np.ndarray:
    base = model.body("base_link").id
    return (data.xpos[model.body(name).id] - data.xpos[base]) * 1000.0


def test_scene_loads_cvte_sharpa_combination(model: mujoco.MjModel, spec: CVTECArmD3SharpaSpec) -> None:
    # 7 arm joints + 22 hand joints per side, each with a position actuator.
    assert (model.nq, model.nv, model.nu) == (58, 58, 58)
    assert model.neq == 0
    assert spec.hand_type == "sharpa_wave"
    assert spec.torso_joint_names == ()
    assert spec.head_joint_names == ()

    for side in ("left", "right"):
        assert len(spec.hand_joint_names(side)) == 22
        for joint_name in spec.arm_joint_names(side) + spec.hand_joint_names(side):
            _object_id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
            _object_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, joint_name)
        _object_id(model, mujoco.mjtObj.mjOBJ_BODY, spec.ee_body_name(side))
        _object_id(model, mujoco.mjtObj.mjOBJ_BODY, spec.flange_body_name(side))
    _object_id(model, mujoco.mjtObj.mjOBJ_BODY, spec.base_body_name)


def test_home_keyframe_is_within_limits(model: mujoco.MjModel, spec: CVTECArmD3SharpaSpec) -> None:
    data = _home_data(model)
    for side in ("left", "right"):
        for joint_name in spec.arm_joint_names(side) + spec.hand_joint_names(side):
            joint_id = _object_id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
            value = data.qpos[model.jnt_qposadr[joint_id]]
            lower, upper = model.jnt_range[joint_id]
            assert lower <= value <= upper, f"{joint_name}={value} outside [{lower}, {upper}]"
        np.testing.assert_allclose(
            [data.qpos[model.jnt_qposadr[_object_id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]] for n in spec.arm_joint_names(side)],
            ARM_HOME_QPOS,
            atol=1e-12,
        )
        for joint_name in spec.hand_joint_names(side):
            joint_id = _object_id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
            assert data.qpos[model.jnt_qposadr[joint_id]] == 0.0


def test_wrist_chain_matches_the_reference_interface(model: mujoco.MjModel) -> None:
    """arm_flange -> +3.19 -> tool plate -> 180 deg -> adapter -> +14 -> B flange
    -> +0.5 -> wrist -> +29 -> palm, all along the local +Z, in mm."""
    expected_mm = {
        "d3_tool_plate": 3.19,
        "adapter": 0.0,
        "hand_flange": 14.0,
        "hand_wrist": 0.5,
        "hand_C_MC": 29.0,
    }
    for side in ("left", "right"):
        for body, dz_mm in expected_mm.items():
            x, y, z = model.body(f"{side}_{body}").pos
            assert (x, y, z) == pytest.approx((0.0, 0.0, dz_mm / 1000.0), abs=1e-9)
        # The adapter is clocked 180 deg about Z so both hands share one part.
        w, qx, qy, qz = model.body(f"{side}_adapter").quat
        assert (w, qx, qy) == pytest.approx((0.0, 0.0, 0.0), abs=1e-9)
        assert abs(qz) == pytest.approx(1.0, abs=1e-9)


def test_home_pose_matches_the_reference_assembly(model: mujoco.MjModel) -> None:
    """Fingers forward, palms down, thumbs inboard: the reference's own FK."""
    reference_mm = {
        "left_adapter": (339.003, 202.0, -330.5),
        "left_hand_C_MC": (382.503, 202.0003, -330.5),
        "left_thumb_fingertip": (492.7245, 78.6957, -345.8917),
        "left_index_fingertip": (582.9125, 171.7022, -331.5),
        "right_adapter": (339.003, -202.0, -330.5),
        "right_hand_C_MC": (382.503, -201.9997, -330.5),
        "right_thumb_fingertip": (492.7227, -78.6934, -345.8925),
        "right_index_fingertip": (582.9118, -171.6977, -331.5001),
    }
    data = _home_data(model)
    for name, expected in reference_mm.items():
        np.testing.assert_allclose(_frame_mm(model, data, name), expected, atol=0.3, err_msg=name)

    palm = _frame_mm(model, data, "left_hand_C_MC")
    index = _frame_mm(model, data, "left_index_fingertip")
    thumb = _frame_mm(model, data, "left_thumb_fingertip")
    assert index[0] > palm[0] + 150.0  # fingers point forward
    assert thumb[1] < palm[1] - 100.0  # thumb is inboard on the left
    # Mirrored pair: same X/Z, opposite Y.
    right_palm = _frame_mm(model, data, "right_hand_C_MC")
    assert right_palm[0] == pytest.approx(palm[0], abs=1e-3)
    assert right_palm[1] == pytest.approx(-palm[1], abs=1e-3)
    assert right_palm[2] == pytest.approx(palm[2], abs=1e-3)


def test_index_flexion_drops_toward_the_palm(model: mujoco.MjModel) -> None:
    data = _home_data(model)
    joint_id = _object_id(model, mujoco.mjtObj.mjOBJ_JOINT, "left_index_MCP_FE")
    before = data.xpos[model.body("left_index_fingertip").id].copy()
    data.qpos[model.jnt_qposadr[joint_id]] += np.radians(10.0)
    mujoco.mj_forward(model, data)
    travel = (data.xpos[model.body("left_index_fingertip").id] - before) * 1000.0
    np.testing.assert_allclose(travel, (-1.5877, -0.0001, -18.1478), atol=0.05)


def test_only_visual_geoms_are_shipped(model: mujoco.MjModel) -> None:
    robot_geoms = [
        geom for geom in range(model.ngeom) if model.body(int(model.geom_bodyid[geom])).name != "world"
    ]
    assert len(robot_geoms) == 87  # the reference study's visual count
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


def test_hand_mapping_matches_current_anydex_sharpa_order(spec: CVTECArmD3SharpaSpec) -> None:
    for side in ("left", "right"):
        source = _anydex_joint_names(side)
        expected = tuple(source.index(name) for name in spec.hand_joint_names(side))
        assert spec.hand_qpos_mapping == expected
    assert sorted(spec.hand_qpos_mapping) == list(range(22))


def test_retargeted_hand_angles_land_on_the_mapped_joints(model: mujoco.MjModel, spec) -> None:
    data = _home_data(model)
    controller = _arm_controller(model, data, spec, "left")
    controller.latest_hand_qpos = np.arange(22, dtype=np.float64)
    controller.write_solution_to_data(np.concatenate([data.qpos, np.zeros(model.nq)])[: model.nq])
    for index, joint_name in enumerate(spec.hand_joint_names("left")):
        joint_id = _object_id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        assert data.qpos[model.jnt_qposadr[joint_id]] == pytest.approx(
            float(spec.hand_qpos_mapping[index]), abs=1e-12
        )


def test_pinch_does_not_drive_a_22_dof_hand(model: mujoco.MjModel, spec) -> None:
    data = _home_data(model)
    controller = _arm_controller(model, data, spec, "left")
    assert len(controller.hand_dof_indices) == 22
    assert controller.update_hand_from_pinch(0.05) is False
    assert controller.latest_hand_qpos is None


def test_hand_config_resolves_for_every_input_source(spec: CVTECArmD3SharpaSpec) -> None:
    for source in ("pico4", "avp", "quest3"):
        path = spec.hand_config_path(source)
        assert path.is_file(), f"missing retarget config {path}"
        assert path.name == f"{source}_sharpa_hand.yaml"


def test_cvte_sharpa_registered_in_teleop_sim_cli(monkeypatch) -> None:
    assert teleop_sim._normalize_hand("cvte", "sharpa") == "sharpa"
    assert teleop_sim._normalize_hand("cvte", "sharpa_wave") == "sharpa"
    assert teleop_sim._ROBOT_HAND_SPECS[("cvte", "sharpa")] is teleop_sim._CVTE_CARM_D3_SHARPA_SPEC

    captured = {}
    monkeypatch.setattr(sys, "argv", ["teleop_sim.py", "--robot", "cvte", "--hand", "sharpa"])
    monkeypatch.setattr(teleop_sim, "_run_bimanual", lambda args: captured.update(vars(args)))

    teleop_sim.main()

    assert captured["robot"] == "cvte"
    assert captured["hand"] == "sharpa"


def test_checked_in_scene_passes_the_builder_checks() -> None:
    module_spec = importlib.util.spec_from_file_location("build_cvte_carm_d3_sharpa_scene", BUILDER)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    module._check(SCENE)


def test_default_hand_for_cvte_is_still_the_gripper() -> None:
    assert teleop_sim._normalize_hand("cvte", None) == "gripper"


def test_sharpa_overrides_mirror_the_left_rotation_and_speed_up_the_filter(spec) -> None:
    # The upstream Sharpa YAMLs hold a right-hand mediapipe_rotation and leave
    # lp_alpha unset (0.2 default). The left hand needs x/z negated, and the
    # low-pass matches the arm's 0.8 EMA.
    assert spec.hand_lp_alpha == pytest.approx(0.8)
    for source, right_x in (("pico4", -10.0), ("avp", -7.0), ("quest3", -7.0)):
        right = spec.hand_retarget_overrides(source, "right")
        left = spec.hand_retarget_overrides(source, "left")
        assert right["lp_alpha"] == pytest.approx(spec.hand_lp_alpha)
        assert left["lp_alpha"] == pytest.approx(spec.hand_lp_alpha)
        assert right["mediapipe_rotation"]["x"] == pytest.approx(right_x)
        assert left["mediapipe_rotation"]["x"] == pytest.approx(-right_x)


def test_sharpa_controller_builds_a_side_aware_retargeter(model: mujoco.MjModel, spec) -> None:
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
            robot_label="cvte+sharpa",
            arm_joint_names=spec.arm_joint_names(side),
            hand_joint_names=spec.hand_joint_names(side),
            ee_body_name=spec.ee_body_name(side),
            base_body_name=spec.base_body_name,
            hand_qpos_mapping=spec.hand_qpos_mapping,
        )
        retargeter = controller.hand_retargeter._retargeter
        assert retargeter.lp_filter.alpha == pytest.approx(spec.hand_lp_alpha)
        assert retargeter.rotation_xyz["x"] == pytest.approx(expected_x)


def test_sim_passes_the_overrides_only_for_spec_configs(spec) -> None:
    args = SimpleNamespace(hand_config=None, input_source="pico4")
    overrides = teleop_sim._hand_retarget_overrides(args, spec, "left")
    assert overrides["mediapipe_rotation"]["x"] == pytest.approx(10.0)
    custom = SimpleNamespace(hand_config="/tmp/custom.yaml", input_source="pico4")
    assert teleop_sim._hand_retarget_overrides(custom, spec, "left") is None
    assert teleop_sim._hand_retarget_overrides(args, teleop_sim._CVTE_CARM_D3_SPEC, "left") is None


@pytest.mark.parametrize(("argv", "expected"), [
    (["--robot", "cvte", "--hand", "sharpa"], 0.01),
    (["--robot", "cvte"], 0.01),
    (["--robot", "cvte", "--ik-current-weight", "0.2"], 0.2),
    (["--robot", "dexforce"], 0.1),
])
def test_sim_ik_current_weight_default(monkeypatch, argv, expected) -> None:
    captured = {}
    monkeypatch.setattr(sys, "argv", ["teleop_sim.py", *argv])
    monkeypatch.setattr(teleop_sim, "_run_bimanual", lambda args: captured.update(vars(args)))
    teleop_sim.main()
    assert captured["ik_current_weight"] == pytest.approx(expected)
