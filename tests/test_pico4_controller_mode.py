"""Pico 4 controller mode: grip dead-man, controller pose, trigger gripper."""
import threading
from types import SimpleNamespace

import numpy as np

from utils.adapters.input.pico4 import transform_pico4_to_robot_pose
from utils.core.arm_controller import TeleopArmController
from utils.core.input_stream import TeleopInputStream


class FakePico4:
    def __init__(self, controllers):
        self.controllers = controllers

    def get_controller(self, side="right"):
        return self.controllers.get(side)


def controller(grip=1.0, trigger=0.0, menu=False):
    return {
        "pose": np.array([0.2, 1.1, -0.4, 0.0, 0.0, 0.0, 1.0]),
        "axisX": 0.0, "axisY": 0.0, "grip": grip, "trigger": trigger,
        "axisClick": False, "primaryButton": False, "secondaryButton": False,
        "menuButton": menu,
    }


class FakeTracker:
    def __init__(self):
        self.resets = 0

    def reset_input_reference(self):
        self.resets += 1


class FakeArm:
    def __init__(self):
        self.tracker = FakeTracker()
        self.poses = []
        self.triggers = []

    def update_from_pose(self, *pose):
        self.poses.append(pose)

    def update_hand_from_trigger(self, value):
        self.triggers.append(value)
        return True


def stream_with(pico, mode="controller"):
    stream = TeleopInputStream.__new__(TeleopInputStream)
    stream.avp_input = None
    stream.pico4_input = pico
    stream.pico4_input_mode = mode
    return stream


def test_grip_release_holds_arm_and_re_anchors():
    arm = FakeArm()
    stream = stream_with(FakePico4({"right": controller(grip=0.0)}))
    result = stream.poll_arms(None, arm, None)
    assert not result.saw_valid_data
    assert arm.tracker.resets == 1
    assert arm.poses == [] and arm.triggers == []


def test_grip_pressed_tracks_controller_pose_and_trigger():
    arm = FakeArm()
    stream = stream_with(FakePico4({"right": controller(grip=1.0, trigger=0.8)}))
    result = stream.poll_arms(None, arm, None)
    assert result.saw_valid_data
    assert arm.tracker.resets == 0
    assert len(arm.poses) == 1
    expected = transform_pico4_to_robot_pose(
        np.array([0.2, 1.1, -0.4]), np.array([0.0, 0.0, 0.0, 1.0])
    )
    np.testing.assert_allclose(arm.poses[0][0], expected[0])
    np.testing.assert_allclose(arm.poses[0][1], expected[1])
    assert arm.triggers == [0.8]


def test_missing_controller_is_not_valid_data():
    arm = FakeArm()
    stream = stream_with(FakePico4({}))
    result = stream.poll_arms(None, arm, None)
    assert not result.saw_valid_data
    assert arm.poses == []


def test_menu_button_stops_only_when_allowed():
    arm = FakeArm()
    stream = stream_with(FakePico4({"right": controller(menu=True)}))
    assert not stream.poll_arms(None, arm, None).stop_requested
    assert stream.poll_arms(None, arm, None, allow_stop_gesture=True).stop_requested


def test_hand_mode_still_uses_bare_hand_path():
    arm = FakeArm()
    arm.update_hand_from_mediapipe = lambda pts: False
    arm.update_hand_from_pinch = lambda d: False
    calls = []
    arm.update_from_pose = lambda *pose: calls.append(pose)
    pico = FakePico4({})
    pico.get_landmarks_mediapipe = lambda side: None
    pico.get_pinch_distance = lambda side: None
    pico.get_wrist_pose = lambda side: ((0.1, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    result = stream_with(pico, mode="hand").poll_arms(None, arm, None)
    assert result.saw_valid_data and len(calls) == 1


def _gripper_controller(low=0.0, high=0.04, joints=1):
    arm = TeleopArmController.__new__(TeleopArmController)
    arm.model = SimpleNamespace(jnt_range=np.array([[low, high]]))
    arm.hand_dof_indices = np.arange(joints)
    arm.hand_joint_ids = [0]
    arm.latest_hand_qpos = None
    return arm


def test_trigger_maps_to_gripper_range():
    arm = _gripper_controller()
    assert arm.update_hand_from_trigger(0.0)
    np.testing.assert_allclose(arm.latest_hand_qpos, [0.04])
    assert arm.update_hand_from_trigger(1.0)
    np.testing.assert_allclose(arm.latest_hand_qpos, [0.0])
    assert arm.update_hand_from_trigger(0.5)
    np.testing.assert_allclose(arm.latest_hand_qpos, [0.02])
    assert arm.update_hand_from_trigger(2.0)  # Clamped, not rejected.
    np.testing.assert_allclose(arm.latest_hand_qpos, [0.0])


def test_trigger_ignores_dexterous_hands_and_bad_values():
    arm = _gripper_controller(joints=6)
    assert not arm.update_hand_from_trigger(0.5)
    assert arm.latest_hand_qpos is None
    assert not _gripper_controller().update_hand_from_trigger(float("nan"))
