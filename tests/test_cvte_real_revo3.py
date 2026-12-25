"""CVTE CARM D3 real arms + BrainCo Revo3 real hands, with a fake Revo3 SDK."""

from __future__ import annotations

import enum
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from utils.adapters.output.revo3_real import (
    DEFAULT_SLAVE_IDS,
    REVO3_JOINT_COUNT,
    Revo3Error,
    Revo3RealOutput,
    revo3_positions,
)
from utils.robots.cvte_carm_d3_revo3 import CVTECArmD3Revo3Spec

SPEC = CVTECArmD3Revo3Spec()
# Scene joint order (middle, thumb, index, ring, little) expressed as indices
# into the SDK logical order (little, ring, middle, index, thumb).
SCENE_TO_SDK_ORDER = (
    17, 18, 19, 20,
    13, 14, 15, 16,
    0, 1, 2, 3,
    9, 10, 11, 12,
    6, 7, 8, 4, 5,
)


def _wait(predicate, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError("condition not reached before timeout")


class FakeHandSide(enum.Enum):
    Left = 0
    Right = 1


class FakeSafetyState(enum.Enum):
    Operational = 0
    RecoveryRequired = 1
    Faulted = 2
    Unknown = 3


class FakeServoSessionState(enum.Enum):
    Active = 0
    Expired = 1
    Closed = 2


class FakeDevice:
    def __init__(self, side=None, slave_id=0, serial="SN", port="/dev/ttyUSB0"):
        self.hand_side = side
        self.slave_id = slave_id
        self.serial_number = serial
        self.port_name = port
        self.protocol_type = "CanFd"
        self.model = None


class FakeStateService:
    def __init__(self, positions):
        self.positions = list(positions)

    async def snapshot(self):
        return SimpleNamespace(positions_deg=list(self.positions))


class FakeHealthService:
    def __init__(self, snapshot=None):
        self.snapshot_data = snapshot or SimpleNamespace(
            safety_state=FakeSafetyState.Operational,
            system_state=0,
            error_code=0,
            faulted_motor_count=0,
            motor_fault_codes=[0] * REVO3_JOINT_COUNT,
        )

    async def snapshot(self):
        return self.snapshot_data


class FakeConfigService:
    def __init__(self, lower, upper):
        self.lower = list(lower)
        self.upper = list(upper)

    async def snapshot(self):
        return SimpleNamespace(
            joint_min_position_deg=list(self.lower),
            joint_max_position_deg=list(self.upper),
        )


class FakeServoSession:
    def __init__(self, sdk, side, command_timeout_ms):
        self.sdk = sdk
        self.side = side
        self.command_timeout_ms = command_timeout_ms
        self.state = FakeServoSessionState.Active
        self.sent = []
        self.closed = False
        self.fail = side in sdk.fail_sides
        self._lock = threading.Lock()

    async def send_position(self, positions):
        if self.fail:
            raise RuntimeError(f"{self.side} send failed")
        with self._lock:
            self.sent.append(list(positions))
        self.sdk.sent_event.set()

    def close(self):
        self.closed = True
        self.state = FakeServoSessionState.Closed


class FakeMotion:
    def __init__(self, hand, sdk):
        self.hand = hand
        self.sdk = sdk
        self.sessions = []
        self.command_timeouts = []

    def open_servo(self, command_timeout_ms=None):
        self.command_timeouts.append(command_timeout_ms)
        session = FakeServoSession(self.sdk, self.hand.side, command_timeout_ms)
        self.sessions.append(session)
        return session


class FakeHand:
    def __init__(
        self,
        sdk,
        side,
        serial,
        *,
        positions=None,
        lower=None,
        upper=None,
        layout_count=REVO3_JOINT_COUNT,
        health=None,
    ):
        self.sdk = sdk
        self.side = side
        self.closed = False
        self.device_info = SimpleNamespace(
            hand_side=(FakeHandSide.Left if side == "left" else FakeHandSide.Right) if side in ("left", "right") else side,
            serial_number=serial,
            product_code="R3U",
            model="Ultra",
            hardware_revision="rev",
        )
        self.joint_layout = SimpleNamespace(
            joint_count=layout_count, layout_id="revo3_21", version=1
        )
        self.state = FakeStateService(positions if positions is not None else [0.0] * REVO3_JOINT_COUNT)
        self.health = FakeHealthService(health)
        self.config = FakeConfigService(
            lower if lower is not None else [-90.0] * REVO3_JOINT_COUNT,
            upper if upper is not None else [90.0] * REVO3_JOINT_COUNT,
        )
        self.motion = FakeMotion(self, sdk)

    async def close(self):
        self.closed = True


class FakeManager:
    def __init__(self, sdk):
        self.sdk = sdk
        self.closed = False
        self.discover_calls = []
        self.connect_all_calls = []

    async def discover(self, **kwargs):
        self.discover_calls.append(kwargs)
        return list(self.sdk.devices)

    async def connect_all(self, devices):
        self.connect_all_calls.append(list(devices))
        return [self.sdk.hand_factory(device) for device in devices]

    async def close(self):
        self.closed = True


class FakeSdk:
    HandSide = FakeHandSide
    SafetyState = FakeSafetyState
    ServoSessionState = FakeServoSessionState

    def __init__(self, devices=(), hand_factory=None, fail_sides=()):
        self.devices = list(devices)
        self.managers = []
        self.sessions = {}
        self.hand_factory = hand_factory or (lambda device: FakeHand(self, device.hand_side.name.lower() if device.hand_side else None, device.serial_number))
        self.fail_sides = set(fail_sides)
        self.sent_event = threading.Event()

    def Manager(self):
        manager = FakeManager(self)
        self.managers.append(manager)
        return manager


def _sdk_with_hands(*, sides=("left", "right"), positions=None, lower=None, upper=None,
                    health=None, layout_count=REVO3_JOINT_COUNT, fail_sides=(),
                    device_sides=True, slave_ids=None, hand_sides=None):
    slave_ids = slave_ids or {}
    devices = []
    hands = {}
    for side in sides:
        slave = slave_ids.get(side, DEFAULT_SLAVE_IDS[side])
        hand_side = None
        if device_sides:
            hand_side = FakeHandSide.Left if side == "left" else FakeHandSide.Right
        serial = f"SN-{side}"
        devices.append(FakeDevice(hand_side, slave, serial))
        reported_side = hand_sides.get(side, side) if hand_sides else side
        hands[serial] = FakeHand(
            None,
            reported_side,
            serial,
            positions=positions,
            lower=lower,
            upper=upper,
            layout_count=layout_count,
            health=health,
        )

    sdk = FakeSdk(devices, fail_sides=fail_sides)
    sdk.hand_factory = lambda device: hands[device.serial_number]
    for hand in hands.values():
        hand.sdk = sdk
        hand.motion.sdk = sdk
    return sdk, hands


def test_revo3_positions_maps_scene_order_to_sdk_degrees() -> None:
    scene_values = np.arange(REVO3_JOINT_COUNT, dtype=np.float64) * 0.01
    expected = np.degrees(scene_values[list(SCENE_TO_SDK_ORDER)])
    for side in ("left", "right"):
        result = revo3_positions(scene_values, SPEC.hand_joint_names(side))
        np.testing.assert_allclose(result, expected, atol=1e-12)


def test_revo3_positions_rejects_bad_joint_sets() -> None:
    names = SPEC.hand_joint_names("left")
    with pytest.raises(Revo3Error, match="Expected 21"):
        revo3_positions(np.zeros(20), names[:-1])
    with pytest.raises(Revo3Error, match="Unknown"):
        revo3_positions(np.zeros(21), (*names[:-1], "left_extra_joint"))
    with pytest.raises(Revo3Error, match="Duplicate"):
        revo3_positions(np.zeros(21), (*names[:-1], names[0]))
    values = np.zeros(21)
    values[0] = np.nan
    with pytest.raises(Revo3Error, match="finite"):
        revo3_positions(values, names)


def test_revo3_output_connects_streams_targets_and_closes() -> None:
    sdk, hands = _sdk_with_hands()
    output = Revo3RealOutput(
        sides=("left", "right"),
        sdk=sdk,
        port="/dev/ttyUSB0",
        command_timeout_ms=200,
        rate_hz=100.0,
    )
    try:
        manager = sdk.managers[-1]
        assert manager.discover_calls == [{"scan_all": True, "port": "/dev/ttyUSB0"}]
        assert [device.serial_number for device in manager.connect_all_calls[0]] == ["SN-left", "SN-right"]
        for side in ("left", "right"):
            session = hands[f"SN-{side}"].motion.sessions[-1]
            assert session.command_timeout_ms == 200
            assert not session.closed
            _wait(lambda session=session: len(session.sent) >= 1)
            np.testing.assert_allclose(session.sent[0], np.zeros(21))

        # Scene-order radians -> SDK logical order degrees, passed through unchanged.
        scene_target = np.full(21, np.radians(120.0))
        scene_target[0] = np.radians(-120.0)  # middle_MPR -> SDK J8
        output.send_hand_qpos("left", scene_target, SPEC.hand_joint_names("left"))
        left_session = hands["SN-left"].motion.sessions[-1]
        _wait(lambda: np.allclose(left_session.sent[-1][8], -120.0))
        assert left_session.sent[-1][8] == pytest.approx(-120.0)
        for index, value in enumerate(left_session.sent[-1]):
            if index != 8:
                assert value == pytest.approx(120.0)

        # The right hand keeps holding its own target.
        right_session = hands["SN-right"].motion.sessions[-1]
        np.testing.assert_allclose(right_session.sent[-1], np.zeros(21))

        # Unique scene values check the exact mode mapping on the wire.
        scene_unique = np.radians(np.linspace(-20.0, 20.0, 21))
        output.send_hand_qpos("left", scene_unique, SPEC.hand_joint_names("left"))
        expected = revo3_positions(scene_unique, SPEC.hand_joint_names("left"))
        _wait(lambda: left_session.sent[-1] == pytest.approx(expected))
    finally:
        output.close()
    for side in ("left", "right"):
        assert hands[f"SN-{side}"].motion.sessions[-1].closed
        assert hands[f"SN-{side}"].closed
    assert manager.closed
    output.close()  # idempotent


def test_revo3_output_selects_by_slave_id_when_side_is_missing() -> None:
    sdk, hands = _sdk_with_hands(device_sides=False)
    output = Revo3RealOutput(sides=("left", "right"), sdk=sdk)
    try:
        manager = sdk.managers[-1]
        assert [d.slave_id for d in manager.connect_all_calls[0]] == [
            DEFAULT_SLAVE_IDS["left"], DEFAULT_SLAVE_IDS["right"]
        ]
    finally:
        output.close()

    sdk2, _ = _sdk_with_hands(device_sides=False, slave_ids={"left": 5, "right": 6})
    output2 = Revo3RealOutput(
        sides=("left", "right"), sdk=sdk2, slave_ids={"left": 5, "right": 6}
    )
    try:
        assert [d.slave_id for d in sdk2.managers[-1].connect_all_calls[0]] == [5, 6]
    finally:
        output2.close()


def test_revo3_output_rejects_wrong_side_or_missing_device() -> None:
    device = FakeDevice(FakeHandSide.Right, 127, "SN-right")
    sdk = FakeSdk([device])
    with pytest.raises(Revo3Error, match="No Revo3 left hand"):
        Revo3RealOutput(sides=("left",), sdk=sdk)
    assert sdk.managers[-1].closed

    sdk_empty = FakeSdk([])
    with pytest.raises(Revo3Error, match="No Revo3 device"):
        Revo3RealOutput(sides=("left",), sdk=sdk_empty)
    assert sdk_empty.managers[-1].closed


def test_revo3_output_does_not_check_health_layout_or_config() -> None:
    class RaisingService:
        async def snapshot(self):
            raise AssertionError("defensive preflight should not be called")

    sdk, hands = _sdk_with_hands(sides=("left",), layout_count=16)
    hand = hands["SN-left"]
    hand.health = RaisingService()
    hand.config = RaisingService()
    hand.device_info.hand_side = FakeHandSide.Right  # reported side is not checked
    output = Revo3RealOutput(sides=("left",), sdk=sdk)
    try:
        session = hand.motion.sessions[-1]
        _wait(lambda: len(session.sent) >= 1)
        np.testing.assert_allclose(session.sent[0], np.zeros(21))
    finally:
        output.close()
    assert sdk.managers[-1].closed
    assert hand.closed


def test_revo3_output_validates_arguments() -> None:
    with pytest.raises(ValueError, match="sides"):
        Revo3RealOutput(sides=("middle",), sdk=FakeSdk())
    with pytest.raises(ValueError, match="rate_hz"):
        Revo3RealOutput(sides=("left",), sdk=FakeSdk(), rate_hz=0.0)
    with pytest.raises(ValueError, match="command_timeout_ms"):
        Revo3RealOutput(sides=("left",), sdk=FakeSdk(), rate_hz=50.0, command_timeout_ms=5)
