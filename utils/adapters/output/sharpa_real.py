"""Sharpa Wave real-hand output backend (official Python SDK).

Ported from AnyDexRetarget's ``example/output/real/drivers_sharpa.py``: the
SDK lives at ``/opt/sharpa-wave-sdk`` and exposes 22 joint angles in radians
in the order below. The CVTE+Sharpa scene names two of those joints
differently (``thumb_IP``, ``pinky_CMC``), so targets are mapped by name.
"""

from __future__ import annotations

import ctypes
import sys
import time
from pathlib import Path

import numpy as np

SDK_ROOT = Path("/opt/sharpa-wave-sdk")

# Order defined by Sharpa SDK 5.1.0 sample/python/sharpa_wave_example.py
# (22 angles in radians).
WAVE_JOINT_NAMES = (
    "thumb_CMC_FE", "thumb_CMC_AA", "thumb_MCP_FE", "thumb_MCP_AA", "thumb_DIP",
    "index_MCP_FE", "index_MCP_AA", "index_PIP", "index_DIP",
    "middle_MCP_FE", "middle_MCP_AA", "middle_PIP", "middle_DIP",
    "ring_MCP_FE", "ring_MCP_AA", "ring_PIP", "ring_DIP",
    "pinky_CMC_FE", "pinky_MCP_FE", "pinky_MCP_AA", "pinky_PIP", "pinky_DIP",
)

# Scene URDF joint name -> SDK joint name (everything else matches).
SCENE_ALIASES = {"thumb_IP": "thumb_DIP", "pinky_CMC": "pinky_CMC_FE"}


def sdk_positions(qpos: np.ndarray, joint_names: list[str] | tuple[str, ...]) -> list[float]:
    """Map retarget joint values into Sharpa's documented 22-joint SDK order."""
    values = np.asarray(qpos, dtype=np.float64)
    by_name = {}
    for name, value in zip(joint_names, values):
        short = name.removeprefix("right_").removeprefix("left_")
        by_name[SCENE_ALIASES.get(short, short)] = float(value)
    return [by_name[name] for name in WAVE_JOINT_NAMES]


def _load_sdk():
    python_dir = SDK_ROOT / "python"
    if str(python_dir) not in sys.path:
        sys.path.insert(0, str(python_dir))
    ctypes.CDLL(str(SDK_ROOT / "lib" / "libsharpa-wave-sdk.so"), mode=ctypes.RTLD_GLOBAL)
    from sharpa import ControlMode, ControlSource, HandSide, SharpaWaveManager

    return ControlMode, ControlSource, HandSide, SharpaWaveManager


class SharpaWaveRealOutput:
    """Drive one Sharpa Wave hand directly through the official Python SDK."""

    def __init__(
        self,
        side: str,
        *,
        speed_coeff: float = 0.5,
        current_coeff: float = 0.6,
        discovery_timeout_s: float = 10.0,
    ):
        ControlMode, ControlSource, HandSide, SharpaWaveManager = _load_sdk()
        manager = SharpaWaveManager.get_instance()
        hand_side = HandSide.LEFT if side == "left" else HandSide.RIGHT
        # Discovery reports the two hands seconds apart, so wait for this one:
        # connecting while only the other hand is known fails outright.
        deadline = time.monotonic() + discovery_timeout_s
        while not any(device.hand_side == hand_side for device in manager.get_all_devices()):
            if time.monotonic() > deadline:
                raise RuntimeError(
                    f"Sharpa {side} hand was not discovered within {discovery_timeout_s:.0f}s "
                    "(check its network cable and address)"
                )
            time.sleep(0.2)
        self._manager = manager
        self._hand = manager.connect(hand_side, True)
        self._check(self._hand.set_control_mode(ControlMode.POSITION))
        self._check(self._hand.set_speed_coeff(speed_coeff))
        self._check(self._hand.set_current_coeff(current_coeff))
        self._check(self._hand.set_control_source(ControlSource.SDK))
        self._check(self._hand.set_enable_state(True))
        if not self._hand.start():
            raise RuntimeError(f"Sharpa {side} hand failed to start")

    @staticmethod
    def _check(error) -> None:
        if getattr(error, "code", 0) != 0:
            raise RuntimeError(getattr(error, "message", str(error)))

    def send_hand_qpos(self, qpos: np.ndarray, joint_names: list[str] | tuple[str, ...]) -> None:
        self._check(self._hand.set_joint_position(sdk_positions(qpos, joint_names), True))

    def close(self) -> None:
        hand, self._hand = self._hand, None
        if hand is None:
            return
        hand.set_enable_state(False)
        hand.stop()
        hand.destroy()
        self._manager.disconnect_all()
