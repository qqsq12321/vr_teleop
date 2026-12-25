"""CVTE CARM D3 dual arms with the BrainCo Revo3 hand pair."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import mujoco

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_SCENE = ROOT_DIR / "example" / "scene_config" / "scene_cvte_carm_d3_revo3.xml"
ANYDEX_CONFIG_DIR = (
    ROOT_DIR / "third_party" / "AnyDexRetarget" / "example" / "config"
)

# Same startup pose as the gripper and Sharpa pairs: elbows bent 90 deg, so the
# forearms and palms point forward (+X). With the 180 deg mount clock that puts
# the palms down and the thumbs inboard on both sides. Joints 2/3/5/7 add a
# nullspace shoulder swivel that moves the elbows ~5 cm outboard while keeping
# the hands exactly where the straight home pose put them.
ARM_HOME_QPOS = {
    "left": (
        -0.0130645715,
        0.1478349685,
        -0.1780707079,
        -1.5665857677,
        0.1478297407,
        -0.0173959734,
        0.1755028007,
    ),
    "right": (
        -0.0130645715,
        -0.1478349685,
        0.1780707079,
        -1.5665857677,
        -0.1478297407,
        -0.0173959734,
        -0.1755028007,
    ),
}
# Flange-frame vector from the arm flange to the Revo3 hand base: the D3 tool
# plate seating offset (3.19 mm) from the Sharpa reference assembly, along the
# flange +Z. No Revo3-specific adapter was supplied, so the hand base sits
# directly on the tool plate.
HAND_MOUNT_OFFSET = (0.0, 0.0, 0.00319)
# Clock the hand about the flange approach axis: the Revo3 base frame has the
# palm normal on +X and fingers on +Z (same convention as the Sharpa palm
# frame), so 180 deg about Z turns the palm down without changing the offset.
HAND_MOUNT_YAW = math.pi


@dataclass(frozen=True)
class CVTECArmD3Revo3Spec:
    """Fixed CVTE CARM D3 dual arm + BrainCo Revo3 hand specification.

    On hardware, ``example/teleop_cvte_real.py --hand revo3`` drives the arms
    through the vendor ``carm`` SDK and the hands through ``bc-revo3-sdk``.
    """

    scene_path: Path = DEFAULT_SCENE
    hand_type: str = "revo3_hand"
    retarget_hand_type: str = "revo3_hand"
    base_body_name: str = "base_link"
    arm_asset_dir: Path = ROOT_DIR / "assets" / "arm_body" / "cvte_carm_d3_revo3"
    hand_asset_dir: Path = ROOT_DIR / "assets" / "dex_hand" / "revo3_hand"
    arm_joint_count: int = 7
    torso_joint_names: tuple[str, ...] = ()
    head_joint_names: tuple[str, ...] = ()
    torso_home_qpos: tuple[float, ...] = ()
    head_home_qpos: tuple[float, ...] = ()
    # Scene declaration order of the hand joints, matching the combined URDF
    # (middle, thumb, index, ring, little; MPR = finger abduction). The joint
    # name is ``{side}_{suffix}_joint``.
    hand_joint_suffixes: tuple[str, ...] = (
        "middle_MPR",
        "middle_MCP",
        "middle_PIP",
        "middle_DIP",
        "thumb_CMP",
        "thumb_CMR",
        "thumb_MCP",
        "thumb_PIP",
        "thumb_DIP",
        "index_MPR",
        "index_MCP",
        "index_PIP",
        "index_DIP",
        "ring_MPR",
        "ring_MCP",
        "ring_PIP",
        "ring_DIP",
        "little_MPR",
        "little_MCP",
        "little_PIP",
        "little_DIP",
    )
    # AnyDex/Pinocchio orders Revo3 joints alphabetically by finger
    # (index, little, middle, ring, thumb). Reorder the retarget output to the
    # scene joint order above.
    hand_qpos_mapping: tuple[int, ...] = (
        8, 9, 10, 11,
        16, 17, 18, 19, 20,
        0, 1, 2, 3,
        12, 13, 14, 15,
        4, 5, 6, 7,
    )
    # Output EMA alpha shared with AnyDex teleop_real; mirror the single
    # right-hand mediapipe_rotation from the shared YAML for the left hand.
    hand_lp_alpha: float = 0.4

    def arm_joint_names(self, side: str) -> tuple[str, ...]:
        return tuple(f"{side}_arm_joint{i}" for i in range(1, self.arm_joint_count + 1))

    def hand_joint_names(self, side: str) -> tuple[str, ...]:
        return tuple(f"{side}_{suffix}_joint" for suffix in self.hand_joint_suffixes)

    def ee_body_name(self, side: str) -> str:
        # The Revo3 base frame at the wrist mount: a VR wrist twist rotates the
        # palm about the hand base instead of the far-away flange.
        return f"{side}_hand_base_link"

    def flange_body_name(self, side: str) -> str:
        return f"{side}_arm_flange_link"

    def ee_flange_offset(self, side: str) -> np.ndarray:
        """Flange-frame vector from ``flange_body_name`` to ``ee_body_name``."""
        del side
        return np.asarray(HAND_MOUNT_OFFSET, dtype=np.float64)

    def arm_home_qpos(self, side: str) -> np.ndarray:
        return np.asarray(ARM_HOME_QPOS[side], dtype=np.float64)

    def hand_config_path(
        self, input_source: str, side: str = "right", optimizer: str = "vector"
    ) -> Path:
        del side
        source = input_source if input_source in {"quest3", "avp", "pico4"} else "quest3"
        return ANYDEX_CONFIG_DIR / optimizer / source / f"{source}_{self.retarget_hand_type}.yaml"

    def hand_retarget_overrides(
        self, input_source: str, side: str = "right", optimizer: str = "vector"
    ) -> dict:
        """Retarget config fixes on top of the shared AnyDex Revo3 YAML."""
        import yaml

        config = yaml.safe_load(
            self.hand_config_path(input_source, side, optimizer).read_text(encoding="utf-8")
        ) or {}
        rotation = config.get("retarget", {}).get("mediapipe_rotation", {}) or {}
        if isinstance(rotation, dict) and ({"left", "right", "default"} & set(rotation)):
            # Side-aware YAML sections (used directly by AnyDex tools such as
            # debug_skeleton): resolve for this side before returning.
            resolved = {
                key: value
                for key, value in rotation.items()
                if key not in {"left", "right", "default"}
            }
            resolved.update(rotation.get("default", {}) or {})
            resolved.update(rotation.get(side, {}) or {})
            rotation = resolved
        else:
            rotation = dict(rotation)
            if side == "left":
                rotation["x"] = -float(rotation.get("x", 0.0))
                rotation["z"] = -float(rotation.get("z", 0.0))
        return {"lp_alpha": self.hand_lp_alpha, "mediapipe_rotation": rotation}

    def apply_head_torso(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        set_joint_fn,
        torso_joints: dict,
        yaw: float,
        pitch: float,
        t: float,
    ) -> None:
        del model, data, set_joint_fn, torso_joints, yaw, pitch, t
