"""CVTE CARM D3 dual arms with the fixed Sharpa Wave hand pair."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import mujoco

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_SCENE = ROOT_DIR / "example" / "scene_config" / "scene_cvte_carm_d3_sharpa.xml"
ANYDEX_CONFIG_DIR = (
    ROOT_DIR / "third_party" / "AnyDexRetarget" / "example" / "config"
)

# Same startup pose as the gripper pair: elbows bent 90 deg, so the forearms,
# the adapters and the palms all point forward (+X). With the 180 deg adapter
# clock that puts the palms down and the thumbs inboard on both sides.
ARM_HOME_QPOS = (0.0, 0.0, 0.0, -1.5707963267948966, 0.0, 0.0, 0.0)
# Flange-frame vector from the arm flange to the hand wrist: tool plate 3.19 mm
# + adapter 14 mm + Sharpa B flange 0.5 mm, all along the flange +Z.
HAND_WRIST_OFFSET = (0.0, 0.0, 0.01769)


@dataclass(frozen=True)
class CVTECArmD3SharpaSpec:
    """Fixed CVTE CARM D3 dual arm + Sharpa Wave hand simulation specification.

    On hardware, ``example/teleop_cvte_real.py --hand sharpa`` drives the arms
    through the vendor ``carm`` SDK and the hands through the Sharpa Wave SDK.
    """

    scene_path: Path = DEFAULT_SCENE
    hand_type: str = "sharpa_wave"
    retarget_hand_type: str = "sharpa_hand"
    base_body_name: str = "base_link"
    arm_asset_dir: Path = ROOT_DIR / "assets" / "arm_body" / "cvte_carm_d3_sharpa"
    hand_asset_dir: Path = ROOT_DIR / "assets" / "arm_body" / "cvte_carm_d3_sharpa" / "meshes"
    arm_joint_count: int = 7
    torso_joint_names: tuple[str, ...] = ()
    head_joint_names: tuple[str, ...] = ()
    torso_home_qpos: tuple[float, ...] = ()
    head_home_qpos: tuple[float, ...] = ()
    # Scene declaration order of the hand joints (thumb, index, middle, ring,
    # pinky). The same suffixes exist with a left_/right_ prefix.
    hand_joint_suffixes: tuple[str, ...] = (
        "thumb_CMC_FE",
        "thumb_CMC_AA",
        "thumb_MCP_FE",
        "thumb_MCP_AA",
        "thumb_IP",
        "index_MCP_FE",
        "index_MCP_AA",
        "index_PIP",
        "index_DIP",
        "middle_MCP_FE",
        "middle_MCP_AA",
        "middle_PIP",
        "middle_DIP",
        "ring_MCP_FE",
        "ring_MCP_AA",
        "ring_PIP",
        "ring_DIP",
        "pinky_CMC",
        "pinky_MCP_FE",
        "pinky_MCP_AA",
        "pinky_PIP",
        "pinky_DIP",
    )
    # AnyDex sharpa_hand output order is index, middle, pinky, ring, thumb
    # (4+4+5+4+5). Reorder it to the joint order above.
    hand_qpos_mapping: tuple[int, ...] = (
        17, 18, 19, 20, 21,
        0, 1, 2, 3,
        4, 5, 6, 7,
        13, 14, 15, 16,
        8, 9, 10, 11, 12,
    )
    # Factory controller address (manual 3.2); the PC must sit on 10.42.0.x.
    real_ip: str = "10.42.0.101"
    # The upstream Sharpa retarget YAMLs leave ``lp_alpha`` unset (AnyDex falls
    # back to 0.2, which visibly lags behind the arm) and hold a single
    # right-hand ``mediapipe_rotation`` that the retargeter also applies to the
    # left hand, where the x/z sign has to be mirrored. Match the 0.8 EMA the
    # arm tracker uses and mirror the rotation per side.
    hand_lp_alpha: float = 0.8

    def arm_joint_names(self, side: str) -> tuple[str, ...]:
        return tuple(f"{side}_arm_joint{i}" for i in range(1, self.arm_joint_count + 1))

    def hand_joint_names(self, side: str) -> tuple[str, ...]:
        return tuple(f"{side}_{suffix}" for suffix in self.hand_joint_suffixes)

    def ee_body_name(self, side: str) -> str:
        # The hand's own wrist: the point the VR wrist pose is mapped onto, so
        # a twist rotates the palm instead of swinging it around the far flange.
        return f"{side}_hand_wrist"

    def flange_body_name(self, side: str) -> str:
        return f"{side}_arm_flange_link"

    def ee_flange_offset(self, side: str) -> np.ndarray:
        """Flange-frame vector from ``flange_body_name`` to ``ee_body_name``."""
        del side
        return np.asarray(HAND_WRIST_OFFSET, dtype=np.float64)

    def arm_home_qpos(self, side: str) -> np.ndarray:
        del side
        return np.asarray(ARM_HOME_QPOS, dtype=np.float64)

    def hand_config_path(
        self, input_source: str, side: str = "right", optimizer: str = "adaptive"
    ) -> Path:
        del side
        source = input_source if input_source in {"quest3", "avp", "pico4"} else "quest3"
        return ANYDEX_CONFIG_DIR / optimizer / source / f"{source}_{self.retarget_hand_type}.yaml"

    def hand_retarget_overrides(
        self, input_source: str, side: str = "right", optimizer: str = "adaptive"
    ) -> dict:
        """Retarget config fixes on top of the shared AnyDex Sharpa YAML."""
        import yaml

        config = yaml.safe_load(
            self.hand_config_path(input_source, side, optimizer).read_text(encoding="utf-8")
        ) or {}
        rotation = config.get("retarget", {}).get("mediapipe_rotation", {}) or {}
        rotation = dict(rotation)
        if side == "left" and not ({"left", "right", "default"} & set(rotation)):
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
