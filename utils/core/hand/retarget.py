"""Hand retargeting: VR landmarks -> linker_l20 dexterous hand joint angles."""

from __future__ import annotations

from pathlib import Path

import numpy as np

# Unity LH (x right, y up, z forward) -> RH (x front, y left, z up)
_UNITY_TO_RH = np.array(
    [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    dtype=float,
)

_ANYDEX_CONFIG_DIR = Path(__file__).resolve().parents[3] / "third_party" / "AnyDexRetarget" / "example" / "config" / "adaptive"


def _anydex_hand_config_path(input_source: str, hand_type: str, side: str = "right") -> Path:
    source = input_source if input_source in {"quest3", "avp", "pico4"} else "quest3"
    return _ANYDEX_CONFIG_DIR / source / f"{source}_{hand_type}.yaml"


def _anydex_linker_l20_config_path(input_source: str, side: str = "right") -> Path:
    return _anydex_hand_config_path(input_source, "linker_l20", side=side)


def landmarks_to_mediapipe(raw_landmarks: list[float]) -> np.ndarray:
    """Convert 63 raw floats (Unity LH) to (21, 3) array in RH frame."""
    arr = np.array(raw_landmarks, dtype=np.float64).reshape(21, 3)
    return (_UNITY_TO_RH @ arr.T).T


def default_pico4_config_path(side: str = "right") -> Path:
    """Return default Pico4 linker_l20 retarget config."""
    return _anydex_linker_l20_config_path("pico4", side=side)


def default_linker_l20_config_path(input_source: str = "quest3", side: str = "right") -> Path:
    """Return default linker_l20 retarget config for a given input source."""
    return _anydex_linker_l20_config_path(input_source, side=side)


def default_inspire_hand_config_path(input_source: str = "quest3", side: str = "right") -> Path:
    """Return default inspire_hand retarget config for a given input source."""
    return _anydex_hand_config_path(input_source, "inspire_hand", side=side)


def _build_anydex_retargeter(config_path: str | Path, side: str, overrides: dict | None = None):
    from anydexretarget import Retargeter

    config_path = Path(config_path)
    if overrides:
        import yaml

        config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        config.setdefault("retarget", {}).update(overrides)
        return Retargeter(config, side)
    return Retargeter.from_yaml(str(config_path), side)


class HandRetargeter:
    """Wraps AnyDexRetarget: VR landmarks -> dexterous hand joint angles."""

    def __init__(
        self,
        config_path: str | Path | None = None,
        side: str = "right",
        overrides: dict | None = None,
        *,
        use_process: bool = False,
    ):
        if config_path is None:
            config_path = default_linker_l20_config_path("quest3", side=side)
        config_path = Path(config_path)
        self._process_retargeter = None
        self._retargeter = None
        if not config_path.exists():
            print(f"Warning: hand config not found at {config_path}")
            print("Hand retargeting will be disabled. Use --hand-config to specify.")
            return
        if use_process:
            from utils.core.hand.process_retarget import ProcessHandRetargeter

            self._process_retargeter = ProcessHandRetargeter(config_path, side, overrides)
            print(f"Retargeter loaded from {config_path} (process)")
            return
        self._retargeter = _build_anydex_retargeter(config_path, side, overrides)
        print(f"Retargeter loaded from {config_path}")

    @property
    def available(self) -> bool:
        return self._retargeter is not None or self._process_retargeter is not None

    @property
    def joint_names(self) -> tuple[str, ...]:
        """Return the AnyDex output joint order used by a real-hand backend."""
        if self._retargeter is None:
            return ()
        return tuple(str(name) for name in self._retargeter.optimizer.robot.dof_joint_names)

    def retarget(self, raw_landmarks: list[float]) -> np.ndarray | None:
        """63 floats (Unity LH) -> joint angles, or None if invalid."""
        if not self.available:
            return None
        mediapipe_pts = landmarks_to_mediapipe(raw_landmarks)
        return self.retarget_mediapipe(mediapipe_pts)

    def retarget_mediapipe(self, mediapipe_pts: np.ndarray) -> np.ndarray | None:
        """(21, 3) MediaPipe landmarks -> joint angles, or None if invalid."""
        if self._process_retargeter is not None:
            return self._process_retargeter.retarget_mediapipe(mediapipe_pts)
        if self._retargeter is None:
            return None
        if np.allclose(mediapipe_pts, 0):
            return None
        return self._retargeter.retarget(mediapipe_pts)

    def close(self) -> None:
        if self._process_retargeter is not None:
            self._process_retargeter.close()
            self._process_retargeter = None
