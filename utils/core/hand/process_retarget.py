"""Process-isolated AnyDex hand retargeting.

AnyDex's NLopt solver holds the Python GIL while solving.  Running it in a
background thread therefore still starves the arm control loop.  This module
runs the solver in a dedicated process and exchanges the latest landmarks and
joint angles through shared memory; the main process only does a tiny copy and
never calls NLopt.
"""

from __future__ import annotations

import multiprocessing
import sys
import time
from pathlib import Path

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_ANYDEX_ROOT = _PROJECT_ROOT / "third_party" / "AnyDexRetarget"
_HAND_JOINT_COUNT = 21


def _worker_main(
    config_path: str,
    side: str,
    overrides: dict | None,
    points,
    qpos,
    lock,
    point_seq,
    qpos_seq,
    stop,
) -> None:
    for root in (str(_PROJECT_ROOT), str(_ANYDEX_ROOT)):
        if root not in sys.path:
            sys.path.insert(0, root)
    from utils.core.hand.retarget import _build_anydex_retargeter

    retargeter = _build_anydex_retargeter(config_path, side, overrides)
    last_seq = 0
    while not stop.is_set():
        with lock:
            seq = int(point_seq.value)
            if seq == last_seq:
                pts = None
            else:
                last_seq = seq
                pts = np.asarray(list(points), dtype=np.float64).reshape(_HAND_JOINT_COUNT, 3)
        if pts is None:
            time.sleep(0.001)
            continue
        try:
            result = retargeter.retarget(pts)
        except Exception:
            continue
        if result is None:
            continue
        result = np.asarray(result, dtype=np.float64)
        if result.shape != (_HAND_JOINT_COUNT,) or not np.all(np.isfinite(result)):
            continue
        with lock:
            qpos[:] = result.tolist()
            qpos_seq.value += 1


class ProcessHandRetargeter:
    """Per-hand retargeter backed by a separate Python process."""

    def __init__(self, config_path, side: str = "right", overrides: dict | None = None):
        self.config_path = str(config_path)
        self.side = side.lower()
        self.overrides = overrides
        self._ctx = multiprocessing.get_context("spawn")
        self._points = self._ctx.Array("d", [0.0] * (_HAND_JOINT_COUNT * 3))
        self._qpos = self._ctx.Array("d", [0.0] * _HAND_JOINT_COUNT)
        self._lock = self._ctx.Lock()
        self._point_seq = self._ctx.Value("i", 0)
        self._qpos_seq = self._ctx.Value("i", 0)
        self._stop = self._ctx.Event()
        self._process = None
        self._closed = False

    @property
    def available(self) -> bool:
        return not self._closed

    def _start(self) -> None:
        if self._closed or (self._process is not None and self._process.is_alive()):
            return
        self._process = self._ctx.Process(
            target=_worker_main,
            args=(
                self.config_path,
                self.side,
                self.overrides,
                self._points,
                self._qpos,
                self._lock,
                self._point_seq,
                self._qpos_seq,
                self._stop,
            ),
            name=f"hand-retarget-{self.side}",
            daemon=True,
        )
        self._process.start()

    def retarget_mediapipe(self, mediapipe_pts) -> np.ndarray | None:
        if self._closed or mediapipe_pts is None:
            return None
        pts = np.asarray(mediapipe_pts, dtype=np.float64)
        if pts.shape != (_HAND_JOINT_COUNT, 3) or not np.all(np.isfinite(pts)):
            return None
        if np.allclose(pts, 0.0):
            return None
        self._start()
        with self._lock:
            self._points[:] = pts.reshape(-1).tolist()
            self._point_seq.value += 1
            has_result = int(self._qpos_seq.value) > 0
            latest = list(self._qpos) if has_result else None
        return None if latest is None else np.asarray(latest, dtype=np.float64)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        process, self._process = self._process, None
        if process is not None:
            process.join(timeout=2.0)
            if process.is_alive():
                process.terminate()
                process.join(timeout=1.0)
            try:
                process.close()
            except Exception:
                pass
