"""BrainCo Revo3 real-hand output backend (official ``bc-revo3-sdk`` 2.x).

Scene hand joints (combined URDF order, radians) are mapped by name onto the
SDK's 21 logical joints J0..J20 in degrees. One SDK ``Manager`` owns the
connection(s); every selected hand streams its latest target through a
``ServoSession`` from a background asyncio task while the arm loop keeps
running synchronously.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from concurrent.futures import TimeoutError as FutureTimeoutError
from typing import Any

import numpy as np

LOG = logging.getLogger(__name__)
SIDES = ("left", "right")
REVO3_JOINT_COUNT = 21
DEFAULT_SLAVE_IDS = {"left": 126, "right": 127}

# Scene joint suffix (after the side prefix and before "_joint") -> SDK logical
# joint index. SDK order: Pinky J0-3, Ring J4-7, Middle J8-11, Index J12-15,
# Thumb J16-20, each finger [Abd, MCP, PIP, DIP]. The Revo3 URDF thumb chain
# names are shifted against anatomy (see assets/dex_hand/revo3_hand/SOURCE.md):
# URDF MCP is the CMC flexion, PIP the anatomical MCP, DIP the IP joint, while
# CMP/CMR are CMC abduction and rotation.
_SCENE_JOINT_TO_SDK_INDEX = {
    "little_MPR": 0,
    "little_MCP": 1,
    "little_PIP": 2,
    "little_DIP": 3,
    "ring_MPR": 4,
    "ring_MCP": 5,
    "ring_PIP": 6,
    "ring_DIP": 7,
    "middle_MPR": 8,
    "middle_MCP": 9,
    "middle_PIP": 10,
    "middle_DIP": 11,
    "index_MPR": 12,
    "index_MCP": 13,
    "index_PIP": 14,
    "index_DIP": 15,
    "thumb_MCP": 16,
    "thumb_PIP": 17,
    "thumb_DIP": 18,
    "thumb_CMP": 19,
    "thumb_CMR": 20,
}


class Revo3Error(RuntimeError):
    pass


def _load_sdk():
    try:
        from bc_revo3_sdk import main_mod as sdk
    except ImportError as exc:
        raise Revo3Error(
            "bc-revo3-sdk is not installed; run: pip install bc-revo3-sdk==2.2.1"
        ) from exc
    return sdk


def _scene_joint_suffix(name: str) -> str:
    text = str(name)
    for prefix in ("left_", "right_"):
        if text.startswith(prefix):
            text = text[len(prefix):]
            break
    if text.endswith("_joint"):
        text = text[: -len("_joint")]
    return text


def revo3_positions(qpos, joint_names) -> list[float]:
    """Map scene-order Revo3 joint angles (rad) into SDK logical order (deg)."""
    values = np.asarray(qpos, dtype=np.float64)
    names = tuple(str(name) for name in joint_names)
    if len(names) != REVO3_JOINT_COUNT or values.shape != (REVO3_JOINT_COUNT,):
        raise Revo3Error(
            f"Expected {REVO3_JOINT_COUNT} joint values and names, "
            f"got shape {values.shape} and {len(names)} names"
        )
    if not np.all(np.isfinite(values)):
        raise Revo3Error("Revo3 hand target contains non-finite values")
    targets: list[float | None] = [None] * REVO3_JOINT_COUNT
    for name, value in zip(names, values):
        suffix = _scene_joint_suffix(name)
        index = _SCENE_JOINT_TO_SDK_INDEX.get(suffix)
        if index is None:
            raise Revo3Error(f"Unknown Revo3 scene joint {name!r}")
        if targets[index] is not None:
            raise Revo3Error(f"Duplicate Revo3 scene joint for SDK J{index}: {name!r}")
        targets[index] = float(np.degrees(value))
    missing = [index for index, value in enumerate(targets) if value is None]
    if missing:
        raise Revo3Error(f"Missing Revo3 scene joints for SDK indices {missing}")
    return [float(value) for value in targets]


def _enum_side(value) -> str | None:
    if value is None:
        return None
    name = getattr(value, "name", None)
    if name is None:
        name = str(value).rsplit(".", 1)[-1]
    return str(name).strip().lower()


class Revo3RealOutput:
    """Drive one or both Revo3 hands through a shared SDK ``Manager``."""

    def __init__(
        self,
        *,
        sides=SIDES,
        sdk: Any | None = None,
        port: str | None = None,
        slave_ids: dict[str, int | None] | None = None,
        command_timeout_ms: int = 200,
        rate_hz: float = 50.0,
    ):
        selected = tuple(dict.fromkeys(str(side).lower() for side in sides))
        if not selected or any(side not in SIDES for side in selected):
            raise ValueError(f"Revo3 sides must be left/right, got {selected}")
        if not np.isfinite(rate_hz) or rate_hz <= 0:
            raise ValueError("rate_hz must be finite and positive")
        if (
            isinstance(command_timeout_ms, bool)
            or not isinstance(command_timeout_ms, int)
            or command_timeout_ms <= 0
        ):
            raise ValueError("command_timeout_ms must be a positive integer")
        min_timeout_ms = int(np.ceil(1000.0 / float(rate_hz)))
        if command_timeout_ms < min_timeout_ms:
            raise ValueError(
                f"command_timeout_ms={command_timeout_ms} must be at least "
                f"{min_timeout_ms} for rate_hz={rate_hz:g}"
            )

        explicit_ids: dict[str, int] = {}
        for side, value in (slave_ids or {}).items():
            side = str(side).lower()
            if side not in SIDES:
                raise ValueError(f"Revo3 slave_ids keys must be left/right, got {side!r}")
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 247:
                raise ValueError(f"Invalid Revo3 {side} slave ID: {value!r}")
            explicit_ids[side] = value

        self.sides = selected
        self._sdk = sdk if sdk is not None else _load_sdk()
        self.port = str(port) if port is not None else None
        self._slave_ids = explicit_ids
        self.command_timeout_ms = int(command_timeout_ms)
        self.rate_hz = float(rate_hz)
        self._period = 1.0 / self.rate_hz

        self._lock = threading.Lock()
        self._targets: dict[str, list[float]] = {}
        self._manager = None
        self._hands: dict[str, Any] = {}
        self._sessions: dict[str, Any] = {}
        self._stream_task = None
        self._closed = False
        self._stop = threading.Event()

        self._loop = asyncio.new_event_loop()
        self._loop_started = threading.Event()
        self._thread = threading.Thread(
            target=self._run_loop, name=f"revo3-{'-'.join(selected)}", daemon=True
        )
        self._thread.start()
        if not self._loop_started.wait(timeout=5.0):
            self._shutdown_loop()
            raise Revo3Error("Revo3 event loop did not start")
        try:
            self._call(self._async_connect(), timeout=30.0)
        except Exception as exc:
            self._shutdown_loop()
            if isinstance(exc, Revo3Error):
                raise
            raise Revo3Error(f"Revo3 hand setup failed: {exc}") from exc

    def send_hand_qpos(self, side: str, qpos, joint_names) -> None:
        side = str(side).lower()
        if side not in self.sides:
            raise Revo3Error(f"Revo3 {side} hand is not selected")
        if self._closed:
            raise Revo3Error("Revo3 hands are closed")
        degrees = revo3_positions(qpos, joint_names)
        with self._lock:
            self._targets[side] = degrees

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        try:
            self._call(self._close_async_resources(), timeout=10.0)
        except Exception as exc:
            LOG.warning("Failed to close Revo3 hands cleanly: %s", exc)
        finally:
            self._shutdown_loop()

    # -- event loop thread --------------------------------------------------

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.call_soon(self._loop_started.set)
        self._loop.run_forever()

    def _shutdown_loop(self) -> None:
        if self._loop.is_running():
            try:
                self._loop.call_soon_threadsafe(self._loop.stop)
            except RuntimeError:
                pass
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=5.0)
        if not self._loop.is_closed():
            try:
                self._loop.close()
            except Exception:
                pass

    def _call(self, coro, *, timeout: float = 30.0):
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        try:
            return future.result(timeout=timeout)
        except FutureTimeoutError:
            future.cancel()
            raise Revo3Error("Revo3 SDK operation timed out") from None

    # -- connection and streaming ------------------------------------------

    def _select_devices(self, devices) -> dict[str, Any]:
        remaining = list(devices)
        selected: dict[str, Any] = {}
        for side in self.sides:
            explicit = self._slave_ids.get(side)
            if explicit is not None:
                candidates = [
                    device for device in remaining
                    if int(getattr(device, "slave_id", -1)) == explicit
                ]
            else:
                candidates = [
                    device for device in remaining
                    if _enum_side(getattr(device, "hand_side", None)) == side
                ]
                if not candidates:
                    candidates = [
                        device for device in remaining
                        if _enum_side(getattr(device, "hand_side", None)) is None
                        and int(getattr(device, "slave_id", -1)) == DEFAULT_SLAVE_IDS[side]
                    ]
                if not candidates and len(devices) == 1 and len(self.sides) == 1:
                    device_side = _enum_side(getattr(devices[0], "hand_side", None))
                    if device_side in (None, side):
                        candidates = list(remaining)
            if not candidates:
                found = ", ".join(
                    f"side={_enum_side(getattr(device, 'hand_side', None))} "
                    f"slave_id={getattr(device, 'slave_id', '?')} "
                    f"port={getattr(device, 'port_name', '?')}"
                    for device in devices
                ) or "none"
                raise Revo3Error(
                    f"No Revo3 {side} hand found (detected: {found}); check the adapter "
                    f"or pass --revo3-{side}-id"
                )
            if len(candidates) > 1:
                raise Revo3Error(
                    f"Multiple Revo3 candidates for {side}: slave_ids="
                    f"{[getattr(device, 'slave_id', None) for device in candidates]}; "
                    f"pass --revo3-{side}-id"
                )
            selected[side] = candidates[0]
            remaining.remove(candidates[0])
        return selected

    async def _async_connect(self) -> None:
        sdk = self._sdk
        manager = sdk.Manager()
        self._manager = manager
        try:
            if self.port is None:
                devices = await manager.discover(scan_all=True)
            else:
                devices = await manager.discover(scan_all=True, port=self.port)
            if not devices:
                raise Revo3Error(
                    "No Revo3 device detected; check the USB/CANFD adapter and serial permissions"
                )
            selected = self._select_devices(devices)
            hands = await manager.connect_all(list(selected.values()))
            if len(hands) != len(selected):
                raise Revo3Error(
                    f"Manager returned {len(hands)} Revo3 hands for {len(selected)} selected devices"
                )
            self._hands = dict(zip(selected, hands))

            for side, hand in self._hands.items():
                state = await hand.state.snapshot()
                positions = np.asarray(getattr(state, "positions_deg", []), dtype=np.float64)
                self._targets[side] = [float(value) for value in positions]

            for side, hand in self._hands.items():
                session = hand.motion.open_servo(command_timeout_ms=self.command_timeout_ms)
                self._sessions[side] = session
                info = getattr(hand, "device_info", None)
                LOG.info(
                    "Revo3 %s hand connected (SN=%s, slave_id=%s)",
                    side,
                    getattr(info, "serial_number", "?"),
                    getattr(hand, "slave_id", "?"),
                )
            self._stream_task = asyncio.create_task(self._stream_loop())
        except BaseException:
            await self._close_async_resources()
            raise

    async def _stream_loop(self) -> None:
        next_tick = time.monotonic()
        try:
            while not self._stop.is_set():
                for side in self.sides:
                    session = self._sessions.get(side)
                    if session is None:
                        continue
                    with self._lock:
                        target = list(self._targets[side])
                    await session.send_position(target)
                next_tick += self._period
                delay = next_tick - time.monotonic()
                if delay > 0:
                    await asyncio.sleep(delay)
                else:
                    next_tick = time.monotonic()  # Skip missed ticks; never queue a burst.
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            LOG.error("Revo3 hand streaming failed: %s", exc)

    async def _close_async_resources(self) -> None:
        task, self._stream_task = self._stream_task, None
        if task is not None:
            self._stop.set()
            try:
                await asyncio.wait_for(task, timeout=2.0)
            except BaseException:
                if not task.done():
                    task.cancel()
                    try:
                        await task
                    except BaseException:
                        pass
        for side, session in list(self._sessions.items()):
            try:
                session.close()
            except Exception as exc:
                LOG.warning("Failed to close Revo3 %s servo session: %s", side, exc)
        self._sessions.clear()
        for side, hand in list(self._hands.items()):
            try:
                await hand.close()
            except Exception as exc:
                LOG.warning("Failed to close Revo3 %s hand: %s", side, exc)
        self._hands.clear()
        manager, self._manager = self._manager, None
        if manager is not None:
            try:
                await manager.close()
            except Exception as exc:
                LOG.warning("Failed to close Revo3 manager: %s", exc)
