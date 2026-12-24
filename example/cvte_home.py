#!/usr/bin/env python3
"""Move the real CVTE CARM D3 arm(s) smoothly to a fixed pose and exit.

Poses (--pose):
  home   forearms-forward startup pose (default)
  raise  J1 = -90 deg, J4 = 0: arm straight and horizontal, pointing forward

Streams joint targets through ``track_*_joint`` (the controller rejects the
SDK's timed TASK_PVT move), then holds until the measured joints arrive.

The D3 joints have NO brakes: the servos stay enabled on exit so the arms hold.
Keep the hardware E-stop in reach.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mujoco
import numpy as np

from utils.adapters.output.cvte_real import SIDES, CVTEError, CVTERealOutput
from utils.robots.cvte_carm_d3 import CVTECArmD3Spec

SPEC = CVTECArmD3Spec()
HOME_TOLERANCE_RAD = 0.005  # 0.29 deg: joints settle close to the exact target
HOME_SETTLE_TIMEOUT_S = 5.0


def pose_target(side: str, pose: str):
    q = np.array(SPEC.arm_home_qpos(side), dtype=np.float64)
    if pose == "raise":
        q[0] = np.radians(-90.0)  # Upper arm horizontal, forward.
        q[3] = 0.0                # Forearm in line with the upper arm (horizontal).
    return q


def ramp_to_pose(output, sides, pose: str, duration_s: float, period_s: float) -> float:
    """Smoothstep every selected arm from its measured pose to the target pose."""
    start = {side: output.read_arm_positions(side) for side in sides}
    target = {side: pose_target(side, pose) for side in sides}
    t0 = time.monotonic()
    settle_deadline = None
    while True:
        tick = time.monotonic()
        u = min(1.0, (tick - t0) / duration_s)
        blend = u * u * (3.0 - 2.0 * u)
        for side in sides:
            output.send_joints(side, start[side] + (target[side] - start[side]) * blend)
            output.check_tracking(side)
        if output.fault:
            raise CVTEError(output.fault)
        if u >= 1.0:
            error = max(float(np.max(np.abs(output.read_arm_positions(s) - target[s]))) for s in sides)
            if error <= HOME_TOLERANCE_RAD:
                return error
            settle_deadline = settle_deadline or tick + HOME_SETTLE_TIMEOUT_S
            if tick > settle_deadline:
                raise CVTEError(f"Arms still {np.degrees(error):.1f} deg from the target pose; stopping")
        remaining = period_s - (time.monotonic() - tick)
        if remaining > 0:
            time.sleep(remaining)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ip", default=SPEC.real_ip, help="D3 controller address")
    parser.add_argument("--arm", choices=("left", "right", "both"), default="both")
    parser.add_argument("--pose", choices=("home", "raise"), default="home",
                        help="home: startup pose; raise: J1 = -90, J4 = 0 (arm straight, horizontal forward)")
    parser.add_argument("--duration", type=float, default=3.0, help="Seconds for the move")
    parser.add_argument("--publish-hz", type=float, default=50.0)
    args = parser.parse_args(argv)
    if not np.isfinite(args.duration) or args.duration <= 0:
        parser.error("--duration must be positive")
    if not np.isfinite(args.publish_hz) or args.publish_hz <= 0:
        parser.error("--publish-hz must be positive")

    sides = SIDES if args.arm == "both" else (args.arm,)
    output = CVTERealOutput(args.ip, sides=sides)
    try:
        print(f"Connecting to the D3 controller at {args.ip} ...", flush=True)
        output.connect()
        if not output.wait_for_feedback():
            print("ERROR: no joint feedback from the arms. Check the network and the web UI "
                  f"(http://{args.ip}).")
            return 1
        model = mujoco.MjModel.from_xml_path(str(SPEC.scene_path))
        output.load_limits_from_model(model, {side: SPEC.arm_joint_names(side) for side in SIDES})
        problems = output.check_startup_state()
        for problem in problems:
            print(f"ERROR: {problem}")
        if problems:
            print("Refusing to move. Use the web UI (复位) and re-run.")
            return 1

        # The SDK's set_ready() reads its cached state, which lags the connect by a
        # moment; wait for both arms to report their real state before enabling.
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if all(
                (st := output.status(side)).get("servo") == 1
                and st.get("fsm_state") == "POSITION" and st.get("state") != -1
                for side in sides
            ):
                break
            time.sleep(0.05)

        print("Enabling motion (clear errors, servo on, POSITION mode) ...", flush=True)
        try:
            output.enable_motion()
        except CVTEError:
            time.sleep(0.2)
            output.enable_motion()
        label = "startup pose" if args.pose == "home" else "J1=-90 raise pose"
        print(f"Moving {', '.join(sides)} to the {label} over {args.duration:.1f}s ...", flush=True)
        error = ramp_to_pose(output, sides, args.pose, args.duration, 1.0 / args.publish_hz)
        print(f"  At the {label} (max joint error {np.degrees(error):.2f} deg).", flush=True)
        for side in sides:
            print(f"  {side} at (deg): {np.round(np.degrees(output.read_arm_positions(side)), 2).tolist()}")
        return 0
    finally:
        output.close()
        print(f"Session ended; commands sent={output.commands_sent}.", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
