#!/usr/bin/env python3
"""Measure one CVTE D3 joint's step response through the teleop command path.

Streams a single-joint step with ``track_*_joint`` (exactly what
``teleop_cvte_real.py`` sends) at --hz, records the measured position and the
controller-reported joint velocity, then returns the joint to where it started.

The point is to tell two cases apart:

  * the controller plans a jerk-limited S-curve -> velocity climbs slowly over
    several hundred ms (joint_jerk = 28.26 rad/s^3 in the controller config);
  * the controller just interpolates -> velocity jumps to a constant almost
    immediately, and the documented accel/jerk limits are not in play at all.

The arm moves by --step-deg and comes back. The D3 has NO joint brakes: keep the
workspace clear, keep the E-stop in reach, and do not run a teleop session at
the same time.

    python tools/measure_d3_wrist_step.py --dry-run            # prints the plan
    python tools/measure_d3_wrist_step.py --joint 6 --step-deg 15
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from carm import CArmDualBot

MARGIN_RAD = 0.10  # never command closer than this to the joint limits.


def connect(ip: str, side: str, timeout_s: float = 8.0) -> CArmDualBot:
    bot = CArmDualBot(ip)
    deadline = time.monotonic() + timeout_s
    while not bot.is_connected() and time.monotonic() < deadline:
        time.sleep(0.05)
    if not bot.is_connected():
        raise SystemExit(f"could not connect to {ip}:8090")
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if side in ("left", "right"):
            pos = getattr(bot, f"get_{side}_joint_pos")()
            if pos is not None and len(pos) == 7:
                return bot
        time.sleep(0.05)
    raise SystemExit(f"no {side} joint feedback after 5 s")


def read(bot: CArmDualBot, side: str) -> tuple[np.ndarray, np.ndarray]:
    pos = np.asarray(getattr(bot, f"get_{side}_joint_pos")(), dtype=float)
    vel = np.asarray(getattr(bot, f"get_{side}_joint_vel")(), dtype=float)
    return pos, vel


def stream(bot: CArmDualBot, side: str, target: np.ndarray, duration_s: float,
           period_s: float, joint: int, samples: list, t0: float,
           until_close: float | None = None) -> None:
    send = getattr(bot, f"track_{side}_joint")
    deadline = time.monotonic() + duration_s
    while time.monotonic() < deadline:
        tick = time.monotonic()
        if send(target.tolist(), -1.0) != 1:
            raise SystemExit(f"track_{side}_joint rejected the command")
        pos, vel = read(bot, side)
        samples.append({"t": tick - t0, "cmd": target.copy(), "pos": pos, "vel": vel})
        if until_close is not None and abs(pos[joint] - target[joint]) < np.radians(until_close):
            break
        time.sleep(max(0.0, period_s - (time.monotonic() - tick)))


def sparkline(values: np.ndarray, width: int = 56) -> str:
    if values.size == 0:
        return ""
    peak = float(np.max(np.abs(values))) or 1.0
    levels = " .:-=+*#%@"
    idx = np.linspace(0, values.size - 1, min(width, values.size)).astype(int)
    return "".join(levels[min(len(levels) - 1, int(abs(values[i]) / peak * (len(levels) - 1)))]
                   for i in idx)


def analyse(samples: list, joint: int, start_rad: float, target_rad: float,
            cmd_t0: float) -> dict:
    if not samples:
        return {}
    t = np.array([s["t"] for s in samples])
    q = np.degrees(np.array([s["pos"][joint] for s in samples]))
    v = np.degrees(np.array([s["vel"][joint] for s in samples]))
    cmd = np.degrees(np.array([s["cmd"][joint] for s in samples]))
    start_deg, target_deg = np.degrees(start_rad), np.degrees(target_rad)
    sign = np.sign(target_deg - start_deg)

    moving = np.where(sign * (q - start_deg) > 0.2)[0]
    if moving.size == 0:
        return {"error": "the joint never moved (>0.2 deg): command rejected or clamped"}
    t_start = float(t[moving[0]])
    peak_i = int(np.argmax(np.abs(v)))
    peak = float(np.abs(v[peak_i]))
    t_peak = float(t[peak_i])
    ramp = np.where((t > t_start) & (np.abs(v) >= 0.9 * peak))[0]
    t_acc = float(t[ramp[0]] - t_start) if ramp.size else float("nan")
    arrived = np.where(np.abs(q - target_deg) <= 1.0)[0]
    t_arrive = float(t[arrived[0]] - cmd_t0) if arrived.size else float("nan")
    dv = np.gradient(v, t) if t.size > 2 else np.zeros_like(v)
    a0 = float(np.max(np.abs(dv[(t >= t_start) & (t <= t_start + 0.15)]))) if t.size > 2 else float("nan")
    return {
        "t_start": t_start, "peak_deg_s": peak, "t_peak": t_peak,
        "ramp_s": t_acc, "arrive_s": t_arrive, "a0_deg_s2": a0,
        "final_err_deg": float(target_deg - q[-1]),
        "final_cmd": float(cmd[-1]), "curve": sparkline(v),
        "t": t, "v": v, "q": q,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ip", default="10.42.0.101")
    ap.add_argument("--side", choices=("left", "right"), default="right")
    ap.add_argument("--joint", type=int, default=6, help="1-based joint index (J6 = 6)")
    ap.add_argument("--step-deg", type=float, default=15.0)
    ap.add_argument("--hz", type=float, default=50.0)
    ap.add_argument("--timeout-s", type=float, default=4.0, help="Max time to reach the target")
    ap.add_argument("--hold-s", type=float, default=1.0)
    ap.add_argument("--return-s", type=float, default=2.0, help="Ramp back to the start pose")
    ap.add_argument("--no-return", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="Print the plan, move nothing")
    args = ap.parse_args()

    if not 1 <= args.joint <= 7:
        raise SystemExit("--joint must be 1..7")
    if not 0 < args.step_deg <= 30:
        raise SystemExit("--step-deg must be in (0, 30]")
    j = args.joint - 1
    period = 1.0 / args.hz

    print(f"Connecting to {args.ip} ...", flush=True)
    bot = connect(args.ip, args.side)
    config = getattr(bot, f"get_{args.side}_config")() or {}
    lower = np.asarray(config["limit_lower"], dtype=float)
    upper = np.asarray(config["limit_upper"], dtype=float)
    start, _ = read(bot, args.side)
    step = np.radians(args.step_deg)
    if start[j] + step > upper[j] - MARGIN_RAD:
        step = -step
    target = start.copy()
    target[j] = start[j] + step
    if not lower[j] + MARGIN_RAD <= target[j] <= upper[j] - MARGIN_RAD:
        raise SystemExit(
            f"J{args.joint} at {np.degrees(start[j]):.1f} deg cannot take {args.step_deg:+.0f} deg "
            f"inside [{np.degrees(lower[j]):.1f}, {np.degrees(upper[j]):.1f}]; "
            "move the arm to mid-range first")

    print(f"\nPlan: {args.side} J{args.joint} "
          f"{np.degrees(start[j]):+.2f} -> {np.degrees(target[j]):+.2f} deg "
          f"(step {np.degrees(step):+.1f} deg), streamed at {args.hz:.0f} Hz")
    print(f"      limits [{np.degrees(lower[j]):.1f}, {np.degrees(upper[j]):.1f}] deg; "
          f"other joints hold their measured pose")
    if args.dry_run:
        print("\n--dry-run: nothing sent.")
        bot.disconnect()
        return 0

    print("Enabling motion (servo on, POSITION mode) ...", flush=True)
    if bot.set_ready() != 1:
        raise SystemExit("set_ready failed; check the web UI and try again")
    status = getattr(bot, f"get_{args.side}_status")() or {}
    print(f"  servo={status.get('servo')} fsm={status.get('fsm_state')!r} "
          f"speed%={status.get('speed_percentage')}")
    if status.get("servo") != 1 or status.get("fsm_state") != "POSITION":
        raise SystemExit(f"not ready: {status}")

    hold = start.copy()
    samples: list = []
    t0 = time.monotonic()
    try:
        # Settle on the current pose for a moment so the baseline is real.
        stream(bot, args.side, hold, 0.3, period, j, samples, t0)
        print("\nStepping ...", flush=True)
        cmd_t0 = time.monotonic() - t0
        stream(bot, args.side, target, args.timeout_s, period, j, samples, t0, until_close=0.5)
        print("Holding ...", flush=True)
        stream(bot, args.side, target, args.hold_s, period, j, samples, t0)
        if not args.no_return:
            print("Returning to the start pose ...", flush=True)
            origin = read(bot, args.side)[0]
            t_ret = time.monotonic()
            send = getattr(bot, f"track_{args.side}_joint")
            while True:
                u = min(1.0, (time.monotonic() - t_ret) / args.return_s)
                blend = u * u * (3.0 - 2.0 * u)
                send((origin + (start - origin) * blend).tolist(), -1.0)
                if u >= 1.0:
                    break
                time.sleep(period)
            stream(bot, args.side, start, 0.5, period, j, samples, t0)
    finally:
        try:
            bot.task_stop()
        except Exception as exc:  # noqa: BLE001 - best effort
            print(f"task_stop failed: {exc}", file=sys.stderr)
        record = analyse(samples, j, start[j], target[j], cmd_t0)
        bot.disconnect()
        if record.get("error"):
            print(record["error"])
            return 1
        print("\n" + "=" * 72)
        print(f"J{args.joint} step response ({args.side}, {args.hz:.0f} Hz stream)")
        print("=" * 72)
        print(f"  command sent   : {record['final_cmd']:+.2f} deg")
        print(f"  final measured : {record['final_cmd'] - record['final_err_deg']:+.2f} deg "
              f"(error {record['final_err_deg']:+.2f} deg)")
        print(f"  motion starts  : {record['t_start']:.3f} s after the first command")
        print(f"  peak speed     : {record['peak_deg_s']:6.1f} deg/s at t={record['t_peak']:.3f} s")
        print(f"  ramp to 90%    : {record['ramp_s']:6.3f} s  <-- jerk-limited: >0.3 s, "
              f"interpolated: <0.1 s")
        print(f"  initial accel  : {record['a0_deg_s2']:6.0f} deg/s^2  "
              f"(controller limit is 720 deg/s^2)")
        print(f"  reached target : {record['arrive_s']:.3f} s")
        print(f"  speed vs time  : {record['curve']}")
        if record["ramp_s"] != record["ramp_s"]:
            print("  verdict        : not enough samples to judge")
        elif record["ramp_s"] > 0.3:
            print("  verdict        : S-curve / jerk-limited. The documented limits are real;")
            print("                   wrist speed is bounded by the controller, not by our code.")
        elif record["ramp_s"] < 0.1:
            print("  verdict        : velocity jumps almost immediately -> no jerk planning in")
            print("                   this streaming path. Whatever is slow is NOT these limits.")
        else:
            print("  verdict        : partial ramp; some smoothing, not a full S-curve.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
