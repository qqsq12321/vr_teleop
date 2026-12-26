#!/usr/bin/env python3
"""Teleoperate a real CVTE CARM D3 dual arm (+ parallel grippers) from VR.

Default: VR wrist deltas -> MuJoCo IK -> SDK ``track_*_joint``.
Use --control-space pose for SDK ``track_*_pose`` (controller-side IK) instead.
With the default --hand gripper the parallel gripper follows pinch distance or
the Pico controller trigger; --hand sharpa drives Sharpa Wave hands through the
official Python SDK from the AnyDex ``sharpa_hand`` retargeting, and --hand revo3
drives BrainCo Revo3 hands through the official ``bc-revo3-sdk`` from the AnyDex
``revo3_hand`` retargeting.

Every session first ramps smoothly in joint space to the "forearms forward"
startup pose, then teleoperates from there. Only joint commands
are locally clamped to joint limits. Stale joint feedback or a controller
fault stops the session.

The D3 joints have NO brakes: on exit this stops the tracking task and leaves
the servos enabled so the arms hold. Keep the hardware E-stop in reach, and
remember that pressing it (or powering off) drops the arms.

Requires the vendor SDK (``pip install carm``) and a PC address on 10.42.0.x.
Bring-up order:

    python example/teleop_cvte_real.py --read-only --report      # nothing is sent
    python example/teleop_cvte_real.py --arm left --input-source avp --avp-ip <ip>
    python example/teleop_cvte_real.py --input-source avp --avp-ip <ip>
    python example/teleop_cvte_real.py --hand-only --hand revo3 --arm right --input-source pico4
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(1, str(Path(__file__).resolve().parent.parent / "third_party" / "AnyDexRetarget"))

import numpy as np

from utils.adapters.output.cvte_real import SIDES, CVTEError, CVTERealOutput, sim_gripper_to_opening
from utils.adapters.output.revo3_real import Revo3Error, Revo3RealOutput
from utils.adapters.output.sharpa_real import SharpaWaveRealOutput
from utils.core.arm_controller import TeleopArmController
from utils.core.quaternion import matrix_to_quaternion, transform_vr_to_robot_pose
from utils.robots.cvte_carm_d3 import CVTECArmD3Spec
from utils.robots.cvte_carm_d3_revo3 import CVTECArmD3Revo3Spec
from utils.robots.cvte_carm_d3_sharpa import CVTECArmD3SharpaSpec

_SPECS = {
    "gripper": CVTECArmD3Spec(),
    "sharpa": CVTECArmD3SharpaSpec(),
    "revo3": CVTECArmD3Revo3Spec(),
}
_SPEC = _SPECS["gripper"]
LOG = logging.getLogger(__name__)

PACKET_TIMEOUT_S = 0.25
POSITION_SCALE = 1.0  # 1:1 hand-to-flange translation.
EMA_ALPHA = 0.4  # Same wrist EMA as simulation.
ROT_WEIGHT = 1.0
IK_DAMPING = 1e-3
IK_CURRENT_WEIGHT = 0.01
IK_HOME_WEIGHT = 0.01
ROT_GAIN = 0.5
POSITION_DEADBAND = 0.0  # Off, as in simulation: small motions are followed.
ROTATION_DEADBAND_DEG = 0.0
HOME_TOLERANCE_RAD = 0.02
HOME_SETTLE_TIMEOUT_S = 5.0


def _quest3_pose_converter(wrist_pose):
    return transform_vr_to_robot_pose(wrist_pose[:3], wrist_pose[3:7])


def _make_controller(model, data, ik_data, side, args):
    hand_config = _SPEC.hand_config_path(args.input_source, side, optimizer=args.optimizer)
    return TeleopArmController(
        model,
        data,
        ik_data,
        side,
        args,
        hand_config=None if hand_config is None else str(hand_config),
        hand_retarget_overrides=(
            _SPEC.hand_retarget_overrides(args.input_source, side, optimizer=args.optimizer)
            if hasattr(_SPEC, "hand_retarget_overrides")
            else None
        ),
        hand_process=getattr(args, "hand_process", False),
        hand_type=_SPEC.hand_type,
        robot_label="CVTE D3",
        home_qpos=_SPEC.arm_home_qpos(side),
        arm_joint_names=_SPEC.arm_joint_names(side),
        hand_joint_names=_SPEC.hand_joint_names(side),
        ee_body_name=_SPEC.ee_body_name(side),
        ee_flange_offset=_SPEC.ee_flange_offset(side),
        base_body_name=_SPEC.base_body_name,
        hand_qpos_mapping=_SPEC.hand_qpos_mapping,
        position_deadband=args.position_deadband,
        rotation_deadband_deg=args.rotation_deadband,
        pos_gain=None,  # Translation follows the target directly, as in simulation.
        rot_gain=args.rot_gain,
    )


def _sync_measured(model, data, arms, output) -> None:
    import mujoco

    for side, controller in arms.items():
        if side in output.sides:
            controller.sync_from_joint_positions(output.read_arm_positions(side))
    mujoco.mj_forward(model, data)


def _flange_in_base(model, data, side):
    """Flange position/quaternion (xyzw) in base_link, plus position in the shoulder frame."""
    base = model.body(_SPEC.base_body_name).id
    flange = model.body(_SPEC.flange_body_name(side)).id
    base_rot = data.xmat[base].reshape(3, 3)
    position = base_rot.T @ (data.xpos[flange] - data.xpos[base])
    quat_xyzw = matrix_to_quaternion(base_rot.T @ data.xmat[flange].reshape(3, 3))
    shoulder = model.body_pos[model.jnt_bodyid[model.joint(_SPEC.arm_joint_names(side)[0]).id]]
    return position, np.asarray(quat_xyzw), position - shoulder


def _quat_angle_deg(qa, qb) -> float:
    dot = abs(float(np.dot(qa / np.linalg.norm(qa), qb / np.linalg.norm(qb))))
    return float(np.degrees(2.0 * np.arccos(min(1.0, dot))))


def _print_report(model, data, output, gripper_sides) -> None:
    print()
    print("=" * 72)
    print("REPORT (read-only queries; nothing is sent by this report)")
    print("=" * 72)
    for side in SIDES:
        status = output.status(side)
        print(f"[{side}] arm_name={status.get('arm_name')!r} dof={status.get('arm_dof')} "
              f"state={status.get('state')} servo={status.get('servo')} "
              f"fsm={status.get('fsm_state')!r} speed%={status.get('speed_percentage')}")
        q = output.read_arm_positions(side)
        print(f"  measured joints (deg): {np.round(np.degrees(q), 2).tolist()}")
        if side in gripper_sides:
            print(f"  gripper: detected, opening range {output.gripper_range(side)} m")
        elif _SPEC.hand_type == "cvte_gripper":
            print("  gripper: not detected (pinch control disabled for this side)")
        else:
            print(f"  end effector: {_SPEC.hand_type} (gripper not used)")
        position, quat, shoulder = _flange_in_base(model, data, side)
        cart = output.read_cart_pose(side)
        print(f"  model flange in base_link (m): {np.round(position, 4).tolist()}")
        print(f"  model flange in shoulder (m):  {np.round(shoulder, 4).tolist()}")
        if cart is None:
            print("  controller flange pose: unavailable")
            continue
        # SDK order is [x, y, z, qx, qy, qz, qw], same quaternion order as the model's.
        print(f"  controller flange pose (m):    {np.round(cart[:3], 4).tolist()}")
        print(f"  -> distance vs base_link frame: {np.linalg.norm(cart[:3] - position) * 1000:.1f} mm, "
              f"vs shoulder frame: {np.linalg.norm(cart[:3] - shoulder) * 1000:.1f} mm, "
              f"orientation diff {_quat_angle_deg(cart[3:], quat):.1f} deg")
    print("A few mm in one of the frames confirms the URDF joint conventions match the controller.")
    print("=" * 72)
    print()


def _viewer_qpos(model, data, output, sides_moving, show_measured):
    """Copy for the display: measured arm joints on hardware, plus mirrored gripper fingers."""
    qpos = data.qpos.copy()
    for side in SIDES:
        suffix = side.upper()
        if show_measured or side not in sides_moving:
            for name, value in zip(_SPEC.arm_joint_names(side), output.read_arm_positions(side)):
                qpos[model.jnt_qposadr[model.joint(name).id]] = value
        if _SPEC.hand_type != "cvte_gripper":
            continue
        driven = qpos[model.jnt_qposadr[model.joint(f"gripper_right_joint-{suffix}").id]]
        qpos[model.jnt_qposadr[model.joint(f"gripper_left_joint-{suffix}").id]] = driven
    return qpos


def _motion_line(model, fk_data, controller, output, side, ee_start) -> str:
    """Hand vs IK target vs measured flange translation since teleop start (cm, base axes)."""
    import mujoco

    def cm(vector):
        return "[" + ", ".join(f"{v * 100:+5.1f}" for v in vector) + "]"

    tracker = controller.tracker
    hand = tracker.raw_residual if tracker.raw_residual is not None else np.zeros(3)
    fk_data.qpos[:] = controller.data.qpos
    fk_data.qpos[controller.arm_dof_indices] = output.read_arm_positions(side)
    mujoco.mj_kinematics(model, fk_data)
    measured = fk_data.xpos[controller.ee_body_id] - ee_start
    rotation = tracker.euler_residual or (0.0, 0.0, 0.0)
    return (f"{side[0].upper()} hand {cm(hand)}  target {cm(tracker.target_position - ee_start)}  "
            f"measured {cm(measured)} cm  wrist rot(deg) {np.round(np.degrees(rotation), 1).tolist()}")


def _pose_target(controller, output, side, last_wrist, received_at, now):
    """Anchor each grip to the measured SDK flange pose, tracked at the flange."""
    if not controller.tracker.initialized:
        last_wrist.pop(side, None)
        return None
    if received_at is not None and now - received_at <= PACKET_TIMEOUT_S:
        if side not in last_wrist:
            measured = output.require_cart_pose(side)
            controller.reset_pose_baseline_from_flange(measured[:3], measured[3:])
        last_wrist[side] = received_at
    if side not in last_wrist:
        # A cached sample received before a timeout must not become the new anchor.
        controller.tracker.reset_input_reference()
        return None

    target = controller.step_smoothed_pose(last_wrist[side], now, PACKET_TIMEOUT_S)
    if target is None:
        return None
    return np.concatenate(controller.cmd_flange_pose())


def _pose_motion_line(controller, output, side) -> str:
    wrist = np.degrees(output.read_arm_positions(side)[5:7])
    label = f"{side[0].upper()} measured J6/J7 (deg) {np.round(wrist, 1).tolist()}"
    if not controller.tracker.initialized:
        return f"{label}  waiting for wrist input"
    measured = output.require_cart_pose(side)
    cmd_pos, cmd_quat = controller.cmd_flange_pose()
    distance = np.linalg.norm(cmd_pos - measured[:3])
    angle = _quat_angle_deg(cmd_quat, measured[3:])
    return f"{label}  flange pose error {distance * 1000:.1f} mm / {angle:.1f} deg"


def _ramp_to_home(output, sides, duration_s, period_s) -> float:
    """Smoothstep every selected arm from its measured pose to the home pose.

    Streams through ``send_joints`` regardless of the teleoperation space
    (the controller rejects the SDK's timed TASK_PVT move), then holds
    the target until the measured joints arrive. Returns the final max error.
    """
    start = {side: output.read_arm_positions(side) for side in sides}
    target = {side: _SPEC.arm_home_qpos(side) for side in sides}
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
                raise CVTEError(f"Arms still {np.degrees(error):.1f} deg from the startup pose; stopping")
        remaining = period_s - (time.monotonic() - tick)
        if remaining > 0:
            time.sleep(remaining)


def _raise_keyboard_interrupt(_signum, _frame) -> None:
    raise KeyboardInterrupt


def _run_hand_only(args, *, model, data, ik_data, sides, input_factory=None) -> int:
    """Drive only the selected dexterous hand(s); never connect to the D3 arms."""
    arms = {side: _make_controller(model, data, ik_data, side, args) for side in sides}
    hand_outputs = {}
    revo3_output = None
    input_stream = None
    sent_count = 0
    prev_sigterm = signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)
    try:
        if not args.read_only:
            if args.hand == "sharpa":
                hand_outputs = {
                    side: SharpaWaveRealOutput(
                        side,
                        speed_coeff=args.sharpa_speed_coeff,
                        current_coeff=args.sharpa_current_coeff,
                    )
                    for side in sides
                }
                print(f"Sharpa Wave hands connected: {', '.join(sides)}", flush=True)
            elif args.hand == "revo3":
                revo3_output = Revo3RealOutput(
                    sides=sides,
                    port=args.revo3_port,
                    slave_ids={
                        "left": args.revo3_left_id,
                        "right": args.revo3_right_id,
                    },
                    command_timeout_ms=args.revo3_command_timeout_ms,
                    rate_hz=args.revo3_rate_hz,
                )
                print(f"Revo3 hands connected: {', '.join(sides)}", flush=True)

        if input_factory is None:
            from utils.core.input_stream import TeleopInputStream

            input_factory = TeleopInputStream
        input_stream = input_factory(args)
        try:
            input_stream.hand_sides = sides
        except Exception:
            pass

        mode = "READ-ONLY (no hand commands are sent)" if args.read_only else "HAND MOTION ENABLED"
        print(f"{mode}; hand-only; arm={args.arm}; hand={args.hand}", flush=True)
        print("Hand-only mode: D3 controller is not connected. Ctrl+C stops.", flush=True)

        period = 1.0 / args.publish_hz
        start = time.monotonic()
        last_log = start
        fps_start_time = start
        loop_count = 0
        last_input_count = 0
        last_send_count = 0
        while True:
            loop_start = time.monotonic()
            if args.duration and loop_start - start >= args.duration:
                break
            poll = input_stream.poll_arms(
                arms.get("left"), arms.get("right"), _quest3_pose_converter,
                allow_stop_gesture=True,
            )
            if poll.stop_requested:
                print("\nStop gesture detected.", flush=True)
                break

            for side in sides:
                if args.read_only:
                    continue
                controller = arms[side]
                hand = controller.mapped_hand_qpos()
                if hand is None:
                    continue
                if revo3_output is not None:
                    revo3_output.send_hand_qpos(side, hand, controller.hand_joint_names)
                    sent_count += 1
                elif side in hand_outputs:
                    hand_outputs[side].send_hand_qpos(hand, controller.hand_joint_names)
                    sent_count += 1

            loop_count += 1
            if loop_start - last_log > 1.0:
                elapsed = loop_start - fps_start_time
                if elapsed > 0:
                    input_count = getattr(input_stream, "hand_update_count", 0)
                    print(
                        f"Hand-only FPS: {loop_count / elapsed:.1f}"
                        f"  |  Input FPS: {(input_count - last_input_count) / elapsed:.1f}"
                        f"  |  Hand Send FPS: {(sent_count - last_send_count) / elapsed:.1f}",
                        flush=True,
                    )
                loop_count = 0
                last_input_count = input_count
                last_send_count = sent_count
                fps_start_time = loop_start
                last_log = loop_start

            remaining = period - (time.monotonic() - loop_start)
            if remaining > 0:
                time.sleep(remaining)
    except KeyboardInterrupt:
        print("\nStopped by operator.", flush=True)
    finally:
        try:
            for hand_output in hand_outputs.values():
                hand_output.close()
        finally:
            try:
                if revo3_output is not None:
                    revo3_output.close()
            finally:
                try:
                    for controller in arms.values():
                        controller.close()
                finally:
                    if input_stream is not None:
                        input_stream.close()
                    signal.signal(signal.SIGTERM, prev_sigterm)
    print(f"Hand-only session ended; hand sends={sent_count}.")
    return 0


def run(args, *, output_factory=CVTERealOutput, input_factory=None, viewer_factory=None) -> int:
    import mujoco

    global _SPEC
    _SPEC = _SPECS[args.hand]
    model = mujoco.MjModel.from_xml_path(str(_SPEC.scene_path))
    data = mujoco.MjData(model)
    ik_data = mujoco.MjData(model)
    # TeleopArmController reads base_link's xmat at construction to rotate hand
    # translations into the base frame. Before any forward pass xmat is all
    # zeros, which silently zeroes every translation (rotation still works).
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    sides = SIDES if args.arm == "both" else (args.arm,)
    pose_mode = args.control_space == "pose"

    if getattr(args, "hand_only", False):
        return _run_hand_only(
            args, model=model, data=data, ik_data=ik_data, sides=sides,
            input_factory=input_factory,
        )

    output = output_factory(
        args.ip,
        sides=sides,
        read_only=args.read_only,
        feedback_timeout_s=args.feedback_timeout,
        joint_margin_rad=args.joint_margin,
    )
    input_stream = None
    viewer = None
    hand_outputs = {}
    revo3_output = None
    hand_send_stop = None
    hand_send_thread = None
    arms = {}
    prev_sigterm = signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)
    try:
        print(f"Connecting to the D3 controller at {args.ip} ...", flush=True)
        output.connect()
        if not output.wait_for_feedback(args.state_timeout):
            print("ERROR: no joint feedback from both arms. Check the network and the web UI "
                  f"(http://{args.ip}).")
            return 1
        output.load_limits_from_model(model, {side: _SPEC.arm_joint_names(side) for side in SIDES})

        gripper_sides = (
            ()
            if args.no_gripper or args.hand != "gripper"
            else tuple(s for s in sides if output.gripper_available(s))
        )
        arms = {side: _make_controller(model, data, ik_data, side, args) for side in SIDES}
        _sync_measured(model, data, arms, output)
        sim_gripper_range = (
            {side: model.jnt_range[model.joint(_SPEC.hand_joint_names(side)[0]).id].copy() for side in SIDES}
            if gripper_sides
            else {}
        )

        if args.report:
            _print_report(model, data, output, gripper_sides)

        problems = output.check_startup_state()
        for problem in problems:
            print(f"ERROR: {problem}")
        if problems:
            print("Refusing to start. Use the web UI (复位) and re-run with --read-only --report.")
            return 1

        if pose_mode and not args.home_only:
            for side in sides:
                output.require_cart_pose(side)  # Check before enabling motion or the startup ramp.

        if not args.read_only:
            print("Enabling motion (clear errors, servo on, POSITION mode) ...", flush=True)
            output.enable_motion()
            print(f"Moving {', '.join(sides)} to the startup pose over {args.home_duration:.1f}s ...", flush=True)
            error = _ramp_to_home(output, sides, args.home_duration, 1.0 / args.publish_hz)
            print(f"  At the startup pose (max joint error {np.degrees(error):.2f} deg).", flush=True)
            # Never build the IK baseline from the pre-move or assumed pose.
            _sync_measured(model, data, arms, output)
            if args.home_only:
                for side in sides:
                    print(f"  {side} at (deg): {np.round(np.degrees(output.read_arm_positions(side)), 2).tolist()}")
                print("Homed. Exiting without teleoperation (--home-only).")
                return 0

        if args.hand == "sharpa" and not args.read_only:
            hand_outputs = {
                side: SharpaWaveRealOutput(
                    side,
                    speed_coeff=args.sharpa_speed_coeff,
                    current_coeff=args.sharpa_current_coeff,
                )
                for side in sides
            }
            print(f"Sharpa Wave hands connected: {', '.join(sides)}", flush=True)
        elif args.hand == "revo3" and not args.read_only:
            revo3_output = Revo3RealOutput(
                sides=sides,
                port=args.revo3_port,
                slave_ids={
                    "left": args.revo3_left_id,
                    "right": args.revo3_right_id,
                },
                command_timeout_ms=args.revo3_command_timeout_ms,
                rate_hz=args.revo3_rate_hz,
            )
            print(f"Revo3 hands connected: {', '.join(sides)}", flush=True)

        if args.viewer:
            from utils.core.process_viewer import ProcessViewer

            viewer = (viewer_factory or ProcessViewer)(
                _SPEC.scene_path, _viewer_qpos(model, data, output, sides, not args.read_only)
            )

        if input_factory is None:
            from utils.core.input_stream import TeleopInputStream

            input_factory = TeleopInputStream
        input_stream = input_factory(args)
        # Hand retargeting only runs for the arms this session drives.
        try:
            input_stream.hand_sides = sides
        except Exception:
            pass

        mode = "READ-ONLY (no commands are sent)" if args.read_only else "MOTION ENABLED"
        print(f"{mode}; arm={args.arm}; hand={args.hand}; control-space={args.control_space}; "
              f"grippers={list(gripper_sides) or 'off'}", flush=True)
        print("First wrist frame aligns to the current pose. Left fist 3s (AVP) or Ctrl+C stops.", flush=True)

        if not pose_mode:
            ee_start = {side: data.xpos[arms[side].ee_body_id].copy() for side in sides}
            fk_data = mujoco.MjData(model)
        # Push hand targets from a dedicated 100 Hz thread (like AnyDex
        # teleop_real's 100 Hz control loop) so hand updates do not depend on
        # the arm loop cadence, which also runs IK and feedback I/O.
        hand_send_stop = threading.Event()
        hand_send_thread = None
        hand_send_count = [0]
        if not args.read_only and (revo3_output is not None or hand_outputs):
            def _hand_send_loop():
                send_period = 1.0 / 100.0
                next_tick = time.monotonic()
                while not hand_send_stop.is_set():
                    for side in sides:
                        controller = arms[side]
                        hand = controller.mapped_hand_qpos()
                        if hand is None:
                            continue
                        if revo3_output is not None:
                            revo3_output.send_hand_qpos(side, hand, controller.hand_joint_names)
                        elif side in hand_outputs:
                            hand_outputs[side].send_hand_qpos(hand, controller.hand_joint_names)
                        hand_send_count[0] += 1
                    next_tick += send_period
                    delay = next_tick - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
                    else:
                        next_tick = time.monotonic()

            hand_send_thread = threading.Thread(
                target=_hand_send_loop, name="hand-send", daemon=True
            )
            hand_send_thread.start()

        last_wrist = {}
        anchored = set()  # Joint mode: sides whose baseline sits on the measured pose.
        period = 1.0 / args.publish_hz
        start = time.monotonic()
        last_valid_packet = 0.0
        last_log = start
        fps_start_time = start
        control_frame_count = 0
        last_input_count = 0
        last_send_count = 0
        timing = {"poll": 0.0, "read": 0.0, "ik": 0.0, "send": 0.0}
        while True:
            loop_start = time.monotonic()
            if args.duration and loop_start - start >= args.duration:
                break
            if viewer is not None and not viewer.is_running():
                break

            # Forget the old VR anchor *before* accepting the first frame after a gap.
            for side, received_at in list(last_wrist.items()):
                if loop_start - received_at > PACKET_TIMEOUT_S:
                    arms[side].tracker.reset_input_reference()
                    del last_wrist[side]
            _t0 = time.monotonic()
            poll = input_stream.poll_arms(
                arms["left"], arms["right"], _quest3_pose_converter, allow_stop_gesture=True
            )
            timing["poll"] += time.monotonic() - _t0
            if poll.stop_requested:
                print("\nStop gesture detected.", flush=True)
                break
            if poll.saw_valid_data:
                last_valid_packet = loop_start
            if output.fault:
                raise CVTEError(output.fault)

            _t0 = time.monotonic()
            for side in SIDES:
                measured = output.read_arm_positions(side)  # Raises on stale feedback.
                if pose_mode or side not in sides:
                    data.qpos[arms[side].arm_dof_indices] = measured
            timing["read"] += time.monotonic() - _t0

            _t0 = time.monotonic()
            for side in sides:
                controller = arms[side]
                hand = controller.mapped_hand_qpos()
                if pose_mode:
                    target_pose = _pose_target(
                        controller, output, side, last_wrist, poll.wrist_received_at.get(side), loop_start
                    )
                    if target_pose is None:
                        continue
                    if hand is not None:
                        data.qpos[controller.hand_dof_indices] = hand
                else:
                    if not controller.tracker.initialized:
                        anchored.discard(side)
                        continue
                    if side not in anchored:
                        # Each new grip starts from where the arm is, not the startup pose.
                        controller.sync_from_joint_positions(output.read_arm_positions(side))
                        anchored.add(side)
                    solution = controller.step_smoothed_ik(last_valid_packet, loop_start, PACKET_TIMEOUT_S)
                    if solution is None:
                        continue
                    controller.write_solution_to_data(solution, include_hand=True)
                if args.read_only:
                    continue
                gripper = None
                if side in gripper_sides and controller.latest_hand_qpos is not None:
                    gripper = sim_gripper_to_opening(
                        controller.latest_hand_qpos[0], sim_gripper_range[side], output.gripper_range(side)
                    )
                _t1 = time.monotonic()
                if pose_mode:
                    output.send_pose(side, target_pose, gripper_m=gripper)
                else:
                    output.send_joints(side, solution[controller.arm_dof_indices], gripper_m=gripper)
                timing["send"] += time.monotonic() - _t1
            timing["ik"] += time.monotonic() - _t0

            if not pose_mode and not args.read_only:
                for side in sides:
                    output.check_tracking(side)
            mujoco.mj_forward(model, data)

            if loop_start - last_log > 1.0:
                elapsed = loop_start - fps_start_time
                if elapsed > 0:
                    input_count = getattr(input_stream, "hand_update_count", 0)
                    control_fps = control_frame_count / elapsed
                    input_fps = (input_count - last_input_count) / elapsed
                    send_fps = (hand_send_count[0] - last_send_count) / elapsed
                    frames = max(1, int(round(control_fps * elapsed)))
                    print(
                        f"Control FPS: {control_fps:.1f}  |  Input FPS: {input_fps:.1f}"
                        f"  |  Hand Send FPS: {send_fps:.1f}"
                        f"  |  ms/loop poll={timing['poll'] * 1000 / frames:.1f}"
                        f" read={timing['read'] * 1000 / frames:.1f}"
                        f" ik={timing['ik'] * 1000 / frames:.1f}"
                        f" send={timing['send'] * 1000 / frames:.1f}",
                        flush=True,
                    )
                    timing = {key: 0.0 for key in timing}
                    control_frame_count = 0
                    last_input_count = input_count
                    last_send_count = hand_send_count[0]
                    fps_start_time = loop_start
                stale = not last_wrist if pose_mode else loop_start - last_valid_packet > PACKET_TIMEOUT_S
                print(f"cmd#{output.commands_sent} vr_stale={stale}", flush=True)
                for side in sides:
                    if pose_mode:
                        print("  " + _pose_motion_line(arms[side], output, side), flush=True)
                        continue
                    print("  " + _motion_line(model, fk_data, arms[side], output, side, ee_start[side]), flush=True)
                    command = output.last_command(side)
                    if command is not None:
                        lag = np.degrees(command - output.read_arm_positions(side))
                        print(f"    {side[0].upper()} command - measured J1..J7 (deg): "
                              f"{np.round(lag, 1).tolist()}", flush=True)
                last_log = loop_start
            if viewer is not None:
                viewer.publish(_viewer_qpos(model, data, output, sides, not args.read_only))

            control_frame_count += 1
            remaining = period - (time.monotonic() - loop_start)
            if remaining > 0:
                time.sleep(remaining)
    except KeyboardInterrupt:
        print("\nStopped by operator.", flush=True)
    finally:
        if hand_send_stop is not None:
            hand_send_stop.set()
        if hand_send_thread is not None and hand_send_thread.is_alive():
            hand_send_thread.join(timeout=2.0)
        try:
            for hand_output in hand_outputs.values():
                hand_output.close()
        finally:
            try:
                if revo3_output is not None:
                    revo3_output.close()
            finally:
                try:
                    output.close()  # Stops the tracking task; servos stay enabled (no brakes).
                finally:
                    try:
                        for controller in arms.values():
                            controller.close()
                    finally:
                        try:
                            if input_stream is not None:
                                input_stream.close()
                        finally:
                            if viewer is not None:
                                viewer.close()
                            signal.signal(signal.SIGTERM, prev_sigterm)
    print(f"Session ended; commands sent={output.commands_sent}.")
    return 0


def _parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ip", default=_SPEC.real_ip, help="D3 controller address")
    parser.add_argument("--arm", choices=("left", "right", "both"), default="both")
    parser.add_argument("--control-space", choices=("pose", "joint"), default="joint",
                        help="Teleop via local IK and joint tracking (default) or SDK pose tracking")
    parser.add_argument("--read-only", action="store_true",
                        help="Compute targets but never enable servos or send a command")
    parser.add_argument("--report", action="store_true",
                        help="Print controller state and an FK cross-check, then continue")
    parser.add_argument("--home-only", action="store_true",
                        help="Move to the startup pose and exit without VR")
    parser.add_argument("--hand-only", action="store_true",
                        help="Drive only the dexterous hand(s): skip the D3 connection and arm motion")
    parser.add_argument("--hand-process", action=argparse.BooleanOptionalAction, default=True,
                        help="Run AnyDex hand retargeting in a separate process (default: on)")
    parser.add_argument("--home-duration", type=float, default=3.0,
                        help="Seconds for the startup ramp to the home pose")
    parser.add_argument("--no-gripper", action="store_true", help="Never command the grippers")
    parser.add_argument("--hand", choices=("gripper", "sharpa", "revo3"), default="gripper",
                        help="End effector: parallel gripper (default), Sharpa Wave hands, "
                             "or BrainCo Revo3 hands")
    parser.add_argument("--optimizer", choices=("adaptive", "vector"), default=None,
                        help="AnyDex retarget optimizer for dexterous hands "
                             "(default: vector for revo3, adaptive otherwise)")
    parser.add_argument("--sharpa-speed-coeff", type=float, default=0.5,
                        help="Sharpa Wave speed coefficient (0..1]")
    parser.add_argument("--sharpa-current-coeff", type=float, default=0.6,
                        help="Sharpa Wave current coefficient (0..1]")
    parser.add_argument("--revo3-port", default=None,
                        help="Revo3 serial/CANFD device port (default: auto-detect)")
    parser.add_argument("--revo3-left-id", type=lambda value: int(value, 0), default=None,
                        help="Left Revo3 slave ID (default: match reported hand side, else 126)")
    parser.add_argument("--revo3-right-id", type=lambda value: int(value, 0), default=None,
                        help="Right Revo3 slave ID (default: match reported hand side, else 127)")
    parser.add_argument("--revo3-command-timeout-ms", type=int, default=200,
                        help="Revo3 Servo command timeout in ms (default: 200)")
    parser.add_argument("--revo3-rate-hz", type=float, default=50.0,
                        help="Revo3 position streaming rate in Hz (default: 50)")
    parser.add_argument("--viewer", action="store_true",
                        help="Measured joints, except local IK targets in --read-only --control-space joint")
    parser.add_argument("--duration", type=float, default=0.0,
                        help="Exit automatically after this many seconds (0 = run until stopped)")

    parser.add_argument("--publish-hz", type=float, default=50.0)
    parser.add_argument("--joint-margin", type=float, default=0.01,
                        help="Local joint command margin in radians (startup ramp and joint tracking only)")
    parser.add_argument("--feedback-timeout", type=float, default=0.5,
                        help="Seconds without joint feedback before the session stops")
    parser.add_argument("--state-timeout", type=float, default=5.0,
                        help="Seconds to wait for the first joint feedback")

    parser.add_argument("--position-scale", type=float, default=POSITION_SCALE)
    parser.add_argument("--ema-alpha", type=float, default=EMA_ALPHA)
    parser.add_argument("--rot-weight", type=float, default=ROT_WEIGHT)
    parser.add_argument("--ik-damping", type=float, default=IK_DAMPING)
    parser.add_argument("--ik-current-weight", type=float, default=IK_CURRENT_WEIGHT)
    parser.add_argument("--ik-home-weight", type=float, default=IK_HOME_WEIGHT,
                        help="IK penalty for deviation from the home joint angles")
    parser.add_argument("--position-deadband", type=float, default=POSITION_DEADBAND,
                        help="Ignore hand translations smaller than this (m); 0 = off, as in simulation")
    parser.add_argument("--rotation-deadband", type=float, default=ROTATION_DEADBAND_DEG,
                        help="Ignore wrist rotations smaller than this (deg); 0 = off, as in simulation")
    parser.add_argument("--rot-gain", type=float, default=ROT_GAIN,
                        help="Per-tick fraction of the way to the rotation target; 1 = no smoothing")

    parser.add_argument("--input-source", default="avp", choices=["avp", "pico4", "quest3"])
    parser.add_argument("--avp-ip", default="192.168.5.32")
    parser.add_argument("--port", type=int, default=9000, help="Quest 3 UDP port")
    parser.add_argument("--pico4-mode", default="relay", choices=["relay", "direct"])
    parser.add_argument("--pico4-port", type=int, default=63901)
    parser.add_argument("--pico4-relay-host", default="127.0.0.1")
    parser.add_argument("--pico4-relay-port", type=int, default=63902)
    parser.add_argument("--pico4-broadcast-port", type=int, default=29888)
    parser.add_argument("--pico4-input-mode", default="hand", choices=["hand", "controller"],
                        help="Pico 4 input: bare-hand tracking (default) or controllers "
                             "(grip = dead-man switch, trigger = gripper).")
    args = parser.parse_args(argv)
    if args.optimizer is None:
        args.optimizer = "vector" if args.hand == "revo3" else "adaptive"
    if args.read_only and args.home_only:
        parser.error("--home-only moves the arms and cannot be combined with --read-only")
    if args.hand_only:
        if args.hand == "gripper":
            parser.error("--hand-only requires --hand sharpa or --hand revo3")
        if args.home_only:
            parser.error("--hand-only cannot be combined with --home-only")
        if args.report:
            parser.error("--report reads the D3 controller and cannot be combined with --hand-only")
        if args.viewer:
            parser.error("--viewer is not supported with --hand-only")
    for name in ("publish_hz", "feedback_timeout", "state_timeout", "home_duration"):
        if not np.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    for name in ("position_deadband", "rotation_deadband", "ik_current_weight", "ik_home_weight"):
        if not np.isfinite(getattr(args, name)) or getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be non-negative")
    for name in ("rot_gain",):
        if not 0 < getattr(args, name) <= 1:
            parser.error(f"--{name.replace('_', '-')} must be in (0, 1]")
    if args.revo3_command_timeout_ms <= 0:
        parser.error("--revo3-command-timeout-ms must be positive")
    if not np.isfinite(args.revo3_rate_hz) or args.revo3_rate_hz <= 0:
        parser.error("--revo3-rate-hz must be finite and positive")
    if args.revo3_command_timeout_ms < int(np.ceil(1000.0 / args.revo3_rate_hz)):
        parser.error("--revo3-command-timeout-ms must be at least one Revo3 streaming period")
    for name in ("revo3_left_id", "revo3_right_id"):
        value = getattr(args, name)
        if value is not None and not 0 <= value <= 247:
            parser.error(f"--{name.replace('_', '-')} must be in 0..247")
    return args


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parse_args(argv)
    try:
        return run(args)
    except Exception as exc:
        LOG.error("Session aborted: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
