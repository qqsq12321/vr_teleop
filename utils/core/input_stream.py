"""Shared VR input polling for teleoperation entrypoints."""

from __future__ import annotations

from dataclasses import dataclass, field
import threading
import time

import numpy as np

from utils.adapters.input.quest3 import (
    make_socket,
    recv_latest_packet,
    parse_left_landmarks,
    parse_left_wrist_pose,
    parse_right_landmarks,
    parse_right_wrist_pose,
    pinch_distance_from_landmarks,
)


@dataclass
class InputPollResult:
    saw_valid_data: bool = False
    stop_requested: bool = False
    wrist_received_at: dict[str, float] = field(default_factory=dict)


class TeleopInputStream:
    """Own the selected VR input source and update arm controllers from it."""

    def __init__(self, args):
        self.args = args
        self.sock = None
        self.avp_input = None
        self.pico4_input = None
        # Pico 4 either streams bare-hand tracking (default) or controller
        # state; the controller path is the only one with a dead-man grip.
        self.pico4_input_mode = getattr(args, "pico4_input_mode", "hand")
        # Pico hand retargeting runs in its own tight thread (like AnyDex
        # teleop_real) instead of sharing the arm control loop, so the LP
        # filter is updated at a steady high rate independent of arm IK.
        self._hand_thread = None
        self._hand_thread_stop = threading.Event()
        self.hand_update_count = 0

        if args.input_source == "avp":
            from utils.adapters.input.avp import AVPInput

            self.avp_input = AVPInput(ip=args.avp_ip)
            print(f"  Input: Apple Vision Pro ({args.avp_ip})")
        elif args.input_source == "pico4":
            from utils.adapters.input.pico4 import Pico4

            self.pico4_input = Pico4(
                mode=args.pico4_mode,
                relay_host=args.pico4_relay_host,
                relay_port=args.pico4_relay_port,
                port=args.pico4_port,
                broadcast_port=args.pico4_broadcast_port,
            )
            detail = (
                "controller: grip = dead-man, trigger = gripper"
                if self.pico4_input_mode == "controller" else "bare-hand tracking"
            )
            print(f"  Input: Pico 4 ({args.pico4_mode}; {detail})")
        else:
            self.sock = make_socket(args.port)
            print(f"  Input: Quest 3 (UDP port {args.port})")

    def poll_arms(self, left_arm, right_arm, quest3_pose_converter, *, allow_stop_gesture: bool = False) -> InputPollResult:
        result = InputPollResult()

        if self.avp_input is not None:
            if not self.avp_input.poll():
                return result
            if allow_stop_gesture and self.avp_input.check_stop_gesture():
                result.stop_requested = True
                return result
            for arm, side in ((left_arm, "left"), (right_arm, "right")):
                if arm is None:
                    continue
                if arm.update_hand_from_mediapipe(self.avp_input.get_landmarks_mediapipe(side)):
                    result.saw_valid_data = True
                if arm.update_hand_from_pinch(self.avp_input.get_pinch_distance(side)):
                    result.saw_valid_data = True
                wrist = self.avp_input.get_wrist_pose(side)
                if wrist is not None:
                    arm.update_from_pose(*wrist)
                    result.wrist_received_at[side] = time.monotonic()
                    result.saw_valid_data = True
            return result

        if self.pico4_input is not None:
            if self.pico4_input_mode == "controller":
                return self._poll_pico4_controllers(
                    left_arm, right_arm, result, allow_stop_gesture
                )
            if allow_stop_gesture and self.pico4_input.check_stop_gesture():
                result.stop_requested = True
                return result
            self._ensure_pico4_hand_thread(left_arm, right_arm)
            for arm, side in ((left_arm, "left"), (right_arm, "right")):
                if arm is None:
                    continue
                if arm.update_hand_from_pinch(self.pico4_input.get_pinch_distance(side)):
                    result.saw_valid_data = True
                wrist, received_at = self.pico4_input.get_wrist_sample(side)
                if wrist is not None:
                    arm.update_from_pose(*wrist)
                    result.wrist_received_at[side] = received_at
                    result.saw_valid_data = True
            return result

        packet = recv_latest_packet(self.sock)
        if packet is None:
            return result
        message = packet.decode("utf-8", errors="ignore")
        for arm, side in ((left_arm, "left"), (right_arm, "right")):
            if arm is None:
                continue
            landmarks = parse_left_landmarks(message) if side == "left" else parse_right_landmarks(message)
            if arm.update_hand_from_raw_landmarks(landmarks):
                result.saw_valid_data = True
            if arm.update_hand_from_pinch(
                pinch_distance_from_landmarks(landmarks) if landmarks is not None else None
            ):
                result.saw_valid_data = True
            wrist_pose = parse_left_wrist_pose(message) if side == "left" else parse_right_wrist_pose(message)
            if wrist_pose is not None:
                robot_position, robot_quaternion = quest3_pose_converter(wrist_pose)
                arm.update_from_pose(robot_position, robot_quaternion)
                result.wrist_received_at[side] = time.monotonic()
                result.saw_valid_data = True
        return result

    def _ensure_pico4_hand_thread(self, left_arm, right_arm) -> None:
        if getattr(self, "_hand_thread", None) is not None or self.pico4_input is None:
            return
        active_sides = getattr(self, "hand_sides", None)
        arms = tuple(
            (arm, side) for arm, side in ((left_arm, "left"), (right_arm, "right"))
            if arm is not None and (active_sides is None or side in active_sides)
        )
        if not arms:
            return
        if getattr(self, "_hand_thread_stop", None) is None:
            self._hand_thread_stop = threading.Event()
        self._hand_thread = threading.Thread(
            target=self._pico4_hand_loop,
            args=(arms,),
            name="pico4-hand-retarget",
            daemon=True,
        )
        self._hand_thread.start()

    def _pico4_hand_loop(self, arms) -> None:
        # Mirror AnyDex teleop_real: keep re-solving the latest landmarks so
        # the retargeter's low-pass filter advances at a steady solver-limited
        # cadence (~150 Hz) instead of only when a new Pico frame arrives
        # (~90 Hz with gaps up to 40 ms), which made the hand feel laggy.
        while not self._hand_thread_stop.is_set():
            updated = False
            for arm, side in arms:
                points = self.pico4_input.get_landmarks_mediapipe(side)
                if points is None:
                    continue
                if arm.update_hand_from_mediapipe(points):
                    self.hand_update_count += 1
                    updated = True
            # Yield the GIL between solves: NLopt holds it for the whole
            # solve, which otherwise starves the arm loop (ik=60ms/loop).
            time.sleep(0.004)

    # Grip below this counts as released: the arm holds, and the next sample
    # re-anchors the tracker so re-gripping does not snap the arm.
    PICO4_GRIP_THRESHOLD = 0.1

    def _poll_pico4_controllers(self, left_arm, right_arm, result, allow_stop_gesture):
        """Drive the arms from Pico controller poses instead of hand tracking.

        Same convention as the RealMan controller entrypoint: the grip is a
        software dead-man switch, the menu button stops the session when the
        caller allows it, and the trigger drives a single-DOF gripper.
        """
        from utils.adapters.input.pico4 import transform_pico4_to_robot_pose

        for arm, side in ((left_arm, "left"), (right_arm, "right")):
            if arm is None:
                continue
            controller = self.pico4_input.get_controller(side)
            if controller is None:
                continue
            if allow_stop_gesture and controller.get("menuButton", False):
                result.stop_requested = True
                return result
            if float(controller.get("grip", 0.0)) <= self.PICO4_GRIP_THRESHOLD:
                arm.tracker.reset_input_reference()
                continue
            pose = controller["pose"]
            if pose.shape[0] < 7 or np.allclose(pose[:3], 0.0):
                continue
            arm.update_from_pose(*transform_pico4_to_robot_pose(pose[:3], pose[3:7]))
            arm.update_hand_from_trigger(float(controller.get("trigger", 0.0)))
            result.wrist_received_at[side] = controller["received_at"]
            result.saw_valid_data = True
        return result

    def get_pico4_head_pose(self):
        if self.pico4_input is None:
            return None
        return self.pico4_input.get_head_pose()

    def close(self) -> None:
        stop = getattr(self, "_hand_thread_stop", None)
        if stop is not None:
            stop.set()
        thread = getattr(self, "_hand_thread", None)
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        if self.sock is not None:
            self.sock.close()
        if self.pico4_input is not None:
            self.pico4_input.stop()
