"""Teleoperate simulated dual-arm + dual-hand robots via VR hand tracking.

Input sources (--input-source):
  quest3         Meta Quest 3 via UDP (default)
  avp            Apple Vision Pro via avp_stream / Tracking Streamer
  pico4          Pico 4 via relay / direct TCP

Examples:
    python example/teleop_sim.py --port 9000
    python example/teleop_sim.py --robot galbot --hand inspire --port 9000
    python example/teleop_sim.py --robot realman_rm75b --input-source pico4
    python example/teleop_sim.py --robot cvte --input-source avp
    python example/teleop_sim.py --input-source avp --avp-ip 192.168.1.100
    python example/teleop_sim.py --input-source pico4
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
sys.path.insert(1, str(_Path(__file__).resolve().parent.parent / "third_party" / "AnyDexRetarget"))

import argparse
import time
from pathlib import Path

import mujoco
import numpy as np
from mujoco import viewer

from utils.core.arm_controller import TeleopArmController
from utils.core.input_stream import TeleopInputStream
from utils.core.quaternion import (
    transform_vr_to_robot_pose,
)
from utils.robots.cvte_carm_d3 import CVTECArmD3Spec
from utils.robots.cvte_carm_d3_revo3 import CVTECArmD3Revo3Spec
from utils.robots.cvte_carm_d3_sharpa import CVTECArmD3SharpaSpec
from utils.robots.dexforce import DexForceSpec
from utils.robots.galbot import GalbotInspireSpec
from utils.robots.realman_rm75b import RealManRM75BInspireSpec
from utils.robots.realman_rm75b_l20 import RealManRM75BL20Spec
from utils.robots.realman_rm75b_single import (
    RealManRM75BSingleInspireSpec,
    RealManRM75BSingleSpec,
)

# ---------------------------------------------------------------------------
# Scene / config paths
# ---------------------------------------------------------------------------

_DEXFORCE_SPEC = DexForceSpec()
_GALBOT_SPEC = GalbotInspireSpec()
_REALMAN_RM75B_SPEC = RealManRM75BInspireSpec()
_REALMAN_RM75B_L20_SPEC = RealManRM75BL20Spec()
_REALMAN_RM75B_SINGLE_SPEC = RealManRM75BSingleSpec()
_REALMAN_RM75B_SINGLE_INSPIRE_SPEC = RealManRM75BSingleInspireSpec()
_CVTE_CARM_D3_SPEC = CVTECArmD3Spec()
_CVTE_CARM_D3_SHARPA_SPEC = CVTECArmD3SharpaSpec()
_CVTE_CARM_D3_REVO3_SPEC = CVTECArmD3Revo3Spec()


_DEFAULT_HANDS = {
    "dexforce": "linker_l20",
    "galbot": "inspire",
    "realman_rm75b": "inspire",
    "realman_rm75b_single": "none",
    "cvte": "gripper",
}
_HAND_ALIASES = {
    "inspire": "inspire",
    "inspire_rh56dfx": "inspire",
    "linker": "linker_l20",
    "linker_l20": "linker_l20",
    "gripper": "gripper",
    "sharpa": "sharpa",
    "sharpa_wave": "sharpa",
    "revo3": "revo3",
    "revo3_hand": "revo3",
    "brainco_revo3": "revo3",
    # Arm-only: teleoperation drives the flange and nothing beyond it.
    "none": "none",
}
_ROBOT_HAND_SPECS = {
    ("dexforce", "linker_l20"): _DEXFORCE_SPEC,
    ("galbot", "inspire"): _GALBOT_SPEC,
    ("realman_rm75b", "inspire"): _REALMAN_RM75B_SPEC,
    ("realman_rm75b", "linker_l20"): _REALMAN_RM75B_L20_SPEC,
    ("realman_rm75b_single", "none"): _REALMAN_RM75B_SINGLE_SPEC,
    ("realman_rm75b_single", "inspire"): _REALMAN_RM75B_SINGLE_INSPIRE_SPEC,
    ("cvte", "gripper"): _CVTE_CARM_D3_SPEC,
    ("cvte", "sharpa"): _CVTE_CARM_D3_SHARPA_SPEC,
    ("cvte", "revo3"): _CVTE_CARM_D3_REVO3_SPEC,
}
_ALL_SIDES = ("left", "right")


def _resolve_sides(spec, arm: str) -> tuple[str, ...]:
    """Pick the sides to drive, narrowed to what the spec actually has.

    ``--arm both`` on a single-arm spec means "every arm it has" rather than an
    error, so the default flag value stays usable without the caller knowing
    the robot's arm count.
    """
    spec_sides = tuple(getattr(spec, "sides", _ALL_SIDES))
    if arm == "both":
        return spec_sides
    if arm not in spec_sides:
        raise ValueError(
            f"Robot does not have a {arm} arm; available: {', '.join(spec_sides)}"
        )
    return (arm,)


def _normalize_hand(robot: str, hand: str | None) -> str:
    if hand is None:
        hand = _DEFAULT_HANDS[robot]
    normalized = _HAND_ALIASES.get(hand)
    if normalized is None:
        supported = ", ".join(sorted(set(_HAND_ALIASES)))
        raise ValueError(f"Unsupported hand '{hand}'. Supported hands: {supported}.")
    if (robot, normalized) not in _ROBOT_HAND_SPECS:
        supported = ", ".join(
            hand_name for robot_name, hand_name in sorted(_ROBOT_HAND_SPECS) if robot_name == robot
        )
        raise ValueError(f"Robot '{robot}' does not support hand '{normalized}'. Supported: {supported}.")
    return normalized


def _resolve_hand_config(args: argparse.Namespace, spec, side: str = "right") -> str | None:
    """Resolve the retarget config path; None when the end effector is not retargeted."""
    if args.hand_config:
        return args.hand_config
    path = spec.hand_config_path(args.input_source, side=side)
    return None if path is None else str(path)


def _hand_retarget_overrides(args: argparse.Namespace, spec, side: str = "right") -> dict | None:
    """Per-spec retarget config overrides; skipped when the user supplied a config."""
    if args.hand_config:
        return None
    method = getattr(spec, "hand_retarget_overrides", None)
    return None if method is None else method(args.input_source, side=side)


def _robot_label(args: argparse.Namespace) -> str:
    return f"{args.robot}+{args.hand}"


def _quest3_sim_pose_converter(wrist_pose):
    wrist_position = (wrist_pose[0], wrist_pose[1], wrist_pose[2])
    wrist_quaternion = (wrist_pose[3], wrist_pose[4], wrist_pose[5], wrist_pose[6])
    return transform_vr_to_robot_pose(wrist_position, wrist_quaternion)


# ---------------------------------------------------------------------------
# Initial pose helpers
# ---------------------------------------------------------------------------


def _write_joint_qpos(model: mujoco.MjModel, data: mujoco.MjData, names: tuple[str, ...], values) -> None:
    for name, value in zip(names, values):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid == -1:
            raise ValueError(f"Joint '{name}' not found.")
        data.qpos[model.jnt_qposadr[jid]] = float(value)


def _joint_id_map(model: mujoco.MjModel, names: tuple[str, ...] | list[str]) -> dict[str, int]:
    return {name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in names}


def _set_clamped_joint_qpos(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    joint_ids: dict[str, int],
    joint_name: str,
    value: float,
) -> None:
    jid = joint_ids.get(joint_name, -1)
    if jid == -1:
        return
    lo, hi = model.jnt_range[jid]
    data.qpos[model.jnt_qposadr[jid]] = float(np.clip(value, lo, hi))


def _set_clamped_joint_target(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    args: argparse.Namespace,
    joint_ids: dict[str, int],
    joint_name: str,
    value: float,
) -> None:
    jid = joint_ids.get(joint_name, -1)
    if jid == -1:
        return
    lo, hi = model.jnt_range[jid]
    value = float(np.clip(value, lo, hi))
    if args.control_mode == "ctrl":
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, joint_name)
        if aid != -1:
            ctrl_lo, ctrl_hi = model.actuator_ctrlrange[aid]
            data.ctrl[aid] = float(np.clip(value, ctrl_lo, ctrl_hi))
            return
    data.qpos[model.jnt_qposadr[jid]] = value


def _apply_pico4_head_torso(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    args: argparse.Namespace,
    spec,
    torso_joints: dict[str, int],
    yaw: float,
    pitch: float,
    t: float,
) -> None:
    def _set(m, d, joints, name, value):
        _set_clamped_joint_target(m, d, args, joints, name, value)

    spec.apply_head_torso(model, data, _set, torso_joints, yaw, pitch, t)


def _apply_initial_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    spec=None,
    sides: tuple[str, ...] = _ALL_SIDES,
) -> None:
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    if key_id != -1:
        mujoco.mj_resetDataKeyframe(model, data, key_id)
    if spec is not None:
        if spec.torso_joint_names:
            _write_joint_qpos(model, data, spec.torso_joint_names, spec.torso_home_qpos)
        if spec.head_joint_names:
            _write_joint_qpos(model, data, spec.head_joint_names, spec.head_home_qpos)
        for side in sides:
            _write_joint_qpos(model, data, spec.arm_joint_names(side), spec.arm_home_qpos(side))
    mujoco.mj_forward(model, data)


# ---------------------------------------------------------------------------
# Bimanual simulation loop
# ---------------------------------------------------------------------------


def _controller_kwargs(spec, side: str, robot_label: str) -> dict:
    return {
        "robot_label": robot_label,
        "home_qpos": spec.arm_home_qpos(side),
        "arm_joint_names": spec.arm_joint_names(side),
        "hand_joint_names": spec.hand_joint_names(side),
        "ee_body_name": spec.ee_body_name(side),
        "base_body_name": spec.base_body_name,
        "hand_qpos_mapping": spec.hand_qpos_mapping,
    }


# Same avoidance settings as the single-arm real entrypoint, so what the sim
# shows is what the hardware will do.
_COLLISION_INFLUENCE_M = 0.05
_COLLISION_MARGIN_M = 0.005
_JOINT_LIMIT_MARGIN_RAD = 0.05


def _collision_kwargs(model, spec) -> dict:
    """Self- and floor-collision avoidance for robots that declare capsules.

    Only the single-arm RM75-B opts in; every other robot's IK is unchanged.
    """
    chain = getattr(spec, "collision_chain", None)
    if not chain:
        return {}
    from utils.core.capsule_collision import CapsuleSet

    return {
        "collision": CapsuleSet(
            model, chain, hand=getattr(spec, "collision_hand", None),
            influence=_COLLISION_INFLUENCE_M, margin=_COLLISION_MARGIN_M,
            floor_z=getattr(spec, "collision_floor_z", None),
        ),
        "joint_limit_margin": _JOINT_LIMIT_MARGIN_RAD,
    }


def _run_bimanual(args: argparse.Namespace) -> None:
    spec = _ROBOT_HAND_SPECS[(args.robot, args.hand)]
    robot_label = _robot_label(args)
    if args.scene is None:
        xml_path = Path(spec.scene_path).expanduser().resolve()
    else:
        xml_path = Path(args.scene).expanduser().resolve()
    print(f"Loading {robot_label} scene from: {xml_path}")
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    ik_data = mujoco.MjData(model)

    sides = _resolve_sides(spec, getattr(args, "arm", "both"))
    _apply_initial_pose(model, data, spec, sides)
    if model.nu:
        key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
        if key_id != -1 and model.key_ctrl.shape[0] > key_id:
            data.ctrl[:] = model.key_ctrl[key_id]
        else:
            data.ctrl[: min(model.nu, model.nq)] = data.qpos[: min(model.nu, model.nq)]

    arms = {
        side: TeleopArmController(
            model,
            data,
            ik_data,
            side,
            args,
            hand_config=_resolve_hand_config(args, spec, side=side),
            hand_retarget_overrides=_hand_retarget_overrides(args, spec, side=side),
            hand_type=spec.hand_type,
            **_controller_kwargs(spec, side, robot_label),
            **_collision_kwargs(model, spec),
        )
        for side in sides
    }

    input_stream = TeleopInputStream(args)

    _torso_joints = _joint_id_map(model, spec.torso_joint_names + spec.head_joint_names)
    _head_zero_q = [None]  # 用列表包装，loop 内可赋值
    _head_zero_y = [None]  # HMD 初始高度（Pico Y 轴）
    _last_head_pose_time = [0.0]

    last_log_time = time.time()

    with viewer.launch_passive(model, data) as vis:
        vis.cam.azimuth = model.vis.global_.azimuth
        vis.cam.elevation = model.vis.global_.elevation
        vis.cam.distance = model.stat.extent * 1.5
        vis.cam.lookat[:] = model.stat.center
        physics_accumulator = 0.0
        last_physics_time = time.perf_counter()

        while vis.is_running():
            loop_start = time.time()

            poll = input_stream.poll_arms(
                arms.get("left"), arms.get("right"), _quest3_sim_pose_converter,
                allow_stop_gesture=True,
            )
            if poll.stop_requested:
                print("Stop requested from the input device.", flush=True)
                break
            if input_stream.pico4_input is not None:
                # Head pose → 躯干/颈部
                head_raw = input_stream.get_pico4_head_pose()
                if head_raw is not None:
                    _last_head_pose_time[0] = time.monotonic()
                    qx, qy, qz, qw = head_raw[3], head_raw[4], head_raw[5], head_raw[6]
                    q_cur = np.array([qw, qx, qy, qz])  # [w,x,y,z]
                    head_y = float(head_raw[1])  # Pico Y 轴 = 高度（向上为正）
                    if _head_zero_q[0] is None:
                        _head_zero_q[0] = q_cur.copy()
                        _head_zero_y[0] = head_y
                    # q_cal = q_cur * q_zero^(-1)，得到相对初始姿态的旋转
                    q0 = _head_zero_q[0]
                    q_zero_inv = np.array([q0[0], -q0[1], -q0[2], -q0[3]])
                    def _qmul(a, b):
                        w = a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3]
                        x = a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2]
                        y = a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1]
                        z = a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0]
                        n = np.sqrt(w*w+x*x+y*y+z*z)
                        return np.array([w,x,y,z]) / n if n > 1e-8 else np.array([1.,0,0,0])
                    q = _qmul(q_cur, q_zero_inv)
                    qw, qx, qy, qz = q[0], q[1], q[2], q[3]
                    # Pico OpenXR: X右 Y上 Z后
                    # yaw:  绕 Y 轴，左转为正
                    yaw   =  np.arctan2(2*(qy*qw + qx*qz), 1 - 2*(qx*qx + qy*qy))
                    # pitch: 绕 X 轴，低头为负（Pico），取反使低头为正（和机器人一致）
                    pitch =  np.arctan2(2*(qx*qw - qy*qz), 1 - 2*(qx*qx + qz*qz))
                    # 高度：HMD Y 轴相对初始值的变化（站起为正，蹲下为负）
                    dy = float(np.clip((_head_zero_y[0] - head_y), -0.3, 0.3))
                    t = dy / 0.3  # -1~1，蹲下为正
                    _apply_pico4_head_torso(
                        model,
                        data,
                        args,
                        spec,
                        _torso_joints,
                        yaw,
                        pitch,
                        t,
                    )
                elif _last_head_pose_time[0] > 0.0 and time.monotonic() - _last_head_pose_time[0] > 0.5:
                    _head_zero_q[0] = None
                    _head_zero_y[0] = None
                    _last_head_pose_time[0] = 0.0

            solved = {side: arm.step_ik() for side, arm in arms.items()}
            if args.control_mode == "ctrl":
                now_perf = time.perf_counter()
                physics_accumulator += min(now_perf - last_physics_time, args.max_physics_dt)
                last_physics_time = now_perf

                for side, arm in arms.items():
                    arm.apply_ctrl(solved[side])
                step_count = min(
                    args.max_physics_steps,
                    int(physics_accumulator / model.opt.timestep),
                )
                if step_count > 0:
                    for _ in range(step_count):
                        mujoco.mj_step(model, data)
                    physics_accumulator -= step_count * model.opt.timestep
                else:
                    mujoco.mj_forward(model, data)
            else:
                for side, arm in arms.items():
                    arm.apply_qpos(solved[side])
                mujoco.mj_forward(model, data)
            vis.sync()

            now = time.time()
            if now - last_log_time > 1.0:
                print(
                    " ".join(
                        f"{side[0].upper()} resid: {arm.latest_residual}"
                        for side, arm in arms.items()
                    )
                )
                last_log_time = now

            sleep_time = model.opt.timestep - (time.time() - loop_start)
            if sleep_time > 0:
                time.sleep(sleep_time)
    input_stream.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simulate dual-arm teleoperation with VR hand tracking.",
    )
    parser.add_argument(
        "--robot",
        default="dexforce",
        choices=sorted(_DEFAULT_HANDS),
        help=(
            "Robot body to teleoperate: dexforce (default), galbot, "
            "realman_rm75b, realman_rm75b_single (one floor-mounted arm, no "
            "end effector), or cvte (CVTE CARM D3)."
        ),
    )
    parser.add_argument(
        "--hand",
        default=None,
        choices=sorted(_HAND_ALIASES),
        help=(
            "Dexterous hand/end-effector: defaults to linker_l20 for dexforce, "
            "inspire for galbot/realman_rm75b, gripper for cvte "
            "(a single-DOF parallel gripper driven by VR pinch distance, not "
            "AnyDexRetarget), and none for realman_rm75b_single (arm only). "
            "realman_rm75b also accepts linker_l20; realman_rm75b_single also "
            "accepts inspire; cvte also accepts sharpa (Sharpa Wave pair) "
            "and revo3 (BrainCo Revo3 pair), both retargeted through "
            "AnyDexRetarget."
        ),
    )
    parser.add_argument(
        "--arm",
        default="both",
        choices=("left", "right", "both"),
        help=(
            "Arm selection (default: both). On a single-arm robot 'both' "
            "resolves to the only arm it has, and naming the absent side is "
            "an error."
        ),
    )
    parser.add_argument(
        "--scene",
        default=None,
        help="Override scene XML/URDF path. Defaults to the selected robot scene.",
    )
    parser.add_argument(
        "--control-mode",
        default="qpos",
        choices=["qpos", "ctrl"],
        help="qpos directly sets IK results; ctrl drives position actuators through MuJoCo physics.",
    )
    parser.add_argument(
        "--max-physics-steps",
        type=int,
        default=20,
        help="Maximum MuJoCo substeps per viewer loop in --control-mode ctrl.",
    )
    parser.add_argument(
        "--max-physics-dt",
        type=float,
        default=0.05,
        help="Maximum wall-clock time accumulated per loop for ctrl-mode physics catch-up.",
    )
    parser.add_argument("--port", type=int, default=9000, help="UDP port to listen on.")
    parser.add_argument(
        "--hand-config",
        default=None,
        help="Path to the hand retargeter YAML config.",
    )
    parser.add_argument(
        "--position-scale",
        type=float,
        default=1.0,
        help="Scale for wrist position residuals (1.0 = 1:1 hand-to-robot translation).",
    )
    parser.add_argument(
        "--ema-alpha",
        type=float,
        default=0.4,
        help="EMA smoothing factor for wrist residuals (0-1).",
    )
    parser.add_argument(
        "--rot-weight",
        type=float,
        default=1.0,
        help="Weight for orientation error in IK.",
    )
    parser.add_argument(
        "--ik-damping",
        type=float,
        default=1e-3,
        help="Damping factor for IK solver.",
    )
    parser.add_argument(
        "--ik-current-weight",
        type=float,
        default=None,
        help="Weight for penalizing deviation from current pose in IK "
             "(default 0.01 for cvte, as on the real D3; 0.1 otherwise).",
    )
    parser.add_argument(
        "--input-source",
        default="quest3",
        choices=["quest3", "avp", "pico4"],
        help="Input device: quest3 (UDP, default), avp (Vision Pro), or pico4.",
    )
    parser.add_argument(
        "--avp-ip",
        default="192.168.1.100",
        help="Apple Vision Pro IP address (used with --input-source avp).",
    )
    parser.add_argument(
        "--pico4-mode",
        default="relay",
        choices=["relay", "direct"],
        help="Pico 4 input mode: relay daemon (default) or direct TCP server.",
    )
    parser.add_argument(
        "--pico4-port",
        type=int,
        default=63901,
        help="Pico 4 direct-mode TCP listen port.",
    )
    parser.add_argument(
        "--pico4-relay-host",
        default="127.0.0.1",
        help="Pico 4 relay daemon host.",
    )
    parser.add_argument(
        "--pico4-relay-port",
        type=int,
        default=63902,
        help="Pico 4 relay daemon port.",
    )
    parser.add_argument(
        "--pico4-broadcast-port",
        type=int,
        default=29888,
        help="Pico 4 direct-mode UDP broadcast port.",
    )
    parser.add_argument(
        "--pico4-input-mode",
        default="hand",
        choices=["hand", "controller"],
        help="Pico 4 input: bare-hand tracking (default) or controllers "
             "(grip = dead-man switch, trigger = gripper).",
    )
    args = parser.parse_args()
    try:
        args.hand = _normalize_hand(args.robot, args.hand)
    except ValueError as exc:
        parser.error(str(exc))
    if args.ik_current_weight is None:
        args.ik_current_weight = 0.01 if args.robot == "cvte" else 0.1

    _run_bimanual(args)


if __name__ == "__main__":
    main()
