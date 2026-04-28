from __future__ import annotations

import argparse
import json
import select
import sys
import termios
import tty
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
import rclpy
from ament_index_python.packages import get_package_share_directory
from humanoid_mpc_msgs.msg import MpcMotionReference
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.utilities import remove_ros_args
from unitree_hg.msg import IMUState, LowCmd, LowState

from huro_py.crc_hg import Crc

G1_NUM_MOTOR = 29
WORLD_GRAVITY = np.array([0.0, 0.0, -1.0], dtype=np.float64)
SUPPORTED_MOTION_COMMAND_CLASS = "JointRefAnchorRpMotionCommand"
REFERENCE_TOPIC = "/g1/mpc_motion_reference"
STARTUP_ROOT_HEIGHT = 0.790
STARTUP_BLEND_DURATION_S = 5.0
REFERENCE_QOS = QoSProfile(
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
    reliability=ReliabilityPolicy.BEST_EFFORT,
)

HARDWARE_JOINT_NAMES = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

STARTUP_JOINT_POS = np.array(
    [
        -0.030609036827073145,
        0.0001390289401815205,
        -9.46811952226354e-08,
        0.11359839288786,
        -0.08208877122940544,
        -0.00013721949461715098,
        -0.030644680516528217,
        0.00013902876251426085,
        -9.952384493630202e-08,
        0.11365221462393911,
        -0.08210694927636364,
        -0.00013721930097895427,
        -1.383812389952966e-06,
        -6.980821112189955e-07,
        -2.0251102287742177e-05,
        -0.0022980619125554094,
        0.0007055780241195358,
        0.00012839083083595023,
        -0.011840899699901493,
        -0.0007087259900159337,
        0.015281550813572554,
        0.0005046146306529945,
        -0.002300084620487825,
        -0.0007027335296008852,
        -0.0001234414156779039,
        -0.01184191053602009,
        0.0007038116866380431,
        0.015284487932483963,
        -0.000507496293348583,
    ],
    dtype=np.float64,
)


def _csv(value: str, cast=str) -> list:
    if not value:
        return []
    return [cast(part.strip()) for part in value.split(",")]


def _expand_vector(values: list[float], size: int, *, name: str) -> np.ndarray:
    if not values:
        raise ValueError(f"Missing values for `{name}`.")
    if len(values) == 1:
        values = values * size
    vector = np.asarray(values, dtype=np.float64)
    if vector.shape != (size,):
        raise ValueError(f"`{name}` expected shape ({size},), got {vector.shape}.")
    return vector


def _parse_scalar_int(value: str, *, key: str) -> int:
    try:
        return int(value)
    except ValueError:
        parsed = _csv(value, int)
        if len(parsed) != 1:
            raise ValueError(f"Expected scalar integer for `{key}`, got `{value}`.")
        return int(parsed[0])


def _quat_normalize(q: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(q)
    if norm < 1.0e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / norm


def _quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def _quat_mul(q0: np.ndarray, q1: np.ndarray) -> np.ndarray:
    w0, x0, y0, z0 = q0
    w1, x1, y1, z1 = q1
    return np.array(
        (
            w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1,
            w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1,
            w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1,
            w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1,
        ),
        dtype=np.float64,
    )


def quat_rotate_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    q = _quat_normalize(np.asarray(q, dtype=np.float64))
    qv = np.array([0.0, v[0], v[1], v[2]], dtype=np.float64)
    return _quat_mul(_quat_mul(_quat_conj(q), qv), q)[1:]


@dataclass(frozen=True)
class ObsTerm:
    name: str
    flat_dim: int
    history_length: int

    @property
    def step_dim(self) -> int:
        if self.history_length <= 0:
            return self.flat_dim
        if self.flat_dim % self.history_length != 0:
            raise ValueError(
                f"Observation term `{self.name}` has flat_dim={self.flat_dim} and "
                f"history_length={self.history_length}, which do not divide cleanly."
            )
        return self.flat_dim // self.history_length


@dataclass(frozen=True)
class PolicySpec:
    control_dt: float
    joint_names: tuple[str, ...]
    default_joint_pos: np.ndarray
    joint_stiffness: np.ndarray
    joint_damping: np.ndarray
    action_semantics: str
    action_dim: int
    action_target_names: tuple[str, ...]
    action_scale: np.ndarray
    action_offset: np.ndarray
    observation_dim: int
    observation_terms: tuple[ObsTerm, ...]
    motion_command_class: str
    motion_command_representation: str
    motion_command_dim: int

    @classmethod
    def from_ort_session(cls, session: ort.InferenceSession) -> "PolicySpec":
        metadata = dict(session.get_modelmeta().custom_metadata_map)

        def require(key: str) -> str:
            if key not in metadata:
                raise KeyError(
                    f"Missing ONNX metadata key `{key}`. "
                    "Export the policy with the current ONNX exporter."
                )
            return metadata[key]

        action_dim = _parse_scalar_int(require("action_dim"), key="action_dim")
        joint_names = tuple(_csv(require("joint_names")))
        observation_terms = tuple(
            ObsTerm(
                name=str(entry["name"]),
                flat_dim=int(entry["flat_dim"]),
                history_length=int(entry["history_length"]),
            )
            for entry in json.loads(require("observation_terms_layout"))
        )
        return cls(
            control_dt=float(require("control_dt")),
            joint_names=joint_names,
            default_joint_pos=np.asarray(
                _csv(require("default_joint_pos"), float), dtype=np.float64
            ),
            joint_stiffness=np.asarray(
                _csv(require("joint_stiffness"), float), dtype=np.float64
            ),
            joint_damping=np.asarray(
                _csv(require("joint_damping"), float), dtype=np.float64
            ),
            action_semantics=require("action_semantics"),
            action_dim=action_dim,
            action_target_names=tuple(_csv(require("action_target_names"))),
            action_scale=_expand_vector(
                _csv(require("action_scale"), float),
                action_dim,
                name="action_scale",
            ),
            action_offset=_expand_vector(
                _csv(metadata.get("action_offset", "0.0"), float),
                action_dim,
                name="action_offset",
            ),
            observation_dim=_parse_scalar_int(
                require("observation_dim"), key="observation_dim"
            ),
            observation_terms=observation_terms,
            motion_command_class=require("motion_command_class"),
            motion_command_representation=metadata.get(
                "motion_command_representation_name", "default"
            ),
            motion_command_dim=_parse_scalar_int(
                metadata.get("motion_command_dim", "0"), key="motion_command_dim"
            ),
        )

    def validate(self) -> None:
        num_joints = len(self.joint_names)
        if num_joints != G1_NUM_MOTOR:
            raise ValueError(
                f"This deploy app expects a 29-DOF G1 policy, got {num_joints} joints."
            )
        if self.default_joint_pos.shape != (num_joints,):
            raise ValueError(
                f"default_joint_pos shape {self.default_joint_pos.shape} does not "
                f"match num_joints={num_joints}."
            )
        if self.joint_stiffness.shape != (num_joints,):
            raise ValueError(
                f"joint_stiffness shape {self.joint_stiffness.shape} does not match "
                f"num_joints={num_joints}."
            )
        if self.joint_damping.shape != (num_joints,):
            raise ValueError(
                f"joint_damping shape {self.joint_damping.shape} does not match "
                f"num_joints={num_joints}."
            )
        if self.motion_command_representation != "default":
            raise ValueError(
                "This deploy app only supports the default motion command representation."
            )
        if self.motion_command_class != SUPPORTED_MOTION_COMMAND_CLASS:
            raise NotImplementedError(
                f"This deploy app supports only `{SUPPORTED_MOTION_COMMAND_CLASS}`, "
                f"got `{self.motion_command_class}`."
            )
        expected_command_dim = 2 * num_joints + 6
        if self.motion_command_dim != expected_command_dim:
            raise ValueError(
                f"motion_command_dim={self.motion_command_dim} does not match expected "
                f"dim={expected_command_dim}."
            )
        if self.action_semantics not in {
            "residual_joint_position",
            "joint_position",
        }:
            raise NotImplementedError(
                "This deploy app currently supports only `residual_joint_position` "
                f"and `joint_position`, got `{self.action_semantics}`."
            )
        if len(self.action_target_names) != self.action_dim:
            raise ValueError(
                f"Expected action_target_names to have length {self.action_dim}, got "
                f"{len(self.action_target_names)}."
            )

class MpcGuidedGmtTeleop(Node):
    def __init__(self, args: argparse.Namespace):
        super().__init__("mpc_guided_gmt_teleop")

        self.mode_machine = 0
        self.motors_on = 1
        self.lowstate_received = False
        self._waiting_for_lowstate_logged = False
        self._reference_missing_logged = False
        self._stdin_fd: int | None = None
        self._stdin_termios: list | None = None
        self._keyboard_enabled = False
        self._startup_blend_t0_s: float | None = None
        self._startup_joint_pos_initial: np.ndarray | None = None

        self._hardware_joint_to_index = {
            name: idx for idx, name in enumerate(HARDWARE_JOINT_NAMES)
        }

        self._ort_sess = ort.InferenceSession(
            str(args.onnx_path),
            sess_options=ort.SessionOptions(),
            providers=["CPUExecutionProvider"],
        )
        self._input_name = self._ort_sess.get_inputs()[0].name
        self._output_name = self._ort_sess.get_outputs()[0].name
        self.spec = PolicySpec.from_ort_session(self._ort_sess)
        self.spec.validate()
        self._validate_policy_against_hardware()

        self.control_dt = self.spec.control_dt
        self._policy_joint_hw_indices = self._hardware_indices(self.spec.joint_names)
        self._target_hw_indices = self._hardware_indices(self.spec.action_target_names)
        self._target_reference_joint_indices = np.asarray(
            [self.spec.joint_names.index(name) for name in self.spec.action_target_names],
            dtype=np.int32,
        )

        self.joint_positions_hw = np.zeros(G1_NUM_MOTOR, dtype=np.float64)
        self.joint_velocities_hw = np.zeros(G1_NUM_MOTOR, dtype=np.float64)
        self.default_joint_pos_hw = np.zeros(G1_NUM_MOTOR, dtype=np.float64)
        self.joint_stiffness_hw = np.zeros(G1_NUM_MOTOR, dtype=np.float64)
        self.joint_damping_hw = np.zeros(G1_NUM_MOTOR, dtype=np.float64)
        self.default_joint_pos_hw[self._policy_joint_hw_indices] = self.spec.default_joint_pos
        self.joint_stiffness_hw[self._policy_joint_hw_indices] = self.spec.joint_stiffness
        self.joint_damping_hw[self._policy_joint_hw_indices] = self.spec.joint_damping

        self.imu = IMUState()
        self.actions = np.zeros(self.spec.action_dim, dtype=np.float32)
        self.obs_history: dict[str, np.ndarray] = {}
        self.startup_motion_cmd = self._motion_command_from_reference_components(
            joint_pos=STARTUP_JOINT_POS,
            joint_vel=np.zeros_like(STARTUP_JOINT_POS, dtype=np.float64),
            root_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            root_lin_vel_w=np.zeros(3, dtype=np.float64),
            root_ang_vel_w=np.zeros(3, dtype=np.float64),
            root_height_w=STARTUP_ROOT_HEIGHT,
        )
        self.latest_reference: np.ndarray | None = None

        self.lowcmd_pub = self.create_publisher(LowCmd, "/lowcmd", 10)
        self.lowstate_sub = self.create_subscription(
            LowState, "/lowstate", self.low_state_handler, 10
        )
        self.reference_sub = self.create_subscription(
            MpcMotionReference,
            REFERENCE_TOPIC,
            self.reference_handler,
            REFERENCE_QOS,
        )
        self._setup_keyboard()
        self.timer = self.create_timer(self.control_dt, self.control)

        self.get_logger().info(
            "Loaded MPC-guided GMT policy: "
            f"{args.onnx_path} | command={self.spec.motion_command_class} | "
            f"control_dt={self.control_dt:.4f}s | obs_dim={self.spec.observation_dim} | "
            f"action_dim={self.spec.action_dim} | ref_topic={REFERENCE_TOPIC}"
        )
        if self._keyboard_enabled:
            self.get_logger().info("Keyboard enabled: press `x` to disable the motors.")

    def _validate_policy_against_hardware(self) -> None:
        unknown_joint_names = sorted(
            set(self.spec.joint_names) - set(self._hardware_joint_to_index)
        )
        if unknown_joint_names:
            raise ValueError(
                "Policy references joints that this G1 deploy app does not know: "
                f"{unknown_joint_names}."
            )
        unknown_action_targets = sorted(
            set(self.spec.action_target_names) - set(self._hardware_joint_to_index)
        )
        if unknown_action_targets:
            raise ValueError(
                "Policy action targets are unknown to this G1 deploy app: "
                f"{unknown_action_targets}."
            )

    def control(self) -> None:
        self._poll_keyboard()
        if not self.lowstate_received:
            self._log_waiting_for_lowstate()
            return

        reference_motion_cmd = self._active_reference()
        terms = self._term_values(reference_motion_cmd)
        self._append_history(terms)
        obs = self._build_observation(terms)
        raw_action = self._get_raw_action(obs)
        desired_q_hw = self._desired_positions_from_action(raw_action, reference_motion_cmd)
        self.actions = raw_action.astype(np.float32, copy=True)

        low_cmd = LowCmd()
        low_cmd.mode_pr = 0
        low_cmd.mode_machine = self.mode_machine
        self._fill_low_cmd(low_cmd, desired_q_hw)
        low_cmd.crc = Crc(low_cmd)
        self.lowcmd_pub.publish(low_cmd)

    def reference_handler(self, msg: MpcMotionReference) -> None:
        try:
            self.latest_reference = self._motion_command_from_msg(msg)
            self._reference_missing_logged = False
        except Exception as exc:
            self.get_logger().error(f"Rejected motion reference message: {exc}")

    def _motion_command_from_msg(self, msg: MpcMotionReference) -> np.ndarray:
        if len(msg.motion_cmd) != 0:
            motion_cmd = np.asarray(msg.motion_cmd, dtype=np.float32)
            if motion_cmd.shape != (self.spec.motion_command_dim,):
                raise ValueError(
                    f"`motion_cmd` has shape {motion_cmd.shape}, expected "
                    f"({self.spec.motion_command_dim},)."
                )
            return motion_cmd

        joint_pos = self._ordered_joint_vector(
            msg.joint_names,
            msg.joint_pos,
            name="joint_pos",
        )
        joint_vel = self._ordered_joint_vector(
            msg.joint_names,
            msg.joint_vel,
            name="joint_vel",
        )
        return self._motion_command_from_reference_components(
            joint_pos=joint_pos,
            joint_vel=joint_vel,
            root_quat_wxyz=_quat_normalize(
                np.array(
                    [
                        msg.root_pose_w.orientation.w,
                        msg.root_pose_w.orientation.x,
                        msg.root_pose_w.orientation.y,
                        msg.root_pose_w.orientation.z,
                    ],
                    dtype=np.float64,
                )
            ),
            root_lin_vel_w=np.array(
                [
                    msg.root_twist_w.linear.x,
                    msg.root_twist_w.linear.y,
                    msg.root_twist_w.linear.z,
                ],
                dtype=np.float64,
            ),
            root_ang_vel_w=np.array(
                [
                    msg.root_twist_w.angular.x,
                    msg.root_twist_w.angular.y,
                    msg.root_twist_w.angular.z,
                ],
                dtype=np.float64,
            ),
            root_height_w=float(msg.root_pose_w.position.z),
        )

    def _ordered_joint_vector(
        self,
        joint_names: list[str],
        values: list[float],
        *,
        name: str,
    ) -> np.ndarray:
        raw = np.asarray(values, dtype=np.float64)
        if raw.shape != (len(self.spec.joint_names),):
            raise ValueError(
                f"`{name}` has shape {raw.shape}, expected "
                f"({len(self.spec.joint_names)},)."
            )
        if not joint_names:
            return raw
        if len(joint_names) != len(self.spec.joint_names):
            raise ValueError(
                f"`joint_names` length {len(joint_names)} does not match policy joint "
                f"count {len(self.spec.joint_names)}."
            )
        name_to_index = {joint_name: idx for idx, joint_name in enumerate(joint_names)}
        missing = [joint_name for joint_name in self.spec.joint_names if joint_name not in name_to_index]
        if missing:
            raise ValueError(f"Missing joints in message: {missing}.")
        return np.asarray([raw[name_to_index[joint_name]] for joint_name in self.spec.joint_names])

    def _active_reference(self) -> np.ndarray:
        if self._startup_blend_alpha() < 1.0:
            return self._startup_motion_cmd()
        if self.latest_reference is not None:
            return self.latest_reference
        if not self._reference_missing_logged:
            self.get_logger().warn(
                f"No motion reference received yet on `{REFERENCE_TOPIC}`. "
                "Using the startup reference."
            )
            self._reference_missing_logged = True
        return self.startup_motion_cmd

    def _startup_motion_cmd(self) -> np.ndarray:
        alpha = self._startup_blend_alpha()
        if alpha >= 1.0:
            return self.startup_motion_cmd
        if self._startup_joint_pos_initial is None:
            return self.startup_motion_cmd
        joint_pos = (
            (1.0 - alpha) * self._startup_joint_pos_initial
            + alpha * STARTUP_JOINT_POS
        )
        return self._motion_command_from_reference_components(
            joint_pos=joint_pos,
            joint_vel=np.zeros_like(joint_pos, dtype=np.float64),
            root_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            root_lin_vel_w=np.zeros(3, dtype=np.float64),
            root_ang_vel_w=np.zeros(3, dtype=np.float64),
            root_height_w=STARTUP_ROOT_HEIGHT,
        )

    def _startup_blend_alpha(self) -> float:
        if self._startup_blend_t0_s is None:
            return 1.0
        elapsed_s = (
            self.get_clock().now().nanoseconds * 1.0e-9 - self._startup_blend_t0_s
        )
        return float(np.clip(elapsed_s / STARTUP_BLEND_DURATION_S, 0.0, 1.0))

    def _fill_low_cmd(self, low_cmd: LowCmd, desired_q_hw: np.ndarray) -> None:
        for idx in range(G1_NUM_MOTOR):
            cmd = low_cmd.motor_cmd[idx]
            cmd.mode = self.motors_on
            cmd.q = float(desired_q_hw[idx])
            cmd.dq = 0.0
            cmd.tau = 0.0
            cmd.kp = float(self.joint_stiffness_hw[idx])
            cmd.kd = float(self.joint_damping_hw[idx])

    def _desired_positions_from_action(
        self,
        raw_action: np.ndarray,
        reference_motion_cmd: np.ndarray,
    ) -> np.ndarray:
        processed = (
            raw_action.astype(np.float64) * self.spec.action_scale + self.spec.action_offset
        )
        reference_joint_pos = reference_motion_cmd[: len(self.spec.joint_names)].astype(
            np.float64, copy=False
        )
        desired_q_hw = self.default_joint_pos_hw.copy()
        desired_q_hw[self._policy_joint_hw_indices] = reference_joint_pos
        if self.spec.action_semantics == "residual_joint_position":
            desired_q_hw[self._target_hw_indices] = (
                reference_joint_pos[self._target_reference_joint_indices] + processed
            )
        else:
            desired_q_hw[self._target_hw_indices] = processed
        return desired_q_hw

    def _motion_command_from_reference_components(
        self,
        *,
        joint_pos: np.ndarray,
        joint_vel: np.ndarray,
        root_quat_wxyz: np.ndarray,
        root_lin_vel_w: np.ndarray,
        root_ang_vel_w: np.ndarray,
        root_height_w: float,
    ) -> np.ndarray:
        anchor_lin_vel_b = quat_rotate_inverse(root_quat_wxyz, root_lin_vel_w)
        anchor_ang_vel_b = quat_rotate_inverse(root_quat_wxyz, root_ang_vel_w)
        q = root_quat_wxyz
        w, x, y, z = q
        roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
        pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
        return np.concatenate(
            (
                np.asarray(joint_pos, dtype=np.float64),
                np.asarray(joint_vel, dtype=np.float64),
                anchor_lin_vel_b[:2],
                anchor_ang_vel_b[2:3],
                np.asarray([root_height_w], dtype=np.float64),
                np.asarray([roll, pitch], dtype=np.float64),
            )
        ).astype(np.float32)

    def _term_values(self, reference_motion_cmd: np.ndarray) -> dict[str, np.ndarray]:
        quat = np.array(
            [
                self.imu.quaternion[0],
                self.imu.quaternion[1],
                self.imu.quaternion[2],
                self.imu.quaternion[3],
            ],
            dtype=np.float64,
        )
        joint_pos = self.joint_positions_hw[self._policy_joint_hw_indices]
        joint_vel = self.joint_velocities_hw[self._policy_joint_hw_indices]
        return {
            "command": reference_motion_cmd.astype(np.float32, copy=False),
            "base_ang_vel": np.array(
                [
                    self.imu.gyroscope[0],
                    self.imu.gyroscope[1],
                    self.imu.gyroscope[2],
                ],
                dtype=np.float32,
            ),
            "projected_gravity": quat_rotate_inverse(quat, WORLD_GRAVITY).astype(np.float32),
            "joint_pos": (joint_pos - self.spec.default_joint_pos).astype(np.float32),
            "joint_vel": joint_vel.astype(np.float32),
            "actions": self.actions.astype(np.float32, copy=False),
        }

    def _current_observation_block(self, terms: dict[str, np.ndarray]) -> np.ndarray:
        return np.concatenate(
            (
                terms["command"],
                terms["base_ang_vel"],
                terms["projected_gravity"],
                terms["joint_pos"],
                terms["joint_vel"],
                terms["actions"],
            )
        ).astype(np.float32)

    def _append_history(self, terms: dict[str, np.ndarray]) -> None:
        for term in self.spec.observation_terms:
            if term.history_length > 0:
                value = terms[term.name]
                if value.shape != (term.step_dim,):
                    raise ValueError(
                        f"Observation term `{term.name}` has shape {value.shape}, expected "
                        f"({term.step_dim},)."
                    )
                if term.name not in self.obs_history:
                    self.obs_history[term.name] = np.repeat(
                        value[None, :], term.history_length, axis=0
                    ).astype(np.float32)
                else:
                    self.obs_history[term.name][:-1] = self.obs_history[term.name][1:]
                    self.obs_history[term.name][-1] = value
                continue

            if term.name == "history" and term.name not in terms:
                current = self._current_observation_block(terms)
                if term.flat_dim % current.shape[0] != 0:
                    raise ValueError(
                        "Cannot initialize history term: "
                        f"history dim={term.flat_dim}, current block dim={current.shape[0]}."
                    )
                history_length = term.flat_dim // current.shape[0]
                if term.name not in self.obs_history:
                    self.obs_history[term.name] = np.repeat(
                        current[None, :], history_length, axis=0
                    ).astype(np.float32)
                else:
                    self.obs_history[term.name][:-1] = self.obs_history[term.name][1:]
                    self.obs_history[term.name][-1] = current

    def _build_observation(self, terms: dict[str, np.ndarray]) -> np.ndarray:
        parts = []
        for term in self.spec.observation_terms:
            if term.history_length > 0 or term.name in self.obs_history:
                parts.append(self.obs_history[term.name].reshape(-1))
                continue
            if term.name not in terms:
                raise KeyError(
                    f"Unsupported observation term `{term.name}`. "
                    "Extend this deploy app to provide it."
                )
            value = terms[term.name]
            if value.shape != (term.step_dim,):
                raise ValueError(
                    f"Observation term `{term.name}` has shape {value.shape}, expected "
                    f"({term.step_dim},)."
                )
            parts.append(value)

        obs = np.concatenate(parts).astype(np.float32)
        if obs.shape != (self.spec.observation_dim,):
            raise ValueError(
                f"Constructed observation has shape {obs.shape}, expected "
                f"({self.spec.observation_dim},)."
            )
        return obs

    def _get_raw_action(self, obs: np.ndarray) -> np.ndarray:
        outputs = self._ort_sess.run(
            [self._output_name],
            {self._input_name: obs.reshape(1, -1).astype(np.float32, copy=False)},
        )
        return outputs[0].reshape(-1).astype(np.float32)

    def low_state_handler(self, msg: LowState) -> None:
        first_lowstate = not self.lowstate_received
        self.lowstate_received = True
        self.mode_machine = msg.mode_machine
        self.imu = msg.imu_state
        for idx in range(G1_NUM_MOTOR):
            self.joint_positions_hw[idx] = msg.motor_state[idx].q
            self.joint_velocities_hw[idx] = msg.motor_state[idx].dq
        if first_lowstate:
            self._startup_joint_pos_initial = self.joint_positions_hw[
                self._policy_joint_hw_indices
            ].copy()
            self._startup_blend_t0_s = self.get_clock().now().nanoseconds * 1.0e-9

    def _log_waiting_for_lowstate(self) -> None:
        if self._waiting_for_lowstate_logged:
            return
        self._waiting_for_lowstate_logged = True
        self.get_logger().warn("Waiting for `/lowstate` before sending commands.")

    def _setup_keyboard(self) -> None:
        if not sys.stdin.isatty():
            return
        try:
            self._stdin_fd = sys.stdin.fileno()
            self._stdin_termios = termios.tcgetattr(self._stdin_fd)
            tty.setcbreak(self._stdin_fd)
            self._keyboard_enabled = True
        except (termios.error, ValueError, OSError) as exc:
            self.get_logger().warn(f"Failed to enable keyboard control: {exc}")
            self._stdin_fd = None
            self._stdin_termios = None
            self._keyboard_enabled = False

    def _restore_keyboard(self) -> None:
        if self._stdin_fd is None or self._stdin_termios is None:
            return
        try:
            termios.tcsetattr(self._stdin_fd, termios.TCSADRAIN, self._stdin_termios)
        except (termios.error, ValueError, OSError):
            pass
        self._stdin_fd = None
        self._stdin_termios = None
        self._keyboard_enabled = False

    def _poll_keyboard(self) -> None:
        if not self._keyboard_enabled or self._stdin_fd is None:
            return
        while True:
            ready, _, _ = select.select([self._stdin_fd], [], [], 0.0)
            if not ready:
                break
            key = sys.stdin.read(1)
            if key in {"x", "X"}:
                self.motors_on = 0
                self.get_logger().warn("Motor disable requested from keyboard.")

    def destroy_node(self) -> bool:
        self._restore_keyboard()
        return super().destroy_node()

    def _hardware_indices(self, joint_names: tuple[str, ...] | list[str]) -> np.ndarray:
        return np.asarray(
            [self._hardware_joint_to_index[name] for name in joint_names],
            dtype=np.int32,
        )


def _default_onnx_path() -> Path:
    share = Path(get_package_share_directory("mpc_guided_gmt_teleop"))
    return share / "policies" / "g1_yahmp_mpc.onnx"


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Deploy a G1 MPC-guided GMT ONNX policy through HURo."
    )
    parser.add_argument(
        "--onnx-path",
        type=Path,
        default=_default_onnx_path(),
        help="ONNX policy with embedded deployment metadata.",
    )
    return parser


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        parser = _build_argparser()
        cli_args = parser.parse_args(
            remove_ros_args(args=sys.argv if args is None else args)[1:]
        )
        cli_args.onnx_path = cli_args.onnx_path.expanduser().resolve()
        node = MpcGuidedGmtTeleop(cli_args)
        rclpy.spin(node)
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
