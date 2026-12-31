"""Batched H1 port of the final RPL terrain experts, independent of Holosoma."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .robot import EFFORT, JOINT_NAMES, LOWER_NAMES, MASS, Q_MAX, Q_MIN, UPPER_NAMES, VELOCITY


def _indices(names):
    return np.array([JOINT_NAMES.index(name) for name in names])


_LOWER = _indices(LOWER_NAMES)
_UPPER = _indices(UPPER_NAMES)
_HIPS = _indices(f"{side}_hip_{axis}_joint" for side in ("left", "right") for axis in ("roll", "yaw"))
_KNEES = _indices(("left_knee_joint", "right_knee_joint"))
_WAIST = JOINT_NAMES.index("torso_joint")

# FGN H1 uses two thirds of the nominal ankle separation. Retain RPL's
# knee/foot threshold ratio and FGN's centered 95% soft joint range.
MIN_FOOT_DISTANCE = (0.0875 + 0.11536) * 2 * 2 / 3
MIN_KNEE_DISTANCE = MIN_FOOT_DISTANCE * (0.18 / 0.16)
CONTACT_FORCE_LIMIT = MASS * 9.81
_MARGIN = 0.025 * (Q_MAX - Q_MIN)
_SOFT_MIN = Q_MIN + _MARGIN
_SOFT_MAX = Q_MAX - _MARGIN


@dataclass
class RewardInputs:
    """One control step. All arrays have leading dimension N.

    Joint arrays follow JOINT_NAMES. Body velocities and unit gravity vectors
    are local, foot forces and linear velocities are in world coordinates.
    The last command coordinate is the absolute height above local ground.
    """

    terrain: np.ndarray  # [N] flat, stones, stairs_up, stairs_down, slopes
    level: np.ndarray
    command: np.ndarray  # [N,9] vx, vy, yaw rate, heading, walk, torso yaw/roll/pitch, height
    q: np.ndarray  # [N,19]
    dq: np.ndarray
    prev_dq: np.ndarray
    torque: np.ndarray
    action: np.ndarray
    prev_action: np.ndarray
    base_vel: np.ndarray  # [N,3]
    base_omega: np.ndarray
    gravity: np.ndarray
    base_height: np.ndarray
    yaw: np.ndarray
    torso_gravity: np.ndarray
    torso_omega: np.ndarray
    feet_pos: np.ndarray  # [N,2,3] left then right
    feet_vel: np.ndarray
    feet_force: np.ndarray
    feet_gravity: np.ndarray
    feet_yaw: np.ndarray  # [N,2]
    knees_pos: np.ndarray
    foot_samples: np.ndarray  # [N,2,50] sole z minus terrain z, metres
    edge: np.ndarray  # [N,2] any edge probe hit
    arm_ref: np.ndarray  # [N,8] absolute joint targets in UPPER_NAMES order
    terminated: np.ndarray  # [N] failures only, excludes timeouts
    ee_vel: np.ndarray | None = None  # [N,2,3]
    prev_ee_vel: np.ndarray | None = None
    ee_omega: np.ndarray | None = None
    prev_ee_omega: np.ndarray | None = None
    hand_force_z: np.ndarray | None = None  # [N,2] negative for a downward load
    height_range: np.ndarray | None = None  # [N] local terrain height spread
    reset: np.ndarray | None = None  # [N] first control step of each episode


@dataclass
class RewardState:
    """Contact history per environment. Advance exactly once per control step."""

    prev_contact: np.ndarray
    air_time: np.ndarray
    last_air_time: np.ndarray

    @classmethod
    def zeros(cls, n: int) -> RewardState:
        return cls(np.zeros((n, 2), bool), np.zeros((n, 2)), np.zeros((n, 2)))

    def reset(self, indices):
        self.prev_contact[indices] = False
        self.air_time[indices] = 0
        self.last_air_time[indices] = 0

    def update(self, contact, dt):
        filtered = contact | self.prev_contact
        self.prev_contact[:] = contact
        landing = filtered & (self.air_time > 0)
        self.air_time += dt
        self.last_air_time[landing] = self.air_time[landing]
        reward = ((self.air_time - 0.5) * landing).sum(axis=1)
        self.air_time[filtered] = 0
        return filtered, reward


def _squared_norm(x):
    return np.square(x).sum(axis=-1)


def _wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def _separation(positions):
    return np.linalg.norm(positions[:, 0, :2] - positions[:, 1, :2], axis=1)


def _joint_penalties(s, reset, dt):
    """Return curriculum terms split by actuator group, using control-step deltas."""
    acceleration = (s.dq - np.where(reset[:, None], 0, s.prev_dq)) / dt
    action_delta = s.action - np.where(reset[:, None], 0, s.prev_action)
    outside = np.maximum(_SOFT_MIN - s.q, 0) + np.maximum(s.q - _SOFT_MAX, 0)

    def group(name, idx, torque_weight, velocity_weight):
        return {
            f"penalty_{name}_torques": torque_weight * _squared_norm(s.torque[:, idx]),
            f"penalty_{name}_dof_vel": velocity_weight * _squared_norm(s.dq[:, idx]),
            f"penalty_{name}_dof_acc": -2.5e-7 * _squared_norm(acceleration[:, idx]),
            f"penalty_{name}_action_rate": -0.5 * _squared_norm(action_delta[:, idx]),
            f"limits_{name}_dof_pos": -5.0 * outside[:, idx].sum(axis=1),
        }

    lower = group("lower_body", _LOWER, -4e-5, -1e-4)
    upper = group("upper_body", _UPPER, -1e-5, -1e-3)
    speed_excess = np.abs(s.dq[:, _UPPER]) - VELOCITY[_UPPER]
    effort_excess = np.abs(s.torque[:, _UPPER]) - 0.9 * EFFORT[_UPPER]
    upper["limits_upper_body_dof_vel"] = -5.0 * speed_excess.clip(0, 1).sum(axis=1)
    upper["limits_upper_body_torque"] = -0.1 * np.maximum(effort_excess, 0).sum(axis=1)

    def ee_delta(current, previous):
        # RPL measures change per step for each hand, without division by dt.
        if current is None or previous is None:
            return np.zeros_like(s.base_height)
        return np.linalg.norm(current - previous, axis=2).sum(axis=1) * ~reset

    upper["penalty_ee_lin_acc"] = -0.1 * ee_delta(s.ee_vel, s.prev_ee_vel)
    upper["penalty_ee_ang_acc"] = -0.01 * ee_delta(s.ee_omega, s.prev_ee_omega)
    return lower, upper


def compute_rewards(
    inputs: RewardInputs,
    state: RewardState,
    dt: float = 0.02,
    penalty_scale: float | np.ndarray = 1.0,
    max_level: int = 10,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Return lower, upper and per-term rewards, all weighted and multiplied by dt."""
    s = inputs
    n = len(s.terrain)
    if n == 0 or dt <= 0 or max_level <= 0 or np.shape(penalty_scale) not in ((), (n,)):
        raise ValueError("Expected a nonempty batch, positive dt/max_level and scalar or [N] penalty_scale")
    if (
        state.prev_contact.shape != (n, 2)
        or s.command.shape != (n, 9)
        or s.q.shape != (n, len(JOINT_NAMES))
        or s.arm_ref.shape != (n, len(_UPPER))
        or s.foot_samples.shape != (n, 2, 50)
        or s.edge.shape != (n, 2)
    ):
        raise ValueError("Inconsistent H1 reward input or state dimensions")
    terrain = np.asarray(s.terrain)
    flat, stones, up = terrain == "flat", terrain == "stones", terrain == "stairs_up"
    stairs = up | (terrain == "stairs_down")
    slopes = terrain == "slopes"
    if terrain.shape != (n,) or not np.all(flat | stones | stairs | slopes):
        raise ValueError("Unknown H1 terrain or invalid terrain batch")

    reset = np.zeros(n, bool) if s.reset is None else np.asarray(s.reset, dtype=bool)
    state.reset(reset)
    contact = s.feet_force[:, :, 2] > 1.0
    filtered, landing_reward = state.update(contact, dt)
    vx, vy, yaw_rate, heading, walk, torso_yaw, roll, pitch, target_h = s.command.T
    stance = 1.0 - walk
    moving = np.hypot(vx, vy) > 0.1
    hand_z = np.zeros(n) if s.hand_force_z is None else s.hand_force_z.sum(axis=1)
    spread = np.zeros(n) if s.height_range is None else s.height_range
    height_err = np.abs(s.base_height - target_h)
    walk_err = height_err * flat * (1.0 - np.clip(np.abs(hand_z) / 50.0, 0, 1))
    torso_target = np.stack((np.sin(pitch), -np.cos(pitch) * np.sin(roll)), axis=1)
    torso_err = _squared_norm(s.torso_gravity[:, :2] - torso_target) + (s.q[:, _WAIST] - torso_yaw) ** 2
    torso_reward = np.exp(-torso_err / 0.05)
    hip_gate = (walk + stance * np.maximum(target_h, 0)) * np.where(stones, 0.25, 1.0)
    force = np.linalg.norm(s.feet_force, axis=2)
    stumble = np.linalg.norm(s.feet_force[:, :, :2], axis=2) > 0.5 * np.abs(s.feet_force[:, :, 2])
    contact_speed = (_squared_norm(s.feet_vel) * (force > 1)).sum(axis=1)

    # As in the expert presets, heading and walking height mask the *error*,
    # leaving a positive constant where tracking is disabled.
    lower = {
        "tracking_lin_vel_x": np.where(stones, 5, np.where(flat, 4, 6))
        * np.exp(-((vx - s.base_vel[:, 0]) ** 2) / 0.25),
        "tracking_lin_vel_y": 1.5 * np.exp(-((vy - s.base_vel[:, 1]) ** 2) / 0.25),
        "tracking_ang_vel": 4.0 * np.exp(-((yaw_rate - s.base_omega[:, 2]) ** 2) / 0.25),
        "tracking_heading": 2.0 * np.exp(-(_wrap(heading - s.yaw) ** 2) * stones / 0.25),
        "tracking_stance_base_height": 4.0 * np.exp(-height_err / 0.05) * stance,
        "tracking_walk_base_height": np.exp(-walk_err / 0.05) * walk,
        "tracking_torso_orientation_tapping": torso_reward * walk,
        "tracking_torso_orientation_stance": 4.0 * torso_reward * stance,
        "terrain_progress": np.full(n, 4.0 * np.mean(s.level) / max_level),
        "penalty_lin_vel_z": -2.0 * s.base_vel[:, 2] ** 2 * walk * ~stones,
        "penalty_ang_vel_xy": -0.05 * _squared_norm(s.base_omega[:, :2]),
        "penalty_orientation": -1.5 * _squared_norm(s.gravity[:, :2]) * walk,
        "penalty_base_roll_orientation": -np.abs(s.gravity[:, 1]),
        "penalty_base_pitch_orientation": -np.abs(s.gravity[:, 0]) * (1.6 - np.abs(pitch)),
        "penalty_ang_vel_xy_torso": -_squared_norm(s.torso_omega[:, :2]),
        "base_height": -25.0 * height_err**2 * (1.0 - stairs * 0.75 * np.clip(spread / 0.6, 0, 1)),
        "termination": -250.0 * s.terminated,
        "penalty_hip_pos": -2.5 * _squared_norm(s.q[:, _HIPS]) * hip_gate,
        "penalty_negative_knee_joint": -1.0 * (s.q[:, _KNEES] < 0.02).sum(axis=1),
        "penalty_close_feet_xy": -10.0 * (_separation(s.feet_pos) < MIN_FOOT_DISTANCE),
        "penalty_close_knees_xy": -10.0 * (_separation(s.knees_pos) < MIN_KNEE_DISTANCE) * (1.0 - 0.8 * vy),
        "penalty_stumble": np.where(stairs, -50.0, -10.0) * stumble.any(axis=1) * ~slopes,
        "penalty_contact": -4.0 * (contact.sum(axis=1) != np.where(walk == 0, 2, 1)),
        "penalty_contact_no_vel": -contact_speed * np.where(walk == 0, 10, 1),
        "feet_air_time": landing_reward * moving,
        "penalty_diff_feet_air_time": -2.5
        * np.abs(state.last_air_time[:, 0] - state.last_air_time[:, 1])
        * (stairs | flat),
    }
    upper = {"tracking_upper_body_dofs": 4.0 * np.exp(-_squared_norm(s.q[:, _UPPER] - s.arm_ref) / 0.1)}

    # Only terms tagged penalty_curriculum in RPL use the changing multiplier.
    lower_reg, upper_reg = _joint_penalties(s, reset, dt)
    unsupported = (s.foot_samples > 0.05).mean(axis=2)
    edge_hits = (s.edge & filtered).sum(axis=1)
    excess = np.maximum(force - CONTACT_FORCE_LIMIT + hand_z[:, None], 0)
    tilt = np.linalg.norm(s.feet_gravity[:, :, :2], axis=2)
    tilt *= np.where((stones | flat | up)[:, None], 1.0, 0.1 * filtered)
    lower_reg.update(
        {
            "penalty_foothold": -10.0 * (unsupported * contact).sum(axis=1) * ~flat,
            "penalty_feet_edge": -5.0 * edge_hits * stones * (s.level > 2) * moving,
            "penalty_feet_contact_forces": -0.01 * excess.sum(axis=1) * ~stones,
            "penalty_feet_ori": np.where(stones, -0.25, np.where(stairs, -1.0, -2.0)) * tilt.sum(axis=1),
            "feet_heading_alignment": -0.25 * np.abs(_wrap(s.feet_yaw - s.yaw[:, None])).sum(axis=1),
        }
    )

    terms = {}

    def total(fixed, regularized):
        reward = np.zeros(n, dtype=np.float32)
        for group, scale in ((fixed, dt), (regularized, dt * penalty_scale)):
            for name, value in group.items():
                terms[name] = np.asarray(value * scale, dtype=np.float32)
                reward += terms[name]
        return reward

    return total(lower, lower_reg), total(upper, upper_reg), terms
