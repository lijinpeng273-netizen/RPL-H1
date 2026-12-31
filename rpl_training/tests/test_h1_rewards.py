"""Numerical checks for the standalone H1 reward path. No simulator required."""

from __future__ import annotations

import unittest

import numpy as np
from numpy.testing import assert_allclose

from rpl_training.h1.rewards import RewardInputs, RewardState, compute_rewards
from rpl_training.h1.robot import BASE_HEIGHT, DEFAULT_Q, EFFORT, JOINT_NAMES, MASS, Q_MAX, Q_MIN, UPPER_NAMES, VELOCITY


def standing(*terrains):
    n = len(terrains)

    def zeros(*dims):
        return np.zeros((n, *dims))

    command = zeros(9)
    command[:, 8] = BASE_HEIGHT
    q = np.tile(DEFAULT_Q, (n, 1)).astype(float)
    gravity = np.tile([0.0, 0.0, -1.0], (n, 1))
    feet = zeros(2, 3)
    feet[:, :, 1] = (0.20286, -0.20286)
    force = zeros(2, 3)
    force[:, :, 2] = MASS * 9.81 / 2
    return RewardInputs(
        terrain=np.array(terrains),
        level=zeros(),
        command=command,
        q=q,
        dq=zeros(19),
        prev_dq=zeros(19),
        torque=zeros(19),
        action=zeros(19),
        prev_action=zeros(19),
        base_vel=zeros(3),
        base_omega=zeros(3),
        gravity=gravity,
        base_height=np.full(n, BASE_HEIGHT),
        yaw=zeros(),
        torso_gravity=gravity.copy(),
        torso_omega=zeros(3),
        feet_pos=feet,
        feet_vel=zeros(2, 3),
        feet_force=force,
        feet_gravity=np.repeat(gravity[:, None], 2, axis=1),
        feet_yaw=zeros(2),
        knees_pos=feet.copy(),
        foot_samples=zeros(2, 50),
        edge=np.zeros((n, 2), bool),
        arm_ref=q[:, [JOINT_NAMES.index(name) for name in UPPER_NAMES]],
        terminated=np.zeros(n, bool),
    )


class H1RewardsTest(unittest.TestCase):
    def test_signed_rewards_split_and_control_period(self):
        s = standing("stones", "stairs_up", "stairs_down", "slopes", "flat")
        s.level[:] = np.arange(5)
        s.terminated[-1] = True
        lo, hi, terms = compute_rewards(s, RewardState.zeros(5))
        self.assertEqual(len(terms), 46)
        self.assertNotIn("penalty_ankle_roll", terms)
        self.assertEqual(lo.dtype, np.float32)
        self.assertEqual(hi.dtype, np.float32)
        # Home pose has no movement, support errors or joint regularizers.
        assert_allclose(terms["tracking_lin_vel_x"], np.array([5, 6, 6, 6, 4]) * 0.02)
        assert_allclose(terms["terrain_progress"], 4 * 2 / 10 * 0.02)
        assert_allclose(terms["termination"], [0, 0, 0, 0, -5])
        assert_allclose(hi, 4 * 0.02)
        self.assertLess(lo[-1], 0)
        arm_keys = {k for k in terms if "upper_body" in k or k.startswith("penalty_ee_")}
        assert_allclose(hi, sum(terms[k] for k in arm_keys))
        assert_allclose(lo, sum(v for k, v in terms.items() if k not in arm_keys))

    def test_heading_walk_height_and_waist(self):
        s = standing("stones", "stairs_down", "flat", "flat")
        s.command[:, 0] = -0.5
        s.base_vel[:, 0] = [-0.5, 0.5, 0.0, -0.5]
        s.command[:, 3] = np.pi - 0.1
        s.yaw[:] = -np.pi + 0.1
        s.command[:, 4] = 1
        s.base_height -= 0.1
        s.height_range = np.full(4, 0.6)
        s.hand_force_z = np.zeros((4, 2))
        s.hand_force_z[-1] = [-25, -25]
        s.q[:, JOINT_NAMES.index("torso_joint")] = 0.2
        s.command[0, 5] = 0.2
        _, _, t = compute_rewards(s, RewardState.zeros(4), dt=1)
        assert_allclose(t["tracking_lin_vel_x"], [5, 6 * np.exp(-4), 4 * np.exp(-1), 4])
        assert_allclose(t["tracking_heading"], [2 * np.exp(-0.16), 2, 2, 2])
        assert_allclose(t["tracking_stance_base_height"], 0)
        assert_allclose(t["tracking_walk_base_height"], [1, 1, np.exp(-2), 1])
        assert_allclose(t["base_height"], [-0.25, -0.0625, -0.25, -0.25])
        assert_allclose(t["tracking_torso_orientation_tapping"], np.exp([0, -0.8, -0.8, -0.8]))
        assert_allclose(t["tracking_upper_body_dofs"], 4)

    def test_terrain_masks_and_h1_geometry(self):
        s = standing("stones", "stairs_up", "stairs_down", "slopes")
        s.command[:, 4] = 1
        s.feet_gravity[:, :, 0] = 0.2
        s.feet_force[:, 0] = [60, 0, 100]
        s.feet_force[:, 1] = 0
        s.base_vel[:, 2] = 1
        s.q[:, JOINT_NAMES.index("left_hip_yaw_joint")] = 0.2
        s.q[0, JOINT_NAMES.index("right_knee_joint")] = 0.019
        s.feet_pos[:, :, 1] = 0
        s.feet_pos[:, 0, 0] = [0.27, 0.271, 0.30, 0.31]
        s.knees_pos[:] = s.feet_pos
        _, _, t = compute_rewards(s, RewardState.zeros(4), dt=1)
        assert_allclose(t["penalty_close_feet_xy"], [-10, 0, 0, 0])
        assert_allclose(t["penalty_close_knees_xy"], [-10, -10, -10, 0])
        assert_allclose(t["penalty_negative_knee_joint"], [-1, 0, 0, 0])
        assert_allclose(t["penalty_hip_pos"], [-0.025, -0.1, -0.1, -0.1])
        assert_allclose(t["penalty_lin_vel_z"], [0, -2, -2, -2])
        assert_allclose(t["penalty_feet_ori"], [-0.1, -0.4, -0.02, -0.04])
        assert_allclose(t["penalty_stumble"], [-10, -50, -50, 0])

    def test_foothold_load_and_curriculum(self):
        s = standing("stones", "stones", "stairs_up", "slopes", "flat")
        s.command[:, 0] = 0.5
        s.command[:, 4] = 1
        s.level[:] = [2, 3, 4, 5, 6]
        s.edge[:] = True
        s.foot_samples[:] = 0.05
        s.foot_samples[:, :, :25] = 0.051
        s.feet_force[:, :, 2] = MASS * 9.81 + 20
        s.feet_force[0, 1] = 0
        s.hand_force_z = np.zeros((5, 2))
        s.hand_force_z[3] = [-5, -5]
        scale = np.array([1.0, 0.5, 0.25, 1.0, 1.0])
        _, _, t = compute_rewards(s, RewardState.zeros(5), dt=1, penalty_scale=scale)
        assert_allclose(t["penalty_foothold"], [-5, -5, -2.5, -10, 0])
        assert_allclose(t["penalty_feet_edge"], [0, -5, 0, 0, 0])
        assert_allclose(t["penalty_feet_contact_forces"], [0, 0, -0.1, -0.2, -0.4])
        assert_allclose(t["penalty_contact"], [0, -4, -4, -4, -4])

    def test_contact_history_and_episode_reset(self):
        s = standing("stairs_up", "stairs_up", "stones")
        state = RewardState.zeros(3)
        s.level[:] = 3
        s.edge[:, 0] = True
        s.command[:, 0] = 0.5
        compute_rewards(s, state)
        s.feet_force[:, 0] = 0
        _, _, t = compute_rewards(s, state)
        assert_allclose(t["penalty_feet_edge"], [0, 0, -0.1])
        assert_allclose(t["penalty_contact"], -0.08)
        assert_allclose(state.air_time, 0)
        _, _, t = compute_rewards(s, state)
        assert_allclose(t["penalty_feet_edge"], 0)
        assert_allclose(state.air_time[:, 0], 0.02)
        s.feet_force[:, 0, 2] = 100
        s.reset = np.array([False, True, False])
        _, _, t = compute_rewards(s, state)
        assert_allclose(t["feet_air_time"], np.array([-0.46, 0, -0.46]) * 0.02)
        assert_allclose(t["penalty_diff_feet_air_time"], [-0.002, 0, 0])
        assert_allclose(state.last_air_time[:, 0], [0.04, 0, 0.04])
        _, _, t = compute_rewards(s, state)
        assert_allclose(t["feet_air_time"], 0)

    def test_arm_limits_control_deltas_and_ee_reset(self):
        s = standing("stones", "stones")
        j = JOINT_NAMES.index("right_elbow_joint")
        waist = JOINT_NAMES.index("torso_joint")
        s.q[:, j] = Q_MAX[j]
        s.dq[:, j] = VELOCITY[j] + 2
        s.torque[:, j] = EFFORT[j]
        s.dq[:, waist] = 2
        s.prev_dq[:, waist] = 1.5
        s.action[:, waist] = 0.2
        s.prev_action[:, waist] = 0.1
        s.ee_vel = np.tile([[3, 4, 0], [0, 0, 2]], (2, 1, 1))
        s.prev_ee_vel = np.zeros_like(s.ee_vel)
        s.reset = np.array([False, True])
        _, _, t = compute_rewards(s, RewardState.zeros(2))
        assert_allclose(t["limits_upper_body_dof_vel"], -5 * 0.02)
        assert_allclose(t["limits_upper_body_torque"], -0.1 * 0.1 * EFFORT[j] * 0.02, rtol=1e-6)
        assert_allclose(t["limits_upper_body_dof_pos"], -5 * (Q_MAX[j] - Q_MIN[j]) * 0.025 * 0.02, rtol=2e-6)
        assert_allclose(t["penalty_lower_body_torques"], 0)
        assert_allclose(t["penalty_lower_body_dof_acc"], -2.5e-7 * np.square([25, 100]) * 0.02)
        assert_allclose(t["penalty_lower_body_action_rate"], -0.5 * np.square([0.1, 0.2]) * 0.02)
        assert_allclose(t["penalty_ee_lin_acc"], [-0.014, 0])
