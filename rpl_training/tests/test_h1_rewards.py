"""Numerical checks for the standalone H1 reward path. No simulator required."""

from __future__ import annotations

import unittest

import numpy as np
from numpy.testing import assert_allclose

from rpl_training.h1.rewards import RewardInputs, RewardState, compute_rewards
from rpl_training.h1.robot import BASE_HEIGHT, DEFAULT_Q, JOINT_NAMES, LOWER_NAMES, MASS, Q_MAX, Q_MIN, joint_indices


def standing(*terrains):
    n = len(terrains)

    def zeros(*dims):
        return np.zeros((n, *dims))

    command = zeros(9)
    command[:, 8] = BASE_HEIGHT
    q = np.tile(DEFAULT_Q[joint_indices(JOINT_NAMES, LOWER_NAMES)], (n, 1)).astype(float)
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
        dq=zeros(11),
        prev_dq=zeros(11),
        torque=zeros(11),
        action=zeros(11),
        prev_action=zeros(11),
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
        terminated=np.zeros(n, bool),
    )


class H1RewardsTest(unittest.TestCase):
    def test_signed_rewards_and_control_period(self):
        s = standing("stones", "stairs_up", "stairs_down", "slopes", "flat")
        s.level[:] = np.arange(5)
        s.terminated[-1] = True
        reward, terms = compute_rewards(s, RewardState.zeros(5))
        self.assertEqual(len(terms), 36)
        self.assertNotIn("penalty_ankle_roll", terms)
        self.assertEqual(reward.shape, (5,))
        self.assertEqual(reward.dtype, np.float32)
        # Home pose has no movement, support errors or joint regularizers.
        assert_allclose(terms["tracking_lin_vel_x"], np.array([5, 6, 6, 6, 4]) * 0.02)
        assert_allclose(terms["terrain_progress"], 4 * 2 / 10 * 0.02)
        assert_allclose(terms["termination"], [0, 0, 0, 0, -5])
        self.assertLess(reward[-1], 0)
        assert_allclose(reward, sum(terms.values()))

    def test_joint_arrays_use_only_leg_and_waist_axes(self):
        self.assertEqual(len(LOWER_NAMES), 11)
        for field in ("q", "dq", "prev_dq", "torque", "action", "prev_action"):
            with self.subTest(field=field):
                s = standing("stairs_up")
                setattr(s, field, np.zeros((1, len(JOINT_NAMES))))
                with self.assertRaises(ValueError):
                    compute_rewards(s, RewardState.zeros(1))

    def test_heading_walk_height_and_waist(self):
        s = standing("stones", "stairs_down", "flat", "flat")
        s.command[:, 0] = -0.5
        s.base_vel[:, 0] = [-0.5, 0.5, 0.0, -0.5]
        s.command[:, 3] = np.pi - 0.1
        s.yaw[:] = -np.pi + 0.1
        s.command[:, 4] = 1
        s.base_height -= 0.1
        s.height_range = np.full(4, 0.6)
        s.q[:, LOWER_NAMES.index("torso_joint")] = 0.2
        s.command[0, 5] = 0.2
        _, t = compute_rewards(s, RewardState.zeros(4), dt=1)
        assert_allclose(t["tracking_lin_vel_x"], [5, 6 * np.exp(-4), 4 * np.exp(-1), 4])
        assert_allclose(t["tracking_heading"], [2 * np.exp(-0.16), 2, 2, 2])
        assert_allclose(t["tracking_stance_base_height"], 0)
        assert_allclose(t["tracking_walk_base_height"], [1, 1, np.exp(-2), np.exp(-2)])
        assert_allclose(t["base_height"], [-0.25, -0.0625, -0.25, -0.25])
        assert_allclose(t["tracking_torso_orientation_tapping"], np.exp([0, -0.8, -0.8, -0.8]))

    def test_terrain_masks_and_h1_geometry(self):
        s = standing("stones", "stairs_up", "stairs_down", "slopes")
        s.command[:, 4] = 1
        s.feet_gravity[:, :, 0] = 0.2
        s.feet_force[:, 0] = [60, 0, 100]
        s.feet_force[:, 1] = 0
        s.base_vel[:, 2] = 1
        s.q[:, LOWER_NAMES.index("left_hip_yaw_joint")] = 0.2
        s.q[0, LOWER_NAMES.index("right_knee_joint")] = 0.019
        s.feet_pos[:, :, 1] = 0
        s.feet_pos[:, 0, 0] = [0.27, 0.271, 0.30, 0.31]
        s.knees_pos[:] = s.feet_pos
        _, t = compute_rewards(s, RewardState.zeros(4), dt=1)
        assert_allclose(t["penalty_close_feet_xy"], [-10, 0, 0, 0])
        assert_allclose(t["penalty_close_knees_xy"], [-10, -10, -10, 0])
        assert_allclose(t["penalty_negative_knee_joint"], [-1, 0, 0, 0])
        assert_allclose(t["penalty_hip_pos"], [-0.025, -0.1, -0.1, -0.1])
        assert_allclose(t["penalty_lin_vel_z"], [0, -2, -2, -2])
        assert_allclose(t["penalty_feet_ori"], [-0.1, -0.4, -0.02, -0.04])
        assert_allclose(t["penalty_stumble"], [-10, -50, -50, 0])

    def test_foothold_forces_and_curriculum(self):
        s = standing("stones", "stones", "stairs_up", "slopes", "flat")
        s.command[:, 0] = 0.5
        s.command[:, 4] = 1
        s.level[:] = [2, 3, 4, 5, 6]
        s.edge[:] = True
        s.foot_samples[:] = 0.05
        s.foot_samples[:, :, :25] = 0.051
        s.feet_force[:, :, 2] = MASS * 9.81 + 20
        s.feet_force[0, 1] = 0
        scale = np.array([1.0, 0.5, 0.25, 1.0, 1.0])
        _, t = compute_rewards(s, RewardState.zeros(5), dt=1, penalty_scale=scale)
        assert_allclose(t["penalty_foothold"], [-5, -5, -2.5, -10, 0])
        assert_allclose(t["penalty_feet_edge"], [0, -5, 0, 0, 0])
        assert_allclose(t["penalty_feet_contact_forces"], [0, 0, -0.1, -0.4, -0.4])
        assert_allclose(t["penalty_contact"], [0, -4, -4, -4, -4])

    def test_contact_history_and_episode_reset(self):
        s = standing("stairs_up", "stairs_up", "stones")
        state = RewardState.zeros(3)
        s.level[:] = 3
        s.edge[:, 0] = True
        s.command[:, 0] = 0.5
        compute_rewards(s, state)
        s.feet_force[:, 0] = 0
        _, t = compute_rewards(s, state)
        assert_allclose(t["penalty_feet_edge"], [0, 0, -0.1])
        assert_allclose(t["penalty_contact"], -0.08)
        assert_allclose(state.air_time, 0)
        _, t = compute_rewards(s, state)
        assert_allclose(t["penalty_feet_edge"], 0)
        assert_allclose(state.air_time[:, 0], 0.02)
        s.feet_force[:, 0, 2] = 100
        s.reset = np.array([False, True, False])
        _, t = compute_rewards(s, state)
        assert_allclose(t["feet_air_time"], np.array([-0.46, 0, -0.46]) * 0.02)
        assert_allclose(t["penalty_diff_feet_air_time"], [-0.002, 0, 0])
        assert_allclose(state.last_air_time[:, 0], [0.04, 0, 0.04])
        _, t = compute_rewards(s, state)
        assert_allclose(t["feet_air_time"], 0)

    def test_waist_limits_and_control_deltas_on_reset(self):
        s = standing("stones", "stones")
        waist = LOWER_NAMES.index("torso_joint")
        motor = JOINT_NAMES.index("torso_joint")
        s.q[:, waist] = Q_MAX[motor]
        s.torque[:, waist] = 10.0
        s.dq[:, waist] = 2
        s.prev_dq[:, waist] = 1.5
        s.action[:, waist] = 0.2
        s.prev_action[:, waist] = 0.1
        s.reset = np.array([False, True])
        _, t = compute_rewards(s, RewardState.zeros(2))
        assert_allclose(t["limits_lower_body_dof_pos"], -5 * (Q_MAX[motor] - Q_MIN[motor]) * 0.025 * 0.02, rtol=2e-6)
        assert_allclose(t["penalty_lower_body_torques"], -4e-5 * 100 * 0.02)
        assert_allclose(t["penalty_lower_body_dof_vel"], -1e-4 * 4 * 0.02)
        assert_allclose(t["penalty_lower_body_dof_acc"], -2.5e-7 * np.square([25, 100]) * 0.02)
        assert_allclose(t["penalty_lower_body_action_rate"], -0.5 * np.square([0.1, 0.2]) * 0.02)
