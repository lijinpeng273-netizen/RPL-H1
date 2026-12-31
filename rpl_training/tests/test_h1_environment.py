"""Short, deterministic MuJoCo checks for H1 sensing and episode boundaries."""

import unittest
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from rpl_training.h1 import robot
from rpl_training.h1.environment import BACK, OUT, WAIT, H1Batch
from rpl_training.h1.terrain import ROUTES, START, Course


class H1EnvironmentTest(unittest.TestCase):
    def test_leg_only_observations_and_arm_hold(self):
        env = H1Batch(2, randomize=False)
        self.assertEqual(env.obs["state"].shape, (2, 235))
        self.assertEqual(env.obs["clean"].shape, (2, 235))
        self.assertEqual(env.obs["priv"].shape, (2, 250))
        with self.assertRaises(ValueError):
            env.step(np.zeros((2, 19)))
        for _ in range(10):
            step = env.step(np.zeros((2, 11)))
            self.assertEqual(step.reward.shape, (2,))
            self.assertEqual(len(step.terms), 36)
            self.assertFalse(step.done.any())
            for w in env.worlds:
                np.testing.assert_allclose(w.data.qpos[7 + robot.ARM_IDX], robot.DEFAULT_Q[robot.ARM_IDX], atol=0.01)
                np.testing.assert_allclose(w.data.xfrc_applied, 0)
        before = env.obs["clean"][0, -47:]
        w = env.worlds[0]
        w.data.qpos[7 + robot.ARM_IDX] += 0.05
        w.data.qvel[6 + robot.ARM_IDX] += 0.5
        mj.mj_forward(w.model, w.data)
        w._sensors()
        np.testing.assert_allclose(w._observe()["clean"][-47:], before)

    def test_velocity_uses_pelvis_axes_not_principal_inertia_axes(self):
        world = H1Batch(1, randomize=False).worlds[0]
        world.data.qvel[:6] = [1, 0, 0, 0, 0, 1]
        mj.mj_forward(world.model, world.data)
        world._sensors()
        np.testing.assert_allclose(world.base_twist, [0, 0, 1, 1, 0, 0], atol=1e-8)

    def test_camera_rate_mask_and_support_forces(self):
        env = H1Batch(1, seed=4, randomize=False)
        world = env.worlds[0]
        self.assertEqual(world.model.ncam, 1)
        rotation = world.data.cam_xmat[0].reshape(3, 3)
        forward = -rotation[:, 2]
        self.assertGreater(forward[0], 0)
        self.assertLess(forward[2], 0)
        initial = env.obs["depth"][0].copy()
        self.assertEqual(initial.shape, (2, 42, 72))
        depth, valid = initial
        np.testing.assert_array_equal(np.unique(valid), [0, 1])
        self.assertTrue(np.all((depth >= 0) & (depth <= 1)))
        np.testing.assert_array_equal(depth[valid == 0], 1.0)
        # Check an off-axis pixel against a separate ray through the collision scene.
        ray = world.camera.rays.reshape(42, 72, 3)[30, 15]
        distance = mj.mj_ray(
            world.model, world.data, world.data.cam_xpos[0], rotation @ ray, None, True, world.torso, None
        )
        self.assertEqual(valid[30, 15], 1)
        self.assertAlmostEqual(depth[30, 15] * 3.8 + 0.2, -distance * ray[2], places=5)
        self.assertTrue(env.obs["fresh"][0])
        for step in range(1, 6):
            tr = env.step(np.zeros((1, 11)))
            self.assertFalse(tr.done[0])
            self.assertEqual(tr.obs["fresh"][0], step == 5)
            if step < 5:
                np.testing.assert_array_equal(tr.obs["depth"][0], initial)
        self.assertAlmostEqual(world.data.time, 0.1)
        self.assertFalse(np.array_equal(tr.obs["depth"][0], initial))
        left, right = world._foot_forces()[:, 2]
        self.assertGreater(min(left, right), 0)
        self.assertAlmostEqual(left / right, 1.0, delta=0.05)
        self.assertAlmostEqual((left + right) / (robot.MASS * 9.81), 1.0, delta=0.25)

    def test_turnaround_preserves_episode_until_return(self):
        env = H1Batch(1, seed=4, randomize=False)
        world = env.worlds[0]
        self.assertEqual(world.phase, OUT)
        # Place the base on the arrival platform and shorten only the wait.
        robot.reset_home(world.model, world.data, x=world.course.target + 0.05, z=robot.BASE_HEIGHT + world.course.rise)
        for phase in (WAIT, BACK):
            tr = env.step(np.zeros((1, 11)))
            self.assertEqual(world.phase, phase)
            self.assertFalse(tr.done[0] or tr.obs["reset"][0])
            if phase == WAIT:
                self.assertEqual(world.command[0], 0)
                world.wait_left = 1
        self.assertEqual(world.steps, 2)
        self.assertLess(world.command[0], 0)
        robot.reset_home(world.model, world.data, x=-0.05)
        tr = env.step(np.zeros((1, 11)))
        self.assertTrue(tr.done[0] and tr.success[0] and tr.obs["reset"][0])
        self.assertFalse(tr.failed[0] or tr.timeout[0])
        self.assertEqual(world.phase, OUT)

    def test_timeout_uses_last_critic_observation_before_reset(self):
        env = H1Batch(2, seed=4, randomize=False)
        reference = H1Batch(2, seed=4, randomize=False)
        env.worlds[1].max_steps = 1
        actions = np.full((2, 11), 0.1)
        tr = env.step(actions)
        before_reset = reference.step(actions).obs
        for flag in (tr.done, tr.timeout, tr.obs["reset"], tr.obs["fresh"]):
            np.testing.assert_array_equal(flag, [False, True])
        self.assertEqual(set(tr.terminal), {"priv", "scan"})
        for key in tr.terminal:
            np.testing.assert_allclose(tr.terminal[key], before_reset[key][1:])
            np.testing.assert_allclose(tr.obs[key][0], before_reset[key][0])
            self.assertFalse(np.array_equal(tr.obs[key][1], tr.terminal[key][0]))
        np.testing.assert_array_equal(tr.obs["odom"][1], 0)

    def test_course_height_matches_collision_geometry(self):
        for name in ROUTES:
            with self.subTest(name=name):
                course = Course.generate(name, 9, np.random.default_rng(7))
                root = ET.fromstring("<mujoco><worldbody/></mujoco>")
                course.add_to(root, 1.0)
                model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
                data = mj.MjData(model)
                mj.mj_forward(model, data)
                points = [((x0 + x1) / 2, (y0 + y1) / 2) for x0, x1, y0, y1, _ in course.boxes]
                if name == "slopes":
                    points.extend((START + course.length * fraction, 0.0) for fraction in (0.1, 0.5, 0.9))
                if name == "stones":
                    points.append((START + 0.01, 0.0))  # gap
                heights = []
                for x, y in points:
                    dist = mj.mj_ray(model, data, [x, y, 3.0], [0, 0, -1], None, True, -1, None)
                    self.assertGreater(dist, 0)
                    heights.append(3.0 - dist)
                np.testing.assert_allclose(course.height(np.array(points)), heights, atol=1e-8)
