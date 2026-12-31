"""FGN H1 asset, coordinate and control checks without Holosoma or a display."""

import unittest

import mujoco
import numpy as np

from rpl_training.h1 import robot
from rpl_training.h1.motion import ArmMotions
from rpl_training.paths import DATA_DIR


class H1RobotTest(unittest.TestCase):
    def test_policy_layout_and_joint_mapping(self):
        self.assertEqual(robot.LOWER_NAMES + robot.UPPER_NAMES, robot.JOINT_NAMES)
        self.assertEqual(len(robot.LOWER_NAMES), 11)
        self.assertEqual(robot.LOWER_NAMES[-1], "torso_joint")
        self.assertEqual(len(robot.UPPER_NAMES), 8)
        source = robot.UPPER_NAMES + robot.LOWER_NAMES
        order = robot.joint_indices(source)
        self.assertEqual(tuple(source[i] for i in order), robot.JOINT_NAMES)
        with self.assertRaisesRegex(ValueError, "Missing"):
            robot.joint_indices(source[:-1])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            robot.joint_indices(source + source[:1])
        np.testing.assert_allclose(robot.DEFAULT_Q, [0, 0, -0.4, 0.8, -0.4] * 2 + [0] * 9)
        np.testing.assert_allclose(robot.KP, [500, 700, 700, 700, 30] * 2 + [100] + [60, 20, 10, 10] * 2)
        np.testing.assert_allclose(robot.KD, [5, 10, 10, 10, 2.5] * 2 + [5] + [3, 1.5, 1, 1] * 2)
        np.testing.assert_allclose(robot.VELOCITY, [23, 23, 23, 14, 9] * 2 + [23] + [9, 9, 20, 20] * 2)
        np.testing.assert_allclose(robot.ACTION_SCALE, 0.25)

    def test_home_on_floor_and_control_step(self):
        model = robot.build_model(visuals=False)
        self.assertEqual(model.nmesh, 0)
        self.assertAlmostEqual(model.body_mass.sum(), 51.649896)
        data = mujoco.MjData(model)
        robot.reset_home(model, data, x=1.0)
        np.testing.assert_allclose(data.qpos[:7], [1, 0, 0.98, 1, 0, 0, 0])
        np.testing.assert_allclose(data.qpos[7:], robot.DEFAULT_Q)
        np.testing.assert_allclose(data.qvel, 0)
        floor = model.geom("floor").id
        contacts = set()
        for contact in data.contact:
            self.assertIn(floor, contact.geom)
            contacts.add(model.geom(next(g for g in contact.geom if g != floor)).name)
        self.assertEqual(contacts, {f"{side}_foot{i}_collision" for side in ("left", "right") for i in (1, 2, 5, 6)})
        for side in ("left", "right"):
            sole = data.body(f"{side}_sole_link").xpos
            self.assertLess(abs(sole[2]), 0.002)
            np.testing.assert_allclose(sole - data.body(f"{side}_ankle_link").xpos, robot.SOLE_POINTS[-1])
        np.testing.assert_allclose(robot.SOLE_RAILS[:, :, 2], -0.07)
        for _ in range(robot.DECIMATION):
            tau = robot.KP * (robot.DEFAULT_Q - data.qpos[7:]) - robot.KD * data.qvel[6:]
            data.ctrl[:] = np.clip(tau, -robot.EFFORT, robot.EFFORT)
            mujoco.mj_step(model, data)
        self.assertAlmostEqual(data.time, 0.02)
        self.assertTrue(np.isfinite(data.qpos).all())

    def test_visual_model_and_optical_frame(self):
        model = robot.build_model(floor=False)
        self.assertEqual(model.nmesh, 21)
        data = mujoco.MjData(model)
        robot.reset_home(model, data)
        self.assertEqual(data.ncon, 0)
        site = data.site("d435_left_imager_link")
        camera = model.camera(robot.CAMERA_NAME)
        self.assertAlmostEqual(camera.fovy[0], 58)
        np.testing.assert_allclose(data.cam_xpos[camera.id], site.xpos)
        # MuJoCo and optical coordinates have opposite forward and up axes.
        rotation = data.cam_xmat[camera.id].reshape(3, 3)
        np.testing.assert_allclose(rotation, site.xmat.reshape(3, 3) @ np.diag([1, -1, -1]), atol=1e-10)
        np.testing.assert_allclose(-rotation[:, 2], [0.63209, 0, -0.77490], atol=1e-5)
        model.actuator_trnid[0, 0] = 2
        with self.assertRaisesRegex(ValueError, "order"):
            robot.validate_model(model)

    def test_loopable_accad_arm_commands(self):
        library = ArmMotions()
        sources = sorted((DATA_DIR / "motions" / "g1" / "falcon_accad_all").glob("*.npz"))
        self.assertEqual(len(library), len(sources))
        index = np.random.default_rng(0).integers(len(sources))
        q = library.sample(np.random.default_rng(0))
        with np.load(sources[index]) as source:
            # At 50 Hz frame 25 should finish the initial 0.5 s blend. The
            # selected clip starts inside the H1 angle and rate limits.
            np.testing.assert_allclose(q[25], source["joint_pos"][0, [22, 23, 24, 25, 29, 30, 31, 32]])
        arm = robot.joint_indices(robot.JOINT_NAMES, robot.UPPER_NAMES)
        margin = 0.05 * (robot.Q_MAX[arm] - robot.Q_MIN[arm])
        for trajectory in library._clips:
            np.testing.assert_array_equal(trajectory[0], robot.DEFAULT_Q[arm])
            np.testing.assert_array_equal(trajectory[-1], trajectory[0])
            self.assertTrue(np.all(trajectory >= robot.Q_MIN[arm] + margin))
            self.assertTrue(np.all(trajectory <= robot.Q_MAX[arm] - margin))
            speed = np.abs(np.diff(trajectory, axis=0)) / robot.CONTROL_DT
            self.assertTrue(np.all(speed <= 0.8 * robot.VELOCITY[arm] + 1e-5))
