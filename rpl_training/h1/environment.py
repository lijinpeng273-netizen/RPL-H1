"""MuJoCo H1 rollouts shared by the three terrain experts and both students."""

from __future__ import annotations

from dataclasses import dataclass
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from . import robot
from .motion import ArmMotions
from .perception import CAMERA_INTERVAL, DEPTH_SHAPE, SCAN_XY, SOLE_PROBES, DepthCamera, yaw_rotation
from .rewards import RewardInputs, RewardState, compute_rewards
from .terrain import EXPERTS, HALF_WIDTH, MIX, PIT, ROUTES, Course

HISTORY = 5
ODOM_DIM = 6 + 3 * len(robot.JOINT_NAMES)  # gyro, gravity, q, dq, previous action
FRAME_DIM = ODOM_DIM + 8 + len(robot.UPPER_NAMES)  # commands except global heading, arm targets
PRIV_DIM = FRAME_DIM + 5  # base velocity, loads
DT = robot.CONTROL_DT
OUT, WAIT, BACK = range(3)


def _velocity(model, data, body, *, local=False):
    twist = np.empty(6)
    mj.mj_objectVelocity(model, data, mj.mjtObj.mjOBJ_XBODY, int(body), twist, int(local))
    return twist


def _stack(rows):
    return {key: np.stack([row[key] for row in rows]) for key in rows[0]}


def _routes(expert, n, rng):
    if expert in ("stones", "slopes"):
        return np.full(n, ROUTES.index(expert))
    weights = (0, 0, 0.5, 0.5) if expert == "stairs" else MIX
    # Stratify even small batches. Include every available route when possible.
    points = (np.arange(n) + rng.random()) / n
    routes = np.searchsorted(np.cumsum(weights), points, side="right")
    possible = np.flatnonzero(weights)
    if n >= len(possible):
        for route in possible:
            if route not in routes:
                largest = np.bincount(routes).argmax()
                routes[np.flatnonzero(routes == largest)[0]] = route
    return rng.permutation(routes)


@dataclass
class Transition:
    obs: dict
    reward: np.ndarray
    done: np.ndarray
    timeout: np.ndarray
    failed: np.ndarray
    success: np.ndarray
    x: np.ndarray  # world position before any auto-reset
    terminal: dict | None  # critic inputs just BEFORE the auto-reset of timeout rows
    terms: dict


class World:
    """One independent course. Recompile static terrain only at episode boundaries."""

    def __init__(self, route, rng, motions, camera, randomize, max_steps):
        self.route = int(route)
        self.name = ROUTES[self.route]
        self.rng = rng
        self.motions = motions
        self.camera = camera
        self.randomize = randomize
        self.max_steps = max_steps
        self.depth = np.zeros(DEPTH_SHAPE, np.float32)

    def reset(self, level, scale, dr, reverse=False):
        self.level = int(level)
        self.scale = max(0, (scale - 0.1) / 0.9)  # introduce arm motion after initial stabilization
        self.course = Course.generate(self.name, self.level, self.rng)
        root = robot.model_xml(visuals=False)
        dr = dr if self.randomize else 0
        friction = 1 + dr * self.rng.uniform(-0.4, 0.3)
        self.course.add_to(root, friction)
        self.model = m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        robot.validate_model(m)
        self.data = d = mj.MjData(m)

        def pair(name):
            return np.array([m.body(side + "_" + name + "_link").id for side in ("left", "right")])

        self.soles, self.ankles = pair("sole"), pair("ankle")
        self.knees, self.hands = pair("knee"), pair("hand")
        self.base, self.torso = m.body("pelvis").id, m.body("torso_link").id
        self.kp = robot.KP * (1 + dr * self.rng.uniform(-0.1, 0.1, m.nu))
        self.kd = robot.KD * (1 + dr * self.rng.uniform(-0.1, 0.1, m.nu))
        limit = robot.EFFORT * (1 - dr * self.rng.uniform(0, 0.1, m.nu))
        m.actuator_ctrlrange[:] = np.stack((-limit, limit), axis=1)
        m.dof_frictionloss[6:] = dr * self.rng.uniform(0, 0.015, m.nu) * robot.EFFORT
        # MuJoCo mixes same-priority contact friction with max(), so set both surfaces.
        m.geom_friction[:, 0] = friction
        self.load = -self.rng.uniform(0, 25, 2) * scale if self.randomize else np.zeros(2)
        self.clip = self.motions.sample(self.rng)
        self.phase = BACK if reverse else OUT
        self.crossed = False
        self.steps = self.wait_left = 0
        self.speed = self.rng.uniform(0.35, 0.85)
        self.stance = self.rng.uniform([-0.22, -0.05, -0.08, -0.10], [0.22, 0.05, 0.08, 0.0]) * scale
        x, z = (self.course.target, self.course.rise) if reverse else (0, 0)
        robot.reset_home(m, d, x=x, z=z + robot.BASE_HEIGHT)
        self.pose = np.array([x, 0, 0.0])
        self.action = np.zeros(m.nu)
        self.ee = np.zeros((2, 6))
        self.clean = np.zeros((HISTORY, FRAME_DIM), np.float32)
        self.noisy = np.zeros_like(self.clean)
        self.priv = np.zeros((HISTORY, PRIV_DIM), np.float32)
        self._sensors()
        return self._observe()

    def _sensors(self):
        m, d = self.model, self.data
        self.rot = d.xmat.reshape(-1, 3, 3)
        self.gravity = -self.rot[:, 2]
        self.base_twist = _velocity(m, d, self.base, local=True)
        self.gyro = d.sensor("imu-angular-velocity").data
        self.xyz = d.qpos[:3]
        base = self.rot[self.base]
        self.yaw = np.arctan2(base[1, 0], base[0, 0])
        self.rotation = yaw_rotation(self.yaw)
        ground = self.course.height(SCAN_XY @ self.rotation.T + self.xyz[:2])
        self.scan = (self.xyz[2] - robot.BASE_HEIGHT - ground).clip(-0.5, 0.5).astype(np.float32)
        valid = ground[ground > PIT]
        # Do not treat the gap between two stones as the walking surface.
        local = 0 if self.name == "stones" or not valid.size else np.median(valid)
        self.height = self.xyz[2] - local
        self.spread = np.ptp(valid) if valid.size else 0.0

    def _observe(self):
        d = self.data
        start = self.steps == 0
        self.command = np.zeros(9)
        self.command[8] = robot.BASE_HEIGHT
        if self.phase == WAIT:
            self.command[5:9] += self.stance
        else:
            self.command[0] = self.speed if self.phase == OUT else -0.8 * self.speed
            self.command[1] = np.clip(-self.xyz[1], -0.25, 0.25)
            self.command[2] = np.clip(-self.yaw, -0.7, 0.7)
            self.command[4] = 1
        self.ref = self.scale * self.clip[self.steps % len(self.clip)]
        # Use the torso IMU, not the simulator's unobservable floating base velocity.
        sensors = np.concatenate(
            (0.25 * self.gyro, self.gravity[self.torso], d.qpos[7:] - robot.DEFAULT_Q, 0.05 * d.qvel[6:], self.action)
        )
        cmd = np.r_[self.command[:3], self.command[4:8], 2 * (self.command[8] - robot.BASE_HEIGHT)]
        frame = np.concatenate((sensors, cmd, self.ref))
        noisy = frame.copy()
        if self.randomize and self.camera:
            noisy[:3] += self.rng.normal(0, 0.25 * 0.0005, 3)
            noisy[3:6] += self.rng.uniform(-0.01, 0.01, 3)
            noisy[6:25] += self.rng.uniform(-0.01, 0.01, 19)
            noisy[25:44] += self.rng.uniform(-0.1, 0.1, 19)
        for buf, row in (
            (self.clean, frame),
            (self.noisy, noisy),
            (self.priv, np.r_[frame, 2 * self.base_twist[3:], self.load / 25]),
        ):
            if start:
                buf[:] = row
            else:
                buf[:-1] = buf[1:]
                buf[-1] = row
        obs = dict(clean=self.clean.flatten(), priv=self.priv.flatten(), scan=self.scan, route=self.route, reset=start)
        if self.camera:
            fresh = self.steps % CAMERA_INTERVAL == 0
            if fresh:
                self.depth = self.camera.render(self.model, d, self.rng, self.randomize)
            dx, dy = yaw_rotation(self.pose[2]).T @ (self.xyz[:2] - self.pose[:2])
            angle = (self.yaw - self.pose[2] + np.pi) % (2 * np.pi) - np.pi
            self.pose[:] = (*self.xyz[:2], self.yaw)
            obs.update(
                state=self.noisy.flatten(), depth=self.depth, fresh=fresh, odom=np.array([dx, dy, angle], np.float32)
            )
        return obs

    def _foot_forces(self):
        # The contact normal points from geom[0] to geom[1]; MuJoCo reports
        # the wrench on geom[1] in the contact frame.
        forces = np.zeros((2, 3))
        wrench = np.empty(6)
        for i, contact in enumerate(self.data.contact):
            bodies = self.model.geom_bodyid[contact.geom]
            for foot, ankle in enumerate(self.ankles):
                if bodies[0] == ankle or bodies[1] == ankle:
                    mj.mj_contactForce(self.model, self.data, i, wrench)
                    sign = 1 if bodies[1] == ankle else -1
                    forces[foot] += sign * (wrench[:3] @ contact.frame.reshape(3, 3))
        return forces

    def advance(self, action):
        m, d = self.model, self.data
        prev_dq = d.qvel[6:].copy()
        target = robot.DEFAULT_Q + robot.ACTION_SCALE * action
        d.xfrc_applied[self.hands, 2] = self.load
        lo, hi = m.actuator_ctrlrange.T
        for _ in range(robot.DECIMATION):
            pd = self.kp * (target - d.qpos[7:]) - self.kd * d.qvel[6:]
            d.ctrl[:] = pd.clip(lo, hi)
            mj.mj_step(m, d)
        mj.mj_forward(m, d)
        self._sensors()
        feet = d.xpos[self.soles]
        rot = self.rot[self.soles]
        probes = feet[:, None] + SOLE_PROBES @ rot[:, :, :2].transpose(0, 2, 1)
        samples = probes[:, :50, 2] - self.course.height(probes[:, :50, :2])
        ee = np.array([_velocity(m, d, body) for body in self.hands])
        x, y, z = self.xyz
        g = self.gravity[self.base]
        failed = bool(
            max(abs(g[0]), abs(g[1])) > 0.8
            or g[2] > 0
            or self.height < 0.3
            or z < min(self.course.rise, 0) + 0.3
            or abs(y) > HALF_WIDTH
            or x < -1.2
            or x > self.course.finish + 1.5
        )
        row = dict(
            terrain=self.name,
            level=self.level,
            command=self.command,
            q=d.qpos[7:],
            dq=d.qvel[6:],
            prev_dq=prev_dq,
            torque=d.ctrl,
            action=action,
            prev_action=self.action,
            base_vel=self.base_twist[3:],
            base_omega=self.base_twist[:3],
            gravity=g,
            base_height=self.height,
            yaw=self.yaw,
            torso_gravity=self.gravity[self.torso],
            torso_omega=self.gyro,
            feet_pos=feet,
            feet_force=self._foot_forces(),
            feet_vel=np.array([_velocity(m, d, body)[3:] for body in self.soles]),
            feet_gravity=self.gravity[self.soles],
            feet_yaw=np.arctan2(rot[:, 1, 0], rot[:, 0, 0]),
            knees_pos=d.xpos[self.knees],
            foot_samples=samples,
            edge=self.course.at_edge(probes[:, 50:, :2]),
            arm_ref=self.ref,
            terminated=failed,
            ee_vel=ee[:, 3:],
            ee_omega=ee[:, :3],
            prev_ee_vel=self.ee[:, 3:],
            prev_ee_omega=self.ee[:, :3],
            hand_force_z=self.load,
            height_range=self.spread,
            reset=self.steps == 0,
        )
        self.action, self.ee = action, ee
        self.steps += 1
        success = self.phase == BACK and x <= 0 and not failed
        if self.phase == OUT and x >= self.course.target:
            self.crossed = True
            self.phase = WAIT
            self.wait_left = round(self.rng.uniform(1, 20 if self.rng.random() < 0.2 else 4) / DT)
        elif self.phase == WAIT:
            self.wait_left -= 1
            if self.wait_left == 0:
                self.phase = BACK
        timeout = self.steps >= self.max_steps and not (failed or success)
        return row, self._observe(), success, timeout


class H1Batch:
    """expert=None runs the mixed student task, with a single camera per robot."""

    def __init__(self, n, expert=None, *, seed=1, max_steps=2500, randomize=True, curriculum=None):
        if n < 1 or max_steps < 1 or (expert is not None and expert not in EXPERTS):
            raise ValueError("Invalid H1 batch size, expert or episode length")
        self.n, self.expert = n, expert
        self.rng = rng = np.random.default_rng(seed)
        self.contact = RewardState.zeros(n)
        self.scale = 0.1
        self.penalty = 0.1 if expert else 1.0
        self.length = 0.0
        self.levels = np.zeros(n, dtype=int)
        routes = _routes(expert, n, rng)
        if curriculum is not None:
            self.scale, self.penalty, self.length = curriculum["scale"], curriculum["penalty"], curriculum["length"]
            self.levels[:] = curriculum["levels"]
            routes = curriculum["routes"]
        motions = ArmMotions()
        camera = None if expert else DepthCamera()
        self.worlds = [
            World(r, np.random.default_rng(rng.integers(2**32)), motions, camera, randomize, max_steps) for r in routes
        ]
        self.obs = _stack([self._reset(i) for i in range(n)])

    def curriculum(self):
        return dict(
            scale=self.scale,
            penalty=self.penalty,
            length=self.length,
            levels=self.levels.tolist(),
            routes=[w.route for w in self.worlds],
        )

    def _reset(self, i):
        # A teacher can practice reverse travel immediately from the far platform.
        # Students must see their own route before reversing; never reset at WAIT.
        reverse = self.expert is not None and self.rng.random() < 0.5
        w = self.worlds[i]
        if (self.expert == "stairs" and self.n < 2) or (self.expert is None and self.n < len(ROUTES)):
            w.route = int(_routes(self.expert, 1, self.rng)[0])
            w.name = ROUTES[w.route]
        return w.reset(self.levels[i], self.scale, self.penalty, reverse)

    def step(self, actions):
        actions = np.asarray(actions)
        if actions.shape != (self.n, len(robot.JOINT_NAMES)) or not np.isfinite(actions).all():
            raise ValueError("Expected finite [N,19] H1 actions")
        actions = actions.clip(-robot.ACTION_CLIP, robot.ACTION_CLIP)
        results = [w.advance(a) for w, a in zip(self.worlds, actions)]
        rows, observations, success, timeout = zip(*results)
        inputs = RewardInputs(**_stack(rows))
        lower, upper, terms = compute_rewards(inputs, self.contact, DT, self.penalty)
        success, timeout = np.asarray(success, bool), np.asarray(timeout, bool)
        done = inputs.terminated | success | timeout
        x = np.array([w.xyz[0] for w in self.worlds])
        observations = list(observations)
        terminal = None
        if timeout.any():
            terminal = _stack([{k: observations[i][k] for k in ("priv", "scan")} for i in np.flatnonzero(timeout)])
        if done.any():
            ids = np.flatnonzero(done)
            mean = np.mean([self.worlds[i].steps for i in ids])
            self.length = float(0.95 * self.length + 0.05 * mean if self.length else mean)
            direction = int(self.length > 210) - int(self.length < 200)
            self.scale = float(np.clip(self.scale + (0.02 if self.expert else 0.05) * direction, 0, 1))
            if self.expert:
                delta = int(self.length > 210) - int(self.length < 40)
                self.penalty = float(np.clip(self.penalty + 0.00001 * delta, 0, 1))
            for i in ids:
                w = self.worlds[i]
                # Give credit for crossing the outbound course, even if the
                # return timed out. A fall always reduces difficulty.
                promote = success[i] or (timeout[i] and w.crossed)
                self.levels[i] = np.clip(self.levels[i] + (1 if promote else -1), 0, 9)
                observations[i] = self._reset(i)
        self.obs = _stack(observations)
        return Transition(
            self.obs, np.stack((lower, upper), 1), done, timeout, inputs.terminated, success, x, terminal, terms
        )
