"""Single H1 depth camera and the separate privileged 16 by 10 terrain scan."""

from __future__ import annotations

import math

import mujoco as mj
import numpy as np

from . import robot

HEIGHT_DIM = 16 * 10
CAMERA_INTERVAL = round(1 / (robot.CAMERA_HZ * robot.CONTROL_DT))
DEPTH_SHAPE = (2, robot.CAMERA_HEIGHT, robot.CAMERA_WIDTH)
SCAN_XY = np.stack(np.meshgrid(np.arange(16) * 0.1 - 0.75, np.arange(10) * 0.1 - 0.45, indexing="ij"), axis=-1).reshape(
    -1, 2
)
# Coordinates measured from the sole_link, centered between heel and toe.
SOLE_XY = np.stack(
    np.meshgrid(np.linspace(-0.135, 0.135, 10), np.linspace(-0.012, 0.012, 5), indexing="ij"), axis=-1
).reshape(-1, 2)
EDGE_XY = np.array([[0.144, 0.0], [-0.144, 0.0], [0, 0.015], [0, -0.015]])
SOLE_PROBES = np.concatenate((SOLE_XY, EDGE_XY))


def yaw_rotation(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


def normalize_depth(z):
    """FGN depth and return validity channels. Missing pixels saturate at far."""
    good = (z > 0) & (z < 4.0)
    depth = np.where(good, (np.maximum(z, 0.2) - 0.2) / 3.8, 1.0)
    return np.stack((depth, good)).astype(np.float32)


class DepthCamera:
    """Cast rays against the actual course and robot collision shapes without a display."""

    def __init__(self):
        h, w = DEPTH_SHAPE[1:]
        y, x = np.indices((h, w))
        f = h / (2 * math.tan(math.radians(robot.CAMERA_FOVY / 2)))
        rays = np.stack(((x + 0.5 - w / 2) / f, (h / 2 - y - 0.5) / f, -np.ones_like(x)), axis=-1).reshape(-1, 3)
        self.rays = rays / np.linalg.norm(rays, axis=1, keepdims=True)
        self.dist = np.empty(w * h)
        self.ids = np.empty(w * h, dtype=np.int32)
        self.groups = np.array([1, 0, 0, 1, 0, 0], dtype=np.uint8)

    def render(self, model, data, rng, noise):
        cam = data.cam(robot.CAMERA_NAME) if hasattr(data, "cam") else data.camera(robot.CAMERA_NAME)
        rays = np.ascontiguousarray(self.rays @ cam.xmat.reshape(3, 3).T)
        # Torso-mounted sensor. Exclude its own body while retaining arm / leg occlusions.
        mj.mj_multiRay(
            model,
            data,
            cam.xpos,
            rays.ravel(),
            self.groups,
            True,
            model.body("torso_link").id,
            self.ids,
            self.dist,
            None,
            len(rays),
            8.0,
        )
        z = -self.dist * self.rays[:, 2]  # optical-axis depth, not Euclidean range
        if noise:
            z += rng.normal(0, 0.004, len(z)) * np.square(np.clip(z, 0, 4))
            z[rng.random(len(z)) < 0.035] = -1
        return normalize_depth(z.reshape(DEPTH_SHAPE[1:]))
