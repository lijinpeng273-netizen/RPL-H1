"""RPL ACCAD arm commands for the eight actuated H1 shoulder and elbow axes."""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from rpl_training.h1 import robot
from rpl_training.paths import DATA_DIR, PACKAGE_DIR

_CLIP_DIR = DATA_DIR / "motions" / "g1" / "falcon_accad_all"
_G1_XML = PACKAGE_DIR.parent / "rpl_sim2sim" / "assets" / "g1_29dof_freebase.xml"
_ARM = robot.joint_indices(robot.JOINT_NAMES, robot.UPPER_NAMES)
_HOME = robot.DEFAULT_Q[_ARM]
_MARGIN = 0.05 * (robot.Q_MAX[_ARM] - robot.Q_MIN[_ARM])
_MAX_SPEED = 0.8 * robot.VELOCITY[_ARM]


def _arm_columns() -> np.ndarray:
    # scripts/convert_falcon_motion_pkl.py prepends xyz + a quaternion to
    # FALCON's 29 ordered DoFs. Read its MJCF without loading the G1 meshes.
    g1 = ET.parse(_G1_XML)
    names = [j.attrib["name"] for j in g1.findall("worldbody//joint") if j.get("type") != "free"]
    if len(names) != 29:
        raise ValueError("ACCAD clips require the FALCON G1 29-axis joint order")
    return 7 + robot.joint_indices(names, robot.UPPER_NAMES)


def _load_clip(path: Path, columns: np.ndarray) -> np.ndarray:
    with np.load(path, allow_pickle=False) as clip:
        fps = float(clip["fps"].item())
        positions = clip["joint_pos"]
    if positions.ndim != 2 or positions.shape[1] != 36 or not len(positions) or not 0 < fps < np.inf:
        raise ValueError(f"Invalid G1 joint_pos or fps in {path}")
    # Both robots have local Y, X, Z, Y axes and forearms pointing forward
    # at zero elbow angle. This preserves joint angles, not Cartesian reach.
    q = positions[:, columns]
    if not np.isfinite(q).all():
        raise ValueError(f"Non-finite arm angles in {path}")
    q = np.clip(q, robot.Q_MIN[_ARM] + _MARGIN, robot.Q_MAX[_ARM] - _MARGIN)

    # Add half-second smoothstep ramps. Only slow intervals that would exceed
    # a joint's reference speed, keeping all eight axes on a common timeline.
    s = np.linspace(0, 1, max(2, round(0.5 * fps)) + 1)[:-1, None]
    weight = s**2 * (3 - 2 * s)
    start = _HOME + weight * (q[0] - _HOME)
    end = _HOME + weight[::-1] * (q[-1] - _HOME)
    q = np.vstack((start, q, end))
    min_dt = (np.abs(np.diff(q, axis=0)) / _MAX_SPEED).max(axis=1)
    times = np.r_[0.0, np.cumsum(np.maximum(min_dt, 1.0 / fps))]
    steps = np.arange(int(np.ceil(times[-1] / robot.CONTROL_DT)) + 1) * robot.CONTROL_DT
    return np.column_stack([np.interp(steps, times, angles) for angles in q.T]).astype(np.float32)


class ArmMotions:
    """Precompute one batch-wide library of loopable absolute angles in radians."""

    def __init__(self):
        columns = _arm_columns()
        self._clips = tuple(_load_clip(path, columns) for path in sorted(_CLIP_DIR.glob("*.npz")))
        if not self._clips:
            raise FileNotFoundError(f"No ACCAD motion clips found in {_CLIP_DIR}")

    def __len__(self) -> int:
        return len(self._clips)

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        """Sample a [steps, 8] trajectory that can be scaled per environment."""
        return self._clips[rng.integers(len(self))].copy()
