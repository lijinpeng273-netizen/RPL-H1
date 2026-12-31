"""RPL terrain families. The simulator, privileged scan and sole checks share geometry."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np

ROUTES = ("stones", "slopes", "stairs_up", "stairs_down")
EXPERTS = ("stones", "slopes", "stairs")
EXPERT_FOR = ("stones", "slopes", "stairs", "stairs")
MIX = (0.35, 0.15, 0.25, 0.25)
PIT = -2.1
START = 0.55
HALF_WIDTH = 1.45


def _numbers(values):
    return " ".join(f"{x:.10g}" for x in values)


@dataclass
class Course:
    """Terrain centered on the +X axis, with flat departure and arrival platforms."""

    name: str
    level: int
    length: float
    rise: float
    boxes: np.ndarray  # rows x_min, x_max, y_min, y_max, surface Z

    @property
    def finish(self):
        return START + self.length

    @property
    def target(self):
        return self.finish + 0.48

    @classmethod
    def generate(cls, name, level, rng):
        if name not in ROUTES or not 0 <= level <= 9:
            raise ValueError(f"Invalid course {name}/{level}")
        difficulty = level / 9
        boxes = []
        rise = 0.0
        if name == "stones":
            # H1 sole length 30 cm. Two columns with individual heights and lateral jitter.
            side = rng.uniform(0.43, 0.47) - 0.125 * difficulty
            gap = 0.015 + difficulty * rng.uniform(0.08, 0.21)
            stride = side + gap
            for i in range(6):
                x = START + stride * i + gap * 0.5
                center = rng.uniform(-0.04, 0.04) * difficulty
                for sign in (-1, 1):
                    y = center + sign * (side / 2 + 0.015 + difficulty * rng.uniform(0.0, 0.044))
                    boxes.append([x, x + side, y - side / 2, y + side / 2, rng.uniform(-0.045, 0.045) * difficulty])
            length = 6 * stride
        elif name.startswith("stairs"):
            sign = 1 if name == "stairs_up" else -1
            tread = rng.uniform(0.34, 0.39) - 0.035 * difficulty
            length = 6 * tread
            for i in range(6):
                rise += sign * (0.018 + rng.uniform(0.148, 0.194) * difficulty)
                x = START + tread * i
                boxes.append([x, x + tread, -HALF_WIDTH, HALF_WIDTH, rise])
        else:
            length = 2.5
            rise = rng.choice([-1, 1]) * length * (0.025 + difficulty * rng.uniform(0.34, 0.49))
        boxes.extend(
            [
                [-1.8, START, -HALF_WIDTH, HALF_WIDTH, 0.0],
                [START + length, START + length + 1.8, -HALF_WIDTH, HALF_WIDTH, rise],
            ]
        )
        return cls(name, level, length, rise, np.asarray(boxes))

    def add_to(self, root: ET.Element, friction: float):
        world = root.find("worldbody")

        def box(pos, half, angle=0.0):
            ET.SubElement(
                world,
                "geom",
                type="box",
                group="0",
                pos=_numbers(pos),
                size=_numbers(half),
                quat=_numbers((math.cos(angle / 2), 0, math.sin(angle / 2), 0)),
                friction=f"{friction} 0.005 0.0001",
                contype="1",
                conaffinity="1",
            )

        box((2, 0, PIT - 0.1), (8, 5, 0.1))
        for left, right, low, high, z in self.boxes:
            box(
                ((left + right) / 2, (low + high) / 2, (z + PIT) / 2),
                ((right - left) / 2, (high - low) / 2, (z - PIT) / 2),
            )
        if self.name == "slopes":
            pitch = -math.atan2(self.rise, self.length)
            thickness = 0.06
            box(
                (START + self.length / 2 - thickness * math.sin(pitch), 0, self.rise / 2 - thickness * math.cos(pitch)),
                (math.hypot(self.length, self.rise) / 2, HALF_WIDTH, thickness),
                pitch,
            )

    def height(self, xy):
        """Vectorized height of the traversable surfaces at [..., 2] world points."""
        x, y = np.moveaxis(xy, -1, 0)
        left, right, low, high, z = self.boxes.T
        inside = (x[..., None] >= left) & (x[..., None] <= right) & (y[..., None] >= low) & (y[..., None] <= high)
        result = np.where(inside, z, PIT).max(axis=-1)
        if self.name == "slopes":
            ramp = (x >= START) & (x <= self.finish) & (np.abs(y) <= HALF_WIDTH)
            result = np.where(ramp, self.rise * (x - START) / self.length, result)
        return result

    def at_edge(self, xy, margin=0.05):
        """Check four footprint probes per foot against a dilated 5 cm boundary."""
        if self.name != "stones":
            return np.zeros(2, dtype=bool)
        x, y = xy[..., 0, None], xy[..., 1, None]
        left, right, low, high, _ = self.boxes.T
        distance = np.minimum(np.minimum(x - left, right - x), np.minimum(y - low, high - y))
        return (np.abs(distance) <= margin).any(axis=(-1, -2))
