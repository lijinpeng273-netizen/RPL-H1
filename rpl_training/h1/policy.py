"""H1 locomotion policies for the ten leg joints and waist yaw."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.distributions import Independent, Normal

from . import robot
from .environment import FRAME_DIM, HISTORY, ODOM_DIM, PRIV_DIM
from .memory import FGNEncoder, MemoryConfig
from .terrain import EXPERT_FOR, EXPERTS

ACTION_DIM = len(robot.LOWER_NAMES)
STATE = HISTORY * FRAME_DIM


def _mlp(in_dim, out_dim, tiny):
    widths = (64, 32) if tiny else (512, 256, 256, 128)
    layers = []
    for width in widths:
        layers.extend((nn.Linear(in_dim, width), nn.ELU()))
        in_dim = width
    head = nn.Linear(in_dim, out_dim)
    nn.init.orthogonal_(head.weight, gain=0.01 if out_dim > 1 else 1.0)
    nn.init.zeros_(head.bias)
    return nn.Sequential(*layers, head)


class HeightPolicy(nn.Module):
    """RPL's height-map CNN followed by the teacher action or scalar value head."""

    def __init__(self, tiny, *, critic=False):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Unflatten(-1, (1, 16, 10)),
            nn.Conv2d(1, 16, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(16, 16, 4, 2, 1),
            nn.ReLU(),
            nn.Flatten(),
        )
        state = PRIV_DIM * HISTORY if critic else STATE
        self.critic = critic
        self.head = _mlp(state + 16 * 4 * 2, 1 if critic else ACTION_DIM, tiny)

    def forward(self, state, scan):
        out = self.head(torch.cat((state, self.encoder(scan)), dim=1))
        return out.squeeze(-1) if self.critic else out


class Student(nn.Module):
    """Inference needs only the measured state, commands, camera and reset masks."""

    def __init__(self, tiny):
        super().__init__()
        config = MemoryConfig.tiny() if tiny else MemoryConfig()
        self.memory = FGNEncoder(FRAME_DIM, config, odom_dim=ODOM_DIM)
        self.head = _mlp(STATE + self.memory.output_dim, ACTION_DIM, tiny)

    def forward(self, state, depth, fresh, reset, memory, slot=None):
        frame = state[:, -FRAME_DIM:]
        feature, memory, terrain, delta = self.memory.step(
            frame, depth, memory, fresh, reset, odom_obs=frame[:, :ODOM_DIM], replay_slot=slot
        )
        action = self.head(torch.cat((state, feature), dim=1))
        return action, memory, terrain, delta


class H1Policy(nn.Module):
    def __init__(self, mode, tiny=False):
        super().__init__()
        if mode not in ("teacher", "distill", "hybrid"):
            raise ValueError(f"Unknown mode {mode}")
        self.mode = mode
        self.actor = HeightPolicy(tiny) if mode == "teacher" else Student(tiny)
        self.critic = None
        if mode != "distill":
            self.critic = HeightPolicy(tiny, critic=True)
            std = 0.8 if mode == "teacher" else 0.15
            self.log_std = nn.Parameter(torch.full((ACTION_DIM,), math.log(std)))

    def distribution(self, mean, ppo=1.0):
        # Reuse the same positive exploration scale for both collection and replay.
        scale = 0.2 + 0.8 * math.sqrt(ppo) if self.mode == "hybrid" else 1.0
        std = self.log_std.clamp(math.log(0.03), math.log(1.5)).exp() * scale
        # All 11 coordinates form a single action, with one likelihood ratio per step.
        return Independent(Normal(mean, std), 1)


@torch.no_grad()
def teacher_targets(teachers, obs):
    """The same frozen stairs expert supervises both directions."""
    if set(teachers) != set(EXPERTS):
        raise ValueError(f"Expected frozen H1 teachers for {EXPERTS}")
    target = obs["clean"].new_empty((len(obs["route"]), ACTION_DIM))
    covered = 0
    for name, teacher in teachers.items():
        mask = torch.zeros_like(obs["route"], dtype=torch.bool)
        for route, owner in enumerate(EXPERT_FOR):
            if name == owner:
                mask |= obs["route"] == route
        ids = mask.nonzero(as_tuple=True)[0]
        if ids.numel():
            covered += ids.numel()
            target[ids] = teacher(obs["clean"][ids], obs["scan"][ids])
    if covered != len(target):
        raise ValueError("Missing terrain route for H1 teacher labels")
    return target


class Mirror(nn.Module):
    """Sagittal reflection for teacher consistency, including the single waist yaw."""

    def __init__(self):
        super().__init__()

        def other(name):
            return name.replace("left_", "right_") if name.startswith("left_") else name.replace("right_", "left_")

        ids = [robot.LOWER_NAMES.index(other(n)) for n in robot.LOWER_NAMES]
        signs = [-1 if "yaw" in n or "roll" in n or n == "torso_joint" else 1 for n in robot.LOWER_NAMES]
        self.register_buffer("index", torch.tensor(ids))
        self.register_buffer("sign", torch.tensor(signs))
        # Gyro, gravity, q, dq, previous actions and the eight task commands.
        frame_index = list(range(6)) + [6 + block * ACTION_DIM + i for block in range(3) for i in ids]
        frame_index += list(range(ODOM_DIM, FRAME_DIM))
        frame_sign = [-1, 1, -1, 1, -1, 1] + signs * 3 + [1, -1, -1, 1, -1, -1, 1, 1]
        self.register_buffer("frame_index", torch.tensor(frame_index))
        self.register_buffer("frame_sign", torch.tensor(frame_sign))

    def observations(self, clean, scan):
        frames = clean.reshape(-1, HISTORY, FRAME_DIM)
        state = frames.index_select(2, self.frame_index) * self.frame_sign
        return state.flatten(1), scan.reshape(-1, 16, 10).flip(-1).flatten(1)

    def actions(self, action):
        return action.index_select(1, self.index) * self.sign
