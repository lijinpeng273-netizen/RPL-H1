# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""H1 adaptation of Forget-Me-Not's stones/fgn.yaml actor, in standalone PyTorch.

Adapted from forget_me_not/algorithms/modules/{memory,memory_backbones/
forget_me_not_memory,memory_backbones/transformer_xl}.py. This version uses
explicit per-environment camera arrivals and episode starts, a command-free H1
GRU odometer without the original robot's mirror mapping, and a batch-first
state. It retains gradients within a replay segment. The RPL trainer supplies
the policy, critic, terrain and odometry targets and detaches between segments.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class MemoryConfig:
    width: int = 256
    heads: int = 8
    layers: int = 6
    feedforward: int = 1024
    readout: int = 64
    vision: int = 64
    cnn_channels: tuple[int, int, int] = (16, 32, 32)
    recent: int = 40
    long_term: int = 160
    long_term_stride: int = 8
    camera_interval_s: float = 0.1

    @classmethod
    def tiny(cls) -> MemoryConfig:
        """Exercise all memory operations in short CPU rollouts."""
        return cls(
            width=32,
            heads=4,
            layers=2,
            feedforward=64,
            readout=16,
            vision=16,
            cnn_channels=(4, 8, 8),
            recent=4,
            long_term=8,
        )

    def __post_init__(self):
        if self.heads <= 0 or self.width <= 0 or self.width % 2 or self.width % self.heads:
            raise ValueError("width must be positive, even and divisible by heads")
        if len(self.cnn_channels) != 3 or min(*self.cnn_channels, self.vision, self.readout, self.feedforward) <= 0:
            raise ValueError("Expected three CNN channel counts and positive layer dimensions")
        if min(self.layers, self.recent, self.long_term, self.long_term_stride, self.camera_interval_s) <= 0:
            raise ValueError("Both memory banks, layer count, stride and camera interval must be positive")


class MemoryState(NamedTuple):
    cache: Tensor  # [B, long_term + recent, layers, width], inputs to each layer
    stamp: Tensor  # Camera index of each entry. Zero means empty.
    score: Tensor  # Decaying sum of first-layer attention
    pose: Tensor  # Cached camera-time body poses in the current body frame (m, m, rad)
    frame: Tensor  # Number of camera frames seen in this episode
    vision: Tensor  # Held CNN output
    held: Tensor  # Held Transformer-XL readout
    odom: Tensor  # GRU hidden state
    started: Tensor  # A previous control step exists
    write_slot: Tensor  # Long-term slot overwritten on this step, or -1


def detach_state(state: MemoryState) -> MemoryState:
    """Truncate backpropagation at rollout boundaries without changing values."""
    return MemoryState(*(x.detach() for x in state))


def index_state(state: MemoryState, indices) -> MemoryState:
    """Select environments in the same order as a replay minibatch."""
    return MemoryState(*(x[indices] for x in state))


def _encode(in_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_dim, out_dim), nn.LayerNorm(out_dim, eps=1e-6), nn.ELU())


class _Odometer(nn.Module):
    """Estimate the current displacement in the preceding body's yaw frame."""

    def __init__(self, input_dim: int, width: int):
        super().__init__()
        self.encoder = _encode(input_dim, width)
        self.gru = nn.GRUCell(width, width)
        self.head = nn.Linear(width, 3)
        nn.init.orthogonal_(self.head.weight, gain=0.01)
        nn.init.zeros_(self.head.bias)
        self.register_buffer("limits", torch.tensor([0.1, 0.1, 0.4]))

    def forward(self, obs: Tensor, hidden: Tensor):
        hidden = self.gru(self.encoder(obs.detach()), hidden)
        increment = 0.01 * self.head(hidden)
        return self.limits * torch.tanh(increment / self.limits), hidden


def _advance_pose(pose: Tensor, delta: Tensor, valid: Tensor) -> Tensor:
    # Apply the inverse SE(2) motion to *all* stored camera poses at control rate.
    dx, dy, turn = delta[:, None, :].unbind(-1)
    x, y, yaw = pose.unbind(-1)
    cos, sin = turn.cos(), turn.sin()
    x, y = x - dx, y - dy
    yaw = yaw - turn
    yaw = torch.where(yaw >= math.pi, yaw - math.tau, torch.where(yaw < -math.pi, yaw + math.tau, yaw))
    return torch.stack((cos * x + sin * y, cos * y - sin * x, yaw), -1) * valid[..., None]


def _pose_features(pose: Tensor, rates: Tensor) -> Tensor:
    x, y, yaw = pose.unbind(-1)
    radius = (x.square() + y.square() + 1e-6).sqrt()
    scale = torch.log1p(radius / 2) / radius
    base = torch.stack((yaw.cos(), yaw.sin(), x * scale, y * scale), -1)
    a, b = x[..., None] * rates, y[..., None] * rates
    waves = torch.stack((a.sin(), a.cos(), b.sin(), b.cos()), -1)
    return torch.cat((base, waves.flatten(-2)), -1)


def _write_slot(stamp: Tensor, scores: Tensor, frame: Tensor, count: int, floor: int) -> Tensor:
    """Promote the oldest recent entry only when it beats an eligible long-term entry."""
    kept = stamp[:, :count]
    empty = kept == 0
    old = ~empty & ((frame[:, None] - kept) >= floor)
    protected = old & (old.sum(1, keepdim=True) == 1)
    # Empty slots win first. For equal scores replace the oldest, breaking any
    # remaining tie by slot index. Keep the only entry spanning the age floor.
    cost = scores[:, :count].masked_fill(protected, math.inf).masked_fill(empty, -math.inf)
    lowest = cost.amin(1)
    slot = kept.masked_fill(cost != lowest[:, None], torch.iinfo(kept.dtype).max).argmin(1)
    enters = (stamp[:, count] != 0) & (scores[:, count] > lowest)
    return torch.where(enters, slot, -1)


def _append(bank: Tensor, new: Tensor, chosen: Tensor) -> Tensor:
    """Use the exact same promotion and recent FIFO shift for every entry field."""
    count = chosen.shape[1]
    mask = chosen.view(*chosen.shape, *([1] * (bank.ndim - 2)))
    kept = torch.where(mask, bank[:, count : count + 1], bank[:, :count])
    return torch.cat((kept, bank[:, count + 1 :], new[:, None]), dim=1)


def _projection(in_dim: int, out_dim: int, *, bias: bool = False, std: float = 0.02):
    layer = nn.Linear(in_dim, out_dim, bias=bias)
    nn.init.normal_(layer.weight, std=std)
    if bias:
        nn.init.zeros_(layer.bias)
    return layer


class _RelativeAttention(nn.Module):
    """One pre-norm Transformer-XL block with relative age and SE(2) pose terms."""

    def __init__(self, config: MemoryConfig):
        super().__init__()
        d, h = config.width, config.heads
        self.heads, self.head_dim = h, d // h
        self.norm = nn.LayerNorm(d)
        self.query = _projection(d, d)
        self.key_value = _projection(d, 2 * d)
        self.relative = _projection(d, d)
        self.content_bias = nn.Parameter(torch.randn(h, self.head_dim) * 0.02)
        self.position_bias = nn.Parameter(torch.randn(h, self.head_dim) * 0.02)
        self.pose_bias = nn.Parameter(torch.zeros(h, self.head_dim))
        self.far_map = nn.Parameter(torch.zeros(h, self.head_dim, 4))
        self.pose_map = nn.Parameter(torch.zeros(h, self.head_dim, 24))
        self.pose_read = _projection(h * 24, d, std=0.0)
        self.output = _projection(d, d, bias=True, std=0.01)
        self.feedforward = nn.Sequential(
            nn.LayerNorm(d),
            _projection(d, config.feedforward, bias=True),
            nn.GELU(),
            _projection(config.feedforward, d, bias=True, std=0.01),
        )

    def forward(self, x, cache, valid, near_table, age_idx, far, pose):
        batch = x.shape[0]
        keys = self.norm(torch.cat((cache, x[:, None]), dim=1))
        q = self.query(keys[:, -1]).view(batch, self.heads, self.head_dim)
        k, v = self.key_value(keys).view(batch, -1, 2, self.heads, self.head_dim).unbind(2)
        scores = torch.einsum("bhd,bmhd->bhm", q + self.content_bias, k)
        # Compute each short-range sinusoidal position just once for the batch.
        relative = self.relative(near_table).view(-1, self.heads, self.head_dim)
        by_age = torch.einsum("bhd,thd->bht", q + self.position_bias, relative)
        scores = scores + by_age.gather(2, age_idx[:, None].expand(-1, self.heads, -1))
        far_q = torch.einsum("bhd,hdf->bhf", q + self.position_bias, self.far_map)
        pose_q = torch.einsum("bhd,hdf->bhf", q + self.pose_bias, self.pose_map)
        scores = scores + (far_q @ far.transpose(1, 2)) + (pose_q @ pose.transpose(1, 2))
        scores = scores.masked_fill(~valid[:, None], -math.inf)
        weights = (scores * self.head_dim**-0.5).softmax(-1)
        values = torch.einsum("bhm,bmhd->bhd", weights, v)
        x = x + self.output(values.flatten(1)) + self.pose_read((weights @ pose).flatten(1))
        return x + self.feedforward(x), weights


class FGNEncoder(nn.Module):
    """Fuse 50 Hz proprioception with 10 Hz depth and validity from one camera."""

    def __init__(self, proprio_dim: int, config: MemoryConfig, terrain_dim: int = 160, odom_dim: int | None = None):
        super().__init__()
        self.config = config
        self.proprio_dim = proprio_dim
        self.odom_dim = proprio_dim if odom_dim is None else odom_dim
        d = config.width
        self.output_dim = d + config.readout
        cnn = []
        channels = 2
        for out, stride in zip(config.cnn_channels, (2, 2, 1)):
            cnn.extend((nn.Conv2d(channels, out, 3, stride, padding=1, padding_mode="replicate"), nn.ELU()))
            channels = out
        self.cnn = nn.Sequential(*cnn, nn.Flatten(), _encode(channels * 11 * 18, config.vision))
        self.odometer = _Odometer(self.odom_dim, d)
        self.residual = _encode(proprio_dim + config.vision, d)
        self.memory_input = nn.Sequential(_encode(proprio_dim + config.vision, d), _projection(d, d, bias=True))
        self.layers = nn.ModuleList(_RelativeAttention(config) for _ in range(config.layers))
        self.readout = nn.Sequential(
            nn.LayerNorm(d), _projection(d, config.readout, bias=True), nn.LayerNorm(config.readout, eps=1e-6), nn.ELU()
        )
        self.terrain_head = nn.Linear(config.readout, terrain_dim)
        self.age_offset = _projection(d, 1, bias=True, std=0.0)
        inv = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        angles = torch.arange(config.recent + 1)[:, None] * inv
        # The last row zeros out the sinusoidal term for long-term keys.
        table = torch.cat((angles.sin(), angles.cos()), -1)
        self.register_buffer("near_table", torch.cat((table, torch.zeros(1, d))))
        self.register_buffer("pose_rates", math.tau / torch.tensor([0.5, 2.0, 8.0, 32.0, 128.0]))
        self.register_buffer("slots", torch.arange(config.long_term))
        span = config.recent + config.long_term_stride * config.long_term
        self.score_decay = 2 ** (-1.0 / span)
        self.age_floor = round((1000 / 1320) * span)

    def initial_state(self, batch_size: int, device) -> MemoryState:
        cfg = self.config
        m = cfg.long_term + cfg.recent

        def zeros(*shape, dtype=self.near_table.dtype):
            return torch.zeros(batch_size, *shape, device=device, dtype=dtype)

        return MemoryState(
            cache=zeros(m, cfg.layers, cfg.width),
            stamp=zeros(m, dtype=torch.long),
            score=zeros(m),
            pose=zeros(m, 3),
            frame=zeros(dtype=torch.long),
            vision=zeros(cfg.vision),
            held=zeros(cfg.readout),
            odom=zeros(cfg.width),
            started=zeros(dtype=torch.bool),
            write_slot=zeros(dtype=torch.long) - 1,
        )

    def _camera_step(self, proprio, depth, state, replay_slot):
        cfg = self.config
        vision = self.cnn(depth)
        x = self.memory_input(torch.cat((proprio, vision), dim=1))
        frame = state.frame + 1
        # Include the current camera frame as a valid key at zero age and pose.
        valid = torch.cat((state.stamp != 0, torch.ones_like(frame[:, None], dtype=torch.bool)), 1)
        age = torch.cat((frame[:, None] - state.stamp, torch.zeros_like(frame[:, None])), 1)
        age_idx = age.clamp(max=cfg.recent + 1)
        latent = torch.cat((state.cache[:, :, 0], x[:, None]), 1)
        life = self.age_offset(latent.detach() / math.sqrt(cfg.width)).squeeze(-1)
        u = 2 * torch.log1p(age.to(x.dtype) * cfg.camera_interval_s) / math.log(121.0) - 1 - life
        far = torch.stack((u, (4 * u).tanh(), (32 * u).tanh(), torch.ones_like(u)), -1)
        far = far * (age > cfg.recent)[..., None]
        pose = _pose_features(torch.cat((state.pose, torch.zeros_like(state.pose[:, :1])), 1), self.pose_rates)

        layer_inputs = []
        for i, layer in enumerate(self.layers):
            layer_inputs.append(x)
            x, weights = layer(x, state.cache[:, :, i], valid, self.near_table, age_idx, far, pose)
            if i == 0:
                attention = weights.detach()[:, :, :-1].mean(1)
        score = self.score_decay * state.score + attention
        if replay_slot is None:
            slot = _write_slot(state.stamp, score, frame, cfg.long_term, self.age_floor)
        else:
            # Keep precisely the rollout's history across PPO epochs.
            slot = torch.where(state.stamp[:, cfg.long_term] != 0, replay_slot, -1)
        chosen = self.slots[None] == slot[:, None]
        return state._replace(
            cache=_append(state.cache, torch.stack(layer_inputs, 1), chosen),
            pose=_append(state.pose, torch.zeros_like(state.pose[:, 0]), chosen),
            stamp=_append(state.stamp, frame, chosen),
            score=_append(score, torch.zeros_like(score[:, 0]), chosen),
            frame=frame,
            vision=vision,
            held=self.readout(x),
            write_slot=slot,
        )

    def step(
        self,
        proprio: Tensor,
        depth: Tensor,
        state: MemoryState,
        fresh: Tensor,
        reset: Tensor,
        odom_obs: Tensor | None = None,
        replay_slot: Tensor | None = None,
    ) -> tuple[Tensor, MemoryState, Tensor, Tensor]:
        """Run one control step. Both masks apply to the current observation.

        Depth is [B, 2, 42, 72] (normalized depth, validity). At episode start,
        reset clears history first, then fresh can already provide a new image.
        Pass command-free odom_obs when proprio includes the target command.
        The last return is the local (dx, dy, dyaw) in m, m, rad.
        """
        batch = proprio.shape[0]
        odom_obs = proprio if odom_obs is None else odom_obs
        if proprio.shape != (batch, self.proprio_dim) or odom_obs.shape != (batch, self.odom_dim):
            raise ValueError("Expected one proprioception and odometry observation per environment")
        if depth.shape != (batch, 2, 42, 72) or fresh.shape != (batch,) or reset.shape != (batch,):
            raise ValueError("Expected depth [B,2,42,72] and fresh/reset masks [B]")
        if reset.any():
            state = MemoryState(*(x.masked_fill(reset.view(batch, *([1] * (x.ndim - 1))), 0) for x in state))
        delta, hidden = self.odometer(odom_obs, state.odom)
        delta = delta * state.started[:, None]
        state = state._replace(
            pose=_advance_pose(state.pose, delta.detach(), state.stamp != 0),
            odom=hidden,
            started=torch.ones_like(state.started),
            write_slot=torch.full_like(state.write_slot, -1),
        )

        ids = fresh.nonzero(as_tuple=True)[0]
        if ids.numel() == batch:
            state = self._camera_step(proprio, depth, state, replay_slot)
        elif ids.numel():
            updated = self._camera_step(
                proprio[ids], depth[ids], index_state(state, ids), None if replay_slot is None else replay_slot[ids]
            )
            state = MemoryState(*(old.index_copy(0, ids, new) for old, new in zip(state, updated)))
        current = self.residual(torch.cat((proprio, state.vision), 1))
        features = torch.cat((current, state.held), 1)
        return features, state, self.terrain_head(state.held), delta
