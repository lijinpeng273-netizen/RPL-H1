"""Regression tests for the H1 port of the Forget-Me-Not encoder."""

import math
import unittest
from dataclasses import replace

import torch

from rpl_training.h1.memory import (
    FGNEncoder,
    MemoryConfig,
    _advance_pose,
    _write_slot,
    detach_state,
    index_state,
)


class H1MemoryTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        self.cfg = replace(MemoryConfig.tiny(), recent=2, long_term=3)
        self.model = FGNEncoder(10, self.cfg, odom_dim=7)
        self.p = torch.randn(2, 10)
        self.depth = torch.rand(2, 2, 42, 72)
        self.initial = self.model.initial_state(2, "cpu")
        self.both = torch.ones(2, dtype=torch.bool)
        self.neither = ~self.both

    def step(self, state, fresh=None, reset=None, depth=None, **kwargs):
        return self.model.step(
            self.p,
            self.depth if depth is None else depth,
            state,
            self.both if fresh is None else fresh,
            self.neither if reset is None else reset,
            odom_obs=self.p[:, :7],
            **kwargs,
        )

    @torch.no_grad()
    def test_camera_hold_and_per_environment_reset(self):
        first, state, terrain, _ = self.step(self.initial, reset=self.both)
        self.assertEqual(first.shape, (2, self.model.output_dim))
        self.assertEqual(terrain.shape, (2, 160))
        # The next four 50 Hz controls must ignore the stale image buffer.
        for _ in range(4):
            _, held, prediction, _ = self.step(state, fresh=self.neither, depth=self.depth * float("nan"))
            for name in ("stamp", "score", "frame", "cache", "held", "vision"):
                torch.testing.assert_close(getattr(held, name), getattr(state, name))
            torch.testing.assert_close(prediction, terrain)
            self.assertFalse(torch.equal(held.odom, state.odom))
            self.assertFalse(torch.equal(held.pose, state.pose))
            state = held
        reset = torch.tensor([True, False])
        new = 1 - self.depth
        _, mixed, _, delta = self.step(state, reset=reset, depth=new)
        _, clean, _, _ = self.step(self.initial, reset=self.both, depth=new)
        for actual, reference in zip(mixed, clean):
            torch.testing.assert_close(actual[0], reference[0])
        self.assertEqual(mixed.frame.tolist(), [1, 2])
        self.assertEqual(delta[0].tolist(), [0.0, 0.0, 0.0])
        self.assertFalse(torch.equal(state.vision[0], mixed.vision[0]))
        _, waiting, _, _ = self.step(mixed, fresh=~reset, reset=reset)
        self.assertEqual(waiting.frame.tolist(), [0, 3])
        self.assertEqual(waiting.vision[0].count_nonzero(), 0)
        self.assertEqual(waiting.held[0].count_nonzero(), 0)

    def test_local_pose_update(self):
        pose = torch.tensor([[[2.0, 3.0, -math.pi], [0.0, 0.0, 0.0]]])
        delta = torch.tensor([[1.0, 1.0, math.pi / 2]])
        advanced = _advance_pose(pose, delta, torch.tensor([[True, False]]))
        torch.testing.assert_close(advanced, torch.tensor([[[2.0, -1.0, math.pi / 2], [0.0, 0.0, 0.0]]]))

    def test_replacement_rules(self):
        # Three long-term slots followed by the departing recent entry.
        stamps = torch.tensor([[1, 0, 0, 18], [1, 9, 6, 18], [9, 8, 6, 18], [9, 8, 6, 18]])
        scores = torch.tensor([[3, 0, 0, 1], [0, 3, 2, 4], [2, 2, 3, 4], [2, 2, 3, 2.0]])
        slots = _write_slot(stamps, scores, torch.full((4,), 20), count=3, floor=18)
        # Empty first, protect the only old entry, break ties by age, reject ties.
        self.assertEqual(slots.tolist(), [1, 2, 1, -1])

    @torch.no_grad()
    def test_promotion_and_replay(self):
        state = self.initial
        for _ in range(5):
            _, state, _, _ = self.step(state)
        self.assertEqual(state.stamp[0].tolist(), [1, 2, 3, 4, 5])
        score = torch.tensor([[10, 0, 10, 8, 0], [10, 10, 10, 0, 0]], dtype=torch.float32)
        _, sampled, _, _ = self.step(state._replace(score=score))
        self.assertEqual(sampled.write_slot.tolist(), [1, -1])
        self.assertEqual(sampled.stamp.tolist(), [[1, 4, 3, 5, 6], [1, 2, 3, 5, 6]])
        torch.testing.assert_close(sampled.cache[0, 1], state.cache[0, 3])
        # Replay the same history despite changed scores and minibatch order.
        ids = torch.tensor([1, 0])
        replay = index_state(state._replace(score=score.flip(0)), ids)
        _, updated, _, _ = self.model.step(
            self.p[ids],
            self.depth[ids],
            replay,
            self.both,
            self.neither,
            odom_obs=self.p[ids, :7],
            replay_slot=sampled.write_slot[ids],
        )
        torch.testing.assert_close(updated.stamp, sampled.stamp[ids])
        torch.testing.assert_close(updated.cache, sampled.cache[ids])
        torch.testing.assert_close(updated.held, sampled.held[ids])

    def test_gradient_boundaries(self):
        previous = self.depth.clone().requires_grad_()
        _, state, _, _ = self.step(self.initial, depth=previous)
        reset = torch.tensor([True, False])
        feat, state, terrain, delta = self.step(state, reset=reset)
        (feat.square().mean() + terrain.square().mean()).backward()
        self.assertTrue(all(p.grad is None for p in self.model.odometer.parameters()))
        self.assertEqual(previous.grad[0].count_nonzero(), 0)
        self.assertGreater(previous.grad[1].abs().sum(), 0)
        self.assertGreater(self.model.layers[0].key_value.weight.grad.abs().sum(), 0)
        self.assertGreater(self.model.terrain_head.weight.grad.abs().sum(), 0)
        ((delta - 0.01) / 0.01).square().mean().backward()
        self.assertGreater(self.model.odometer.gru.weight_ih.grad.abs().sum(), 0)
        self.assertFalse(any(t.requires_grad for t in detach_state(state)))
