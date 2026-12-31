"""Regression checks for the two distinct RPL student update rules."""

import unittest

import torch

from rpl_training.h1.environment import H1Batch
from rpl_training.h1.learning import Schedule, Trainer, _minibatches, _replay, advantages, collect
from rpl_training.h1.policy import H1Policy, HeightPolicy, Mirror, teacher_targets
from rpl_training.h1.terrain import EXPERTS


class H1LearningTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.teachers = {key: HeightPolicy(tiny=True).requires_grad_(False) for key in EXPERTS}

    def test_terrain_labels_and_mirror(self):
        obs = dict(clean=torch.randn(4, 235), scan=torch.randn(4, 160), route=torch.arange(4))
        labels = teacher_targets(self.teachers, obs)
        self.assertEqual(labels.shape, (4, 11))
        for index, teacher in enumerate(("stones", "slopes", "stairs", "stairs")):
            expected = self.teachers[teacher](obs["clean"][index : index + 1], obs["scan"][index : index + 1])
            torch.testing.assert_close(labels[index], expected[0])
        del self.teachers["stairs"]
        with self.assertRaises(ValueError):
            teacher_targets(self.teachers, obs)
        mirror = Mirror()
        flipped = mirror.observations(obs["clean"], obs["scan"])
        clean, scan = mirror.observations(*flipped)
        torch.testing.assert_close(clean, obs["clean"])
        torch.testing.assert_close(scan, obs["scan"])
        torch.testing.assert_close(mirror.actions(mirror.actions(labels)), labels)
        torch.testing.assert_close(mirror.actions(labels)[:, 10], -labels[:, 10])
        for offset in (6, 17, 28):
            original = obs["clean"].reshape(-1, 47)[:, offset : offset + 11]
            reflected = flipped[0].reshape(-1, 47)[:, offset : offset + 11]
            torch.testing.assert_close(reflected, mirror.actions(original))

    def test_gae_stops_at_independent_episode_boundaries(self):
        reward = torch.tensor([[5.0, 1.0], [3.0, 10.0]])
        done = torch.tensor([[True, False], [False, True]])
        last = torch.tensor([1.0, 2.0])
        gae = advantages(reward, torch.ones_like(reward), done, last)
        expected = torch.tensor([[4.0, 0.99 + 0.99 * 0.95 * 9.0], [2.99, 9.0]])
        torch.testing.assert_close(gae, expected)

    def test_single_environment_teacher_uses_one_action_likelihood_and_value(self):
        model = H1Policy("teacher", tiny=True)
        env = H1Batch(1, expert="stones", max_steps=3)
        batch, _, metrics = collect(model, env, {}, None, steps=4, ppo=1.0)
        self.assertEqual(metrics["timeouts"], 1)
        self.assertEqual(batch["action"].shape, (4, 1, 11))
        self.assertEqual(batch["priv"].shape, (4, 1, 250))
        for key in ("value", "advantage", "returns", "logp"):
            self.assertEqual(batch[key].shape, (4, 1))
        normal = torch.distributions.Normal(batch["old_mean"], batch["old_std"])
        torch.testing.assert_close(batch["logp"], normal.log_prob(batch["action"]).sum(-1))

    def test_distillation_and_warmup_share_actor_update(self):
        schedule = Schedule(1, 2, 0.1)
        policies = []
        for mode in ("distill", "hybrid"):
            torch.manual_seed(8)
            model = H1Policy(mode, tiny=True)
            env = H1Batch(2, seed=10)
            trainer = Trainer(model, env, self.teachers, steps=6, epochs=1, batches=1, schedule=schedule, lr=1e-4)
            before = model.actor.head[-1].weight.detach().clone()
            torch.manual_seed(12)
            metrics = trainer.update(0)
            self.assertEqual(metrics["ppo_weight"], 0)
            self.assertNotIn("ppo", metrics)
            self.assertEqual("value" in metrics, mode == "hybrid")
            self.assertFalse(torch.equal(before, model.actor.head[-1].weight))
            policies.append(model)
        self.assertIsNone(policies[0].critic)
        for a, b in zip(policies[0].actor.parameters(), policies[1].actor.parameters()):
            torch.testing.assert_close(a, b)
        self.assertEqual(schedule.weights("distill", 50000), (1, 0))
        saved = [p.clone() for p in self.teachers["stairs"].parameters()]
        initial_std = model.log_std.detach().clone()
        for i, bc, ppo in ((1, 0.55, 0.5), (2, 0.1, 1.0)):
            result = trainer.update(i)
            self.assertAlmostEqual(result["bc_weight"], bc)
            self.assertAlmostEqual(result["ppo_weight"], ppo)
            self.assertIn("ppo", result)
        self.assertFalse(torch.equal(initial_std, model.log_std))
        for old, new in zip(saved, self.teachers["stairs"].parameters()):
            torch.testing.assert_close(old, new)

    @torch.no_grad()
    def test_replay_reproduces_old_probabilities_across_partial_reset(self):
        model = H1Policy("hybrid", tiny=True)
        env = H1Batch(2)
        env.worlds[1].max_steps = 7
        initial = model.actor.memory.initial_state(2, "cpu")
        batch, _, _ = collect(model, env, self.teachers, initial, steps=11, ppo=0.25)
        self.assertEqual(batch["action"].shape, (11, 2, 11))
        self.assertEqual(batch["logp"].shape, (11, 2))
        self.assertTrue(batch["reset"][7, 1])
        self.assertFalse(batch["reset"][7, 0])
        for subset, state in _minibatches(batch, initial, 2):
            mean, _, _ = _replay(model.actor, subset, state)
            torch.testing.assert_close(mean, subset["old_mean"].flatten(0, 1))
            distribution = model.distribution(mean, 0.25)
            logp = distribution.log_prob(subset["action"].flatten(0, 1))
            torch.testing.assert_close(logp, subset["logp"].flatten(0, 1))
