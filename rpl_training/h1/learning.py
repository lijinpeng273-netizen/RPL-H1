"""RPL PPO-MA and online distillation with an optional student PPO ramp."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import distributed as dist
from torch.nn import functional as F

from .memory import detach_state, index_state
from .policy import LOWER, UPPER, Mirror, grouped_sum, teacher_targets

GAMMA = 0.99
LAMBDA = 0.95
CLIP = 0.2


@dataclass(frozen=True)
class Schedule:
    warmup: int = 2000
    ramp: int = 5000
    bc_floor: float = 0.1

    def __post_init__(self):
        if self.warmup < 0 or self.ramp < 1 or not 0 <= self.bc_floor <= 1:
            raise ValueError("warmup >= 0, ramp >= 1 and 0 <= bc_floor <= 1 required")

    def weights(self, mode, iteration):
        """Zero-based update index. Never change behavior policy during a rollout."""
        if mode == "teacher":
            return 0.0, 1.0
        if mode == "distill" or iteration < self.warmup:
            return 1.0, 0.0
        progress = min(1, (iteration + 1 - self.warmup) / self.ramp)
        ppo = (1 - math.cos(math.pi * progress)) / 2
        return 1 - (1 - self.bc_floor) * ppo, ppo


def advantages(rewards, values, done, last_value):
    """GAE per body group. Timeout rewards already include V(final_observation)."""
    result = torch.empty_like(values)
    running = torch.zeros_like(last_value)
    following = last_value
    for t in reversed(range(len(rewards))):
        discount = GAMMA * (~done[t]).unsqueeze(-1)
        delta = rewards[t] + discount * following - values[t]
        running = delta + LAMBDA * discount * running
        result[t] = running
        following = values[t]
    return result


def _tensors(obs, device):
    return {name: torch.as_tensor(x, device=device) for name, x in obs.items()}


def _values(policy, obs):
    return policy.critic(obs["priv"], obs["scan"])


def _student_step(actor, data, state, slot=None):
    return actor(data["state"], data["depth"], data["fresh"], data["reset"], state, slot)


@torch.no_grad()
def collect(policy, env, teachers, state, steps, ppo):
    """Roll out current actions, retaining the exact old log probabilities for PPO."""
    device = next(policy.parameters()).device
    history = []
    score = 0.0
    failures = successes = timeouts = 0
    for _ in range(steps):
        obs = _tensors(env.obs, device)
        if policy.mode == "teacher":
            mean = policy.actor(obs["clean"], obs["scan"])
            row = {"clean": obs["clean"], "scan": obs["scan"]}
        else:
            mean, state, _, _ = _student_step(policy.actor, obs, state)
            row = {k: obs[k] for k in ("state", "depth", "fresh", "reset", "scan", "odom")}
            row.update(target=teacher_targets(teachers, obs), slot=state.write_slot)
        if ppo > 0:
            distribution = policy.distribution(mean, ppo)
            action = distribution.sample()
            row.update(
                action=action,
                logp=grouped_sum(distribution.log_prob(action)),
                old_mean=mean,
                old_std=distribution.scale.clone(),
            )
        else:
            action = mean
        if policy.critic is not None:
            row.update(priv=obs["priv"], value=_values(policy, obs))
        step = env.step(action.cpu().numpy())
        score += float(step.reward.sum(axis=1).mean())
        failures += int(step.failed.sum())
        successes += int(step.success.sum())
        timeouts += int(step.timeout.sum())
        if policy.critic is not None:
            reward = torch.as_tensor(step.reward, device=device)
            if step.terminal is not None:
                final_value = _values(policy, _tensors(step.terminal, device))
                reward[torch.as_tensor(step.timeout, device=device)] += GAMMA * final_value
            row.update(reward=reward, done=torch.as_tensor(step.done, device=device))
        history.append(row)
    data = {k: torch.stack([row[k] for row in history]) for k in history[0]}
    if policy.critic is not None:
        bootstrap = _values(policy, _tensors(env.obs, device))
        gae = advantages(data.pop("reward"), data["value"], data.pop("done"), bootstrap)
        data["returns"] = gae + data["value"]
        std, avg = torch.std_mean(gae, dim=(0, 1), unbiased=False)
        data["advantage"] = (gae - avg) / (std + 1e-8)
    metrics = dict(reward=score / steps, falls=failures, success=successes, timeouts=timeouts)
    return data, state, metrics


def _replay(actor, batch, initial):
    # Do not flatten time until the camera and odometer have consumed the sequence.
    means, heights, displacements = [], [], []
    state = initial
    for t in range(len(batch["state"])):
        step = {k: batch[k][t] for k in ("state", "depth", "fresh", "reset")}
        mean, state, height, delta = _student_step(actor, step, state, batch["slot"][t])
        means.append(mean)
        heights.append(height)
        displacements.append(delta)
    return torch.cat(means), torch.cat(heights), torch.cat(displacements)


def _minibatches(data, initial, count):
    """Shuffle independent samples for teachers and whole environments for students."""
    t, n = data["scan"].shape[:2]
    size = t * n if initial is None else n
    ids = torch.randperm(size, device=data["scan"].device)
    for subset in ids.tensor_split(min(count, size)):
        if initial is None:
            yield {k: v.flatten(0, 1)[subset] for k, v in data.items()}, None
        else:
            yield {k: v[:, subset] for k, v in data.items()}, index_state(initial, subset)


def _actor_ppo(policy, mean, batch, ppo):
    new = policy.distribution(mean, ppo)
    log_ratio = grouped_sum(new.log_prob(batch["action"])) - batch["logp"]
    ratio = log_ratio.exp()
    adv = batch["advantage"]
    surrogate = torch.minimum(adv * ratio, adv * ratio.clamp(1 - CLIP, 1 + CLIP))
    entropy = grouped_sum(new.entropy()).mean()
    with torch.no_grad():
        old = torch.distributions.Normal(batch["old_mean"], batch["old_std"])
        kl = grouped_sum(torch.distributions.kl_divergence(old, new)).mean()
    return -surrogate.mean() - 0.01 * entropy, kl


def _sync_gradients(policy):
    # Ranks may receive frames at different times. Zero-fill missing gradients
    # so they still participate in exactly the same collectives.
    if not dist.is_initialized():
        return
    # All ranks have the same PPO schedule. Exclude an inactive log_std so
    # AdamW does not change the exploration variance during imitation.
    params = [p for name, p in policy.named_parameters() if name != "log_std" or p.grad is not None]
    flat = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten() for p in params])
    dist.all_reduce(flat)
    flat.div_(dist.get_world_size())
    for p, grad in zip(params, flat.split([p.numel() for p in params])):
        p.grad = grad.view_as(p)


class Trainer:
    def __init__(self, policy, env, teachers, *, steps, epochs, batches, schedule, lr):
        self.policy, self.env, self.teachers = policy, env, teachers
        self.steps, self.epochs, self.batches = steps, epochs, batches
        self.schedule = schedule
        self.optimizer = torch.optim.AdamW(policy.parameters(), lr=lr)
        device = next(policy.parameters()).device
        self.state = None
        self.mirror = None
        if policy.mode == "teacher":
            self.mirror = Mirror().to(device)
        else:
            self.state = policy.actor.memory.initial_state(env.n, device)

    def _loss(self, batch, initial, bc, ppo):
        policy = self.policy
        metrics = {}
        if policy.mode == "teacher":
            mean = policy.actor(batch["clean"], batch["scan"])
            mirrored = policy.actor(*self.mirror.observations(batch["clean"], batch["scan"]))
            loss = F.mse_loss(mirrored, self.mirror.actions(mean.detach()))
            metrics["symmetry"] = loss.detach()
        else:
            mean, heights, delta = _replay(policy.actor, batch, initial)
            batch = {k: x.flatten(0, 1) for k, x in batch.items()}
            lower, upper = (mean - batch["target"]).split([LOWER, UPPER], dim=-1)
            imitation = lower.square().mean() + upper.square().mean()
            fresh = batch["fresh"]
            height_error = (heights - batch["scan"]).square().mean(-1)
            height = (height_error * fresh).sum() / fresh.sum().clamp(min=1)
            valid = ~batch["reset"]
            error = ((delta - batch["odom"]) / 0.01).square().mean(-1)
            odom = (error * valid).sum() / valid.sum().clamp(min=1)
            loss = bc * imitation + 0.1 * height + 0.01 * odom
            metrics.update(bc=imitation.detach(), height=height.detach(), odom=odom.detach())
        if policy.critic is not None:
            # Independent critics warm up during BC; no critic gradient reaches the actor.
            estimate = _values(policy, batch)
            clipped = batch["value"] + (estimate - batch["value"]).clamp(-CLIP, CLIP)
            target = batch["returns"]
            value_loss = torch.maximum((target - estimate).square(), (target - clipped).square()).mean()
            metrics["value"] = value_loss.detach()
            loss = loss + value_loss
        if ppo > 0:
            actor_loss, kl = _actor_ppo(policy, mean, batch, ppo)
            loss = loss + ppo * actor_loss
            metrics.update(ppo=actor_loss.detach(), kl=kl)
        return loss, metrics

    def update(self, iteration):
        bc, ppo = self.schedule.weights(self.policy.mode, iteration)
        initial = None if self.state is None else detach_state(self.state)
        data, self.state, metrics = collect(self.policy, self.env, self.teachers, initial, self.steps, ppo)
        totals = {}
        count = 0
        for _ in range(self.epochs):
            for batch, state in _minibatches(data, initial, self.batches):
                loss, logs = self._loss(batch, state, bc, ppo)
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                _sync_gradients(self.policy)
                actor_params = list(self.policy.actor.parameters())
                if self.policy.critic is not None:
                    actor_params.append(self.policy.log_std)
                    torch.nn.utils.clip_grad_norm_(self.policy.critic.parameters(), 1.0, error_if_nonfinite=True)
                norm = torch.nn.utils.clip_grad_norm_(actor_params, 1.0, error_if_nonfinite=True)
                self.optimizer.step()
                logs.update(grad=norm, loss=loss.detach())
                for k, v in logs.items():
                    totals[k] = totals.get(k, 0) + v
                count += 1
        metrics.update({k: v.item() / count for k, v in totals.items()})
        metrics.update(bc_weight=bc, ppo_weight=ppo, level=float(self.env.levels.mean()))
        return metrics
