"""Deterministic single-camera evaluation without teachers, critics or policy noise."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .environment import H1Batch
from .policy import Student
from .terrain import ROUTES
from .train import read_checkpoint


def load_student(path, device="cpu"):
    checkpoint = read_checkpoint(path)
    if checkpoint["mode"] not in ("distill", "hybrid"):
        raise ValueError("Evaluation needs a distill.pt or hybrid.pt student checkpoint")
    model = Student(checkpoint["tiny"])
    model.load_state_dict(
        {k.removeprefix("actor."): v for k, v in checkpoint["model"].items() if k.startswith("actor.")}
    )
    return model.to(device).eval()


@torch.inference_mode()
def evaluate(model, *, level, seed, steps):
    """One episode on each terrain with fixed commands for a given seed and level."""
    n = len(ROUTES)
    device = next(model.parameters()).device
    settings = dict(scale=1.0, penalty=1.0, length=0.0, levels=[level] * n, routes=list(range(n)))
    env = H1Batch(n, seed=seed, randomize=False, max_steps=steps, curriculum=settings)
    state = model.memory.initial_state(n, device)
    targets = np.array([w.course.target for w in env.worlds])
    furthest = np.zeros(n)
    result = {}
    for t in range(steps):
        inputs = [torch.as_tensor(env.obs[k], device=device) for k in ("state", "depth", "fresh", "reset")]
        action, state, _, _ = model(*inputs, state)
        transition = env.step(action.cpu().numpy())
        furthest = np.maximum(furthest, transition.x)
        for i in np.flatnonzero(transition.done):
            name = ROUTES[i]
            if name not in result:
                outcome = "returned" if transition.success[i] else "fell" if transition.failed[i] else "timeout"
                result[name] = dict(
                    outcome=outcome,
                    steps=t + 1,
                    furthest_m=round(float(furthest[i]), 4),
                    outbound_complete=bool(furthest[i] >= targets[i]),
                )
        if len(result) == n:
            break
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--level", type=int, choices=range(10), default=0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("--steps must be positive")
    torch.set_num_threads(1)
    student = load_student(args.checkpoint, args.device)
    print(json.dumps(evaluate(student, level=args.level, seed=args.seed, steps=args.steps), indent=2))


if __name__ == "__main__":
    main()
