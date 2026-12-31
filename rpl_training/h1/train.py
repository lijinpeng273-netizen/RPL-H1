"""Two-stage H1 training entry point. See docs/H1训练与迁移报告.md."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

import torch
from torch import distributed as dist

from . import robot
from .environment import H1Batch
from .learning import Schedule, Trainer
from .policy import H1Policy, HeightPolicy
from .terrain import EXPERTS

FORMAT = "rpl-h1-legs-fgn-v2"


def read_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (
        checkpoint.get("format") != FORMAT
        or tuple(checkpoint.get("joints", ())) != robot.LOWER_NAMES
        or checkpoint.get("arm_pose") != robot.DEFAULT_Q[robot.ARM_IDX].tolist()
    ):
        raise ValueError(f"{path} requires a compatible 11-action H1 checkpoint with the current arm pose")
    return checkpoint


def load_teachers(directory, device):
    teachers = {}
    for name in EXPERTS:
        path = directory / f"{name}.pt"
        if not path.is_file():
            raise FileNotFoundError(f"Train the H1 {name} teacher first. Missing {path}")
        saved = read_checkpoint(path)
        if saved["mode"] != "teacher" or saved["expert"] != name or saved["iteration"] < 1:
            raise ValueError(f"Wrong teacher for {name} at {path}")
        actor = HeightPolicy(saved["tiny"])
        actor.load_state_dict(
            {k.removeprefix("actor."): v for k, v in saved["model"].items() if k.startswith("actor.")}
        )
        teachers[name] = actor.to(device).eval().requires_grad_(False)
    return teachers


def _save(path, trainer, iteration, args, rank, world_size):
    curriculum = trainer.env.curriculum()
    curricula = [curriculum] * world_size
    if world_size > 1:
        dist.all_gather_object(curricula, curriculum)
    if rank == 0:
        state = dict(
            format=FORMAT,
            joints=robot.LOWER_NAMES,
            arm_pose=robot.DEFAULT_Q[robot.ARM_IDX].tolist(),
            mode=args.mode,
            expert=args.expert,
            tiny=args.tiny,
            iteration=iteration,
            schedule=asdict(trainer.schedule),
            curricula=curricula,
            model=trainer.policy.state_dict(),
            optimizer=trainer.optimizer.state_dict(),
            arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".pt.tmp")
        try:
            torch.save(state, tmp)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    if world_size > 1:
        dist.barrier()


def _metrics(metrics, device, size):
    if size == 1:
        return metrics
    values = torch.tensor(list(metrics.values()), device=device, dtype=torch.float64)
    dist.all_reduce(values)
    counts = ("falls", "success", "timeouts")
    return {k: int(v) if k in counts else v / size for k, v in zip(metrics, values.tolist())}


def train(args, device, rank=0, world_size=1):
    expert, mode = args.expert, args.mode
    name = expert or mode
    path = args.output / f"{name}.pt"
    if not args.resume and path.exists():
        raise FileExistsError(f"{path} exists. Use --resume or a new --output directory.")
    start, curriculum = 0, None
    schedule = Schedule(args.warmup, args.ramp, args.bc_floor)
    torch.manual_seed(args.seed)
    model = H1Policy(mode, tiny=args.tiny).to(device)
    if args.resume:
        saved = read_checkpoint(path)
        if (saved["mode"], saved["expert"], saved["tiny"]) != (mode, expert, args.tiny):
            raise ValueError("Resume requires the same mode, expert and network size")
        if len(saved["curricula"]) != world_size or len(saved["curricula"][rank]["levels"]) != args.envs:
            raise ValueError("Resume with the original number of processes and --envs per process")
        if mode == "hybrid" and saved["schedule"] != asdict(schedule):
            raise ValueError(f"Resume with the original PPO schedule {saved['schedule']}")
        model.load_state_dict(saved["model"])
        start, curriculum = saved["iteration"], saved["curricula"][rank]
    if start >= args.iterations:
        raise ValueError(f"{start} updates already complete. Increase --iterations to continue.")
    if world_size > 1:
        with torch.no_grad():
            for param in model.parameters():
                dist.broadcast(param, src=0)
    teachers = {} if expert else load_teachers(args.teachers or args.output, device)
    # Restart at new episode boundaries on resume; never pair stale caches with new courses.
    seed = args.seed + rank + start * world_size
    torch.manual_seed(seed)
    env = H1Batch(args.envs, expert, seed=seed, curriculum=curriculum, max_steps=args.max_steps)
    trainer = Trainer(
        model, env, teachers, steps=args.steps, epochs=args.epochs, batches=args.batches, schedule=schedule, lr=args.lr
    )
    if args.resume:
        trainer.optimizer.load_state_dict(saved["optimizer"])
        del saved
    for iteration in range(start, args.iterations):
        stats = trainer.update(iteration)
        completed = iteration + 1
        if completed == start + 1 or completed % args.log_every == 0 or completed == args.iterations:
            stats = _metrics(stats, device, world_size)
            if rank == 0:
                print(json.dumps(dict(run=name, iteration=completed, **stats), allow_nan=False), flush=True)
        if completed % args.save_every == 0 or completed == args.iterations:
            _save(path, trainer, completed, args, rank, world_size)
    return path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("teacher", "distill", "hybrid"))
    parser.add_argument("--expert", choices=EXPERTS, help="Required for teacher. Stairs covers up and down.")
    parser.add_argument("--output", type=Path, default=Path("logs/h1"), help="Destination directory")
    parser.add_argument("--teachers", type=Path, help="Directory with the three H1 teachers. Defaults to --output.")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--iterations", type=int, help="Total updates including any resumed updates")
    parser.add_argument("--envs", type=int, default=16, help="MuJoCo environments per process")
    parser.add_argument("--steps", type=int, default=24, help="Control steps per rollout")
    parser.add_argument("--max-steps", type=int, default=2500, help="Time limit for one episode")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--warmup", type=int, default=2000, help="Hybrid updates with imitation only for the actor")
    parser.add_argument("--ramp", type=int, default=5000, help="Hybrid updates until full PPO weight")
    parser.add_argument("--bc-floor", type=float, default=0.1)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--resume", action="store_true", help="Continue from the output checkpoint")
    parser.add_argument("--tiny", action="store_true", help="Use small networks for smoke tests only")
    args = parser.parse_args(argv)
    if (args.mode == "teacher") != (args.expert is not None):
        parser.error("Provide --expert only and always in teacher mode")
    if args.iterations is None:
        args.iterations = 50000 if args.expert else 20000
    if args.lr is None:
        args.lr = 1e-5 if args.expert else 1e-4
    if (
        min(
            args.iterations,
            args.envs,
            args.steps,
            args.max_steps,
            args.epochs,
            args.batches,
            args.save_every,
            args.log_every,
            args.lr,
        )
        <= 0
        or args.seed < 0
    ):
        parser.error("Counts and learning rate must be positive. Seed must be nonnegative.")
    return args


def main():
    args = parse_args()
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    use_cuda = torch.cuda.is_available() if args.device == "auto" else args.device == "cuda"
    if use_cuda:
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    else:
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 1)))
    device = torch.device("cuda" if use_cuda else "cpu")
    if world_size > 1:
        dist.init_process_group("nccl" if use_cuda else "gloo")
    try:
        train(args, device, rank, world_size)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
