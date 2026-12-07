"""Held-out fresh-seed evaluation for trained v3 policy.

Example:
  uv run --no-sync python scripts/eval_ygo_ppo_v3.py \\
      --games 200 --seed 123456789

Saves one CSV and optional JSONL replays; never trains or changes weights.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path

import torch

from ygo_ppo_v3 import StructuredPolicy
from train_ygo_ppo_v3 import V2Agent, run_eval
from ygobench.config import PROJECT_ROOT

def show_progress(_, done, total, wins, losses, draws, unfinished):
    print(
        f"\rEvaluation {done}/{total} | "
        f"W: {wins} L: {losses} | "
        f"Win rate: {wins / done:.1%}",
        end="",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description="Held-out PPO-v3 evaluation")
    parser.add_argument("--deck1", default="YugiKaiba_VanillaBeat")
    parser.add_argument("--deck2", default="YugiKaiba_VanillaBeat")
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--seed", type=int, default=123456789,
                        help="Fresh test seed; don't reuse repeated checkpoint evaluation seeds")
    parser.add_argument("--max-decisions", type=int, default=2000)
    parser.add_argument("--opponent", choices=("random", "v2"), default="random")
    parser.add_argument("--checkpoint", type=Path,
                        default=PROJECT_ROOT / "bench_data" / "ppo_v3_policy.pt")
    parser.add_argument("--v2-checkpoint", type=Path,
                        default=PROJECT_ROOT / "bench_data" / "tiny_ppo_policy.pt")
    parser.add_argument("--keep-replays", action="store_true")
    args = parser.parse_args()
    if args.games <= 0:
        parser.error("--games must be positive")
    if not args.checkpoint.is_file():
        parser.error(f"Missing v3 model: {args.checkpoint}")
    src = tuple(PROJECT_ROOT / "resources" / "decks" / f"{name}.ydk"
                for name in (args.deck1, args.deck2))
    for file in src:
        if not file.is_file():
            parser.error(f"Deck not found: {file}")
    torch.set_num_threads(1)
    model = StructuredPolicy().eval()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    teacher = None
    if args.opponent == "v2":
        if not args.v2_checkpoint.is_file():
            parser.error(f"Missing v2 model: {args.v2_checkpoint}")
        teacher = V2Agent(args.v2_checkpoint)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder = PROJECT_ROOT / "bench_data" / "runs" / "ppo_v3_test" / stamp
    result = run_eval(
        model,
        opponent_kind=args.opponent,
        old_teacher=teacher,
        source_decks=src,
        eval_dir=folder,
        games=args.games,
        seed=args.seed,
        max_decisions=args.max_decisions,
        keep_replay=args.keep_replays,
        progress_callback=show_progress,
    )

    print()
    folder.mkdir(parents=True, exist_ok=True)
    csv_path = folder / "metrics.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["seed", "checkpoint", *result.keys()])
        writer.writeheader()
        writer.writerow({"seed": args.seed, "checkpoint": str(args.checkpoint), **result})
    print(f"\nPPO-v3 vs {args.opponent} | {args.games} games with new seeds")
    print(f"Wins {result['wins']} | Losses {result['losses']} | "
          f"Draws {result['draws']} | Unfinished {result['unfinished']}")
    print(f"Win rate: {result['win_rate'] * 100:.1f}% "
          f"(95% Wilson CI: {100*result['ci_low']:.1f}–{100*result['ci_high']:.1f}%)")
    print(f"Completion: {100*result['completion_rate']:.1f}% | "
          f"Illegal v3 actions: {result['illegal']} | "
          f"Avg decisions: {result['avg_decisions']:.1f}")
    print("CSV:", csv_path)
    if args.keep_replays:
        print("Replays:", folder)


if __name__ == "__main__":
    main()
