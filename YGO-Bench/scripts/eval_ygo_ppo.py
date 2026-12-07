"""Evaluate a trained tiny PPO policy against YGO-Bench's RandomAgent.

Place next to train_ygo_selfplay.py in YGO-Bench/scripts/ and run from the
YGO-Bench project root. Uses NO OpenAI API calls and does NOT train.

Examples:
    uv run python scripts/eval_ygo_ppo.py --deck1 YugiKaiba_VanillaBeat --deck2 YugiKaiba_VanillaBeat --games 100
    uv run python scripts/eval_ygo_ppo.py --deck1 YugiKaiba_VanillaBeat --deck2 YugiKaiba_VanillaBeat --games 100 --untrained
"""

from __future__ import annotations

import argparse
import csv
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import torch
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskProgressColumn, TextColumn
from rich.table import Table

from train_ygo_selfplay import SmallPolicy, encode, shuffled_deck
from ygobench.agents.base import BaseAgent
from ygobench.agents.random_agent import RandomAgent
from ygobench.config import PROJECT_ROOT
from ygobench.engine.full_duel import run_duel


class GreedyPPOAgent(BaseAgent):
    """Choose the highest-scoring legal action; never update weights."""

    name = "ppo-eval"

    def __init__(self, network: SmallPolicy):
        self.network = network.eval()

    def predict(self, decision):
        if not decision.legal_actions:
            raise RuntimeError("No legal actions supplied")
        if len(decision.legal_actions) == 1:
            return decision.legal_actions[0]
        with torch.inference_mode():
            logits, _ = self.network(*encode(decision))
            chosen = int(torch.distributions.Categorical(logits=logits).sample().item())
        return decision.legal_actions[chosen]


def main():
    parser = argparse.ArgumentParser(description="Evaluate PPO vs Random (no training or LLM)")
    parser.add_argument("--deck1", default="EdiBirds", help="PPO deck name")
    parser.add_argument("--deck2", default="EdiBirds", help="Random deck name")
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--max-decisions", type=int, default=2000)
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "bench_data" / "tiny_ppo_policy.pt")
    parser.add_argument("--untrained", action="store_true", help="Evaluate initial random weights instead")
    args = parser.parse_args()
    if args.games <= 0:
        parser.error("--games must be positive")
    if args.max_decisions < 0:
        parser.error("--max-decisions must be nonnegative")

    torch.set_num_threads(1)
    torch.manual_seed(42)  # same initialization seed as training script
    network = SmallPolicy()
    if not args.untrained:
        if not args.checkpoint.is_file():
            parser.error(f"Checkpoint missing: {args.checkpoint}")
        network.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    agent = GreedyPPOAgent(network)

    deck_root = PROJECT_ROOT / "resources" / "decks"
    ppo_deck = deck_root / f"{args.deck1}.ydk"
    random_deck = deck_root / f"{args.deck2}.ydk"
    for deck in (ppo_deck, random_deck):
        if not deck.is_file():
            parser.error(f"Deck not found: {deck}")

    run_dir = PROJECT_ROOT / "bench_data" / "runs" / "tiny_ppo_evaluation"
    run_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    tag = "untrained" if args.untrained else "trained"
    csv_path = run_dir / f"{tag}_vs_random_{stamp}.csv"
    console = Console()
    wins = losses = draws = unfinished = illegal = 0
    total_decisions = 0
    columns = ["game", "ppo_seat", "result", "decisions", "turns", "termination", "illegal_ppo"]

    with csv_path.open("w", newline="", encoding="utf-8") as handle, Progress(
        SpinnerColumn(),
        TextColumn("[bold cyan]PPO vs Random"),
        BarColumn(),
        TaskProgressColumn(),
        TextColumn("wins {task.fields[wins]} / losses {task.fields[losses]}"),
        console=console,
    ) as progress:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        task = progress.add_task("eval", total=args.games, wins=0, losses=0)
        for i in range(args.games):
            # Every pair uses the same two independently shuffled decks and engine seed;
            # the second game swaps which physical seat each agent occupies.
            pair = i // 2
            ppo_seat = i % 2
            engine_seed = args.seed + pair
            with tempfile.TemporaryDirectory(prefix="ygo_eval_") as directory:
                root = Path(directory)
                a = root / "ppo.ydk"
                b = root / "random.ydk"
                shuffled_deck(ppo_deck, a, 200000 + pair * 2)
                shuffled_deck(random_deck, b, 200001 + pair * 2)
                if ppo_seat == 0:
                    d1, d2 = a, b
                    agents = (agent, RandomAgent(seed=engine_seed + 100000))
                else:
                    d1, d2 = b, a
                    agents = (RandomAgent(seed=engine_seed + 100000), agent)
                result = run_duel(
                    d1,
                    d2,
                    agent1=agents[0],
                    agent2=agents[1],
                    seed=engine_seed,
                    max_decisions=args.max_decisions,
                    output_dir=run_dir,
                    replay_name=f"eval_{tag}_{stamp}_game_{i:04d}.jsonl",
                )
            illegal += result.illegal_actions[ppo_seat]
            total_decisions += result.decisions
            if not result.game_over:
                outcome = "UNFINISHED"
                unfinished += 1
            elif result.winner is None:
                outcome = "DRAW"
                draws += 1
            elif result.winner == ppo_seat:
                outcome = "WIN"
                wins += 1
            else:
                outcome = "LOSS"
                losses += 1
            writer.writerow({
                "game": i + 1, "ppo_seat": ppo_seat, "result": outcome,
                "decisions": result.decisions, "turns": result.turn_count,
                "termination": result.termination,
                "illegal_ppo": result.illegal_actions[ppo_seat],
            })
            handle.flush()
            # Keeping only CSV saves disk space for long evaluations.
            result.replay_path.unlink(missing_ok=True)
            progress.update(task, advance=1, wins=wins, losses=losses)

    completed = wins + losses + draws
    summary = Table(title=f"PPO vs Random — {tag}")
    summary.add_column("Metric", style="cyan")
    summary.add_column("Result", justify="right")
    for title, value in (
        ("Games requested", args.games),
        ("Completed games", completed),
        ("Wins / Losses / Draws", f"{wins} / {losses} / {draws}"),
        ("Unfinished", unfinished),
        ("Win rate (completed)", f"{100*wins/completed:.1f}%" if completed else "n/a"),
        ("PPO illegal actions", illegal),
        ("Total engine decisions", f"{total_decisions:,}"),
        ("Checkpoint", "random init" if args.untrained else str(args.checkpoint)),
        ("CSV", str(csv_path)),
    ):
        summary.add_row(title, str(value))
    console.print(summary)
    if unfinished:
        console.print("[yellow]Caution: unfinished games are excluded from win rate.[/yellow]")


if __name__ == "__main__":
    main()
