"""Minimal PPO self-play on YGO-Bench (no LLM, no hand-written strategy rules).

Run from the YGO-Bench repository root after `uv add torch`:
    uv run python scripts/train_ygo_selfplay.py --games 5 --deck1 EdiBirds --deck2 EdiBirds

The learner trains against a periodically refreshed, frozen copy of itself.
This is an educational baseline, not a benchmark-quality Yu-Gi-Oh! AI.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import random
import re
import tempfile
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress import BarColumn, Progress, TaskProgressColumn, TextColumn
from rich.table import Table
from rich.text import Text

import torch
from torch import nn
from torch.distributions import Categorical

from ygobench.agents.base import BaseAgent
from ygobench.engine.full_duel import run_duel
from ygobench.config import PROJECT_ROOT

VOCAB = 4096
EMB = 32
NUMERIC = 26
MAX_TOKENS = 32


def token_ids(strings: list[str]) -> torch.Tensor:
    """Stable hash-based vocabulary, with zero reserved for padding."""
    values = []
    for text in strings:
        digest = hashlib.blake2s(text.lower().encode(), digest_size=4).digest()
        values.append(1 + int.from_bytes(digest, "little") % VOCAB)
    return torch.tensor((values[:MAX_TOKENS] + [0] * MAX_TOKENS)[:MAX_TOKENS], dtype=torch.long)


def occupied(side: dict, zone: str) -> list[dict]:
    return [c for c in side.get(zone, []) if isinstance(c, dict) and not c.get("empty", False)]


def encode(request):
    """Visible state + legal-action text; no card-strategy rules."""
    obs = request.observation
    state_numbers = []
    state_names = ["you", "opponent"]
    for who in state_names:
        side = obs.get(who) or {}
        mons = occupied(side, "monster_zone")
        spells = occupied(side, "spell_trap_zone")
        strengths = [float(m.get("attack", 0) or 0) for m in mons]
        state_numbers.extend([
            float(side.get("lp", 8000)) / 8000,
            float(side.get("deck_count", 40)) / 40,
            float(side.get("hand_count", 0)) / 10,
            float(side.get("grave_count", 0)) / 40,
            float(side.get("banished_count", 0)) / 40,
            float(side.get("extra_deck_count", 0)) / 15,
            len(mons) / 7,
            len(spells) / 5,
            sum(strengths) / 12000,
            max(strengths, default=0) / 4000,
        ])
    phase = str(obs.get("phase", ""))
    state_numbers.extend([
        float(obs.get("turn", 1)) / 50,
        float(obs.get("turn_player") == "you"),
        float(phase == "draw"),
        float(phase == "main1"),
        float(phase == "battle"),
        float(phase == "end"),
    ])
    assert len(state_numbers) == NUMERIC
    card_tokens = [f"phase:{phase}", f"decision:{request.decision_type}"]
    for who in state_names:
        side = obs.get(who) or {}
        for zone in ("hand", "monster_zone", "spell_trap_zone", "graveyard"):
            for card in occupied(side, zone):
                if card.get("face_down") or not card.get("code"):
                    continue  # Never encode hidden opponent card identities.
                card_tokens.append(f"{who}:{zone}:{card['code']}")
    state_ids = token_ids(card_tokens)

    decision_data = obs.get("decision") or {}
    action_rows = []
    for action in request.legal_actions:
        args = action.arguments
        parts = [f"tool:{action.tool}", f"label:{action.label}", json.dumps(args, sort_keys=True)]
        # Add the actual card behind an action index, when the decision exposes it.
        if "index" in args and isinstance(args["index"], int):
            for choice in decision_data.get("choices", []):
                if (choice.get("index") == args["index"]
                    and choice.get("command") == args.get("command")):
                    parts.append(json.dumps(choice, sort_keys=True))
                    break
        if "indices" in args:
            for index in args["indices"]:
                cards = decision_data.get("cards") or []
                if isinstance(index, int) and 0 <= index < len(cards):
                    parts.append(json.dumps(cards[index], sort_keys=True))
        tokens = re.findall(r"[a-z0-9_]+", " ".join(parts).lower())
        action_rows.append(token_ids(tokens))
    return (
        torch.tensor(state_numbers, dtype=torch.float32),
        state_ids,
        torch.stack(action_rows),
    )


class SmallPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB + 1, EMB, padding_idx=0)
        self.state = nn.Sequential(nn.Linear(NUMERIC + EMB, 128), nn.Tanh())
        self.action = nn.Sequential(nn.Linear(128 + EMB, 128), nn.Tanh(), nn.Linear(128, 1))
        self.value = nn.Linear(128, 1)

    def bag(self, ids):
        vectors = self.emb(ids)
        count = (ids != 0).sum(dim=-1, keepdim=True).clamp(min=1)
        return vectors.sum(dim=-2) / count

    def forward(self, nums, state_ids, action_ids):
        s = self.state(torch.cat([nums, self.bag(state_ids)]))
        a = self.bag(action_ids)
        logits = self.action(torch.cat([s.expand(len(a), -1), a], dim=-1)).squeeze(-1)
        return logits, self.value(s).squeeze(-1)


class NeuralAgent(BaseAgent):
    name = "tiny-ppo"

    def __init__(self, network, *, collect: bool):
        self.network = network
        self.collect = collect
        self.trajectory = []

    def reset(self):
        self.trajectory = []

    def predict(self, request):
        if not request.legal_actions:
            raise RuntimeError("YGO-Bench supplied no legal actions")
        if len(request.legal_actions) == 1:
            return request.legal_actions[0]
        inputs = encode(request)
        with torch.no_grad():
            logits, value = self.network(*inputs)
            distribution = Categorical(logits=logits)
            selected = distribution.sample()
            if self.collect:
                self.trajectory.append((inputs, int(selected), float(distribution.log_prob(selected)), float(value)))
        return request.legal_actions[int(selected)]


def ppo_update(network, optimizer, trajectory, reward):
    """Original simplified PPO update; additionally returns readable training metrics."""
    if not trajectory:
        return {"policy_loss": None, "value_loss": None, "entropy": None, "updates": 0}
    random.shuffle(trajectory)
    policy_total = value_total = entropy_total = 0.0
    sample_count = 0
    optimizer_steps = 0
    for _epoch in range(3):
        for begin in range(0, len(trajectory), 32):
            batch = trajectory[begin:begin + 32]
            losses = []
            for inputs, chosen, old_logp, old_value in batch:
                logits, new_value = network(*inputs)
                dist = Categorical(logits=logits)
                new_logp = dist.log_prob(torch.tensor(chosen))
                ratio = (new_logp - old_logp).exp()
                advantage = reward - old_value
                clipped_ratio = ratio.clamp(0.8, 1.2)
                policy_loss = -torch.minimum(ratio * advantage, clipped_ratio * advantage)
                value_loss = 0.5 * (new_value - reward).square()
                entropy = dist.entropy()
                losses.append(policy_loss + 0.5 * value_loss - 0.01 * entropy)
                policy_total += policy_loss.detach().item()
                value_total += value_loss.detach().item()
                entropy_total += entropy.detach().item()
                sample_count += 1
            optimizer.zero_grad()
            torch.stack(losses).mean().backward()
            nn.utils.clip_grad_norm_(network.parameters(), 1.0)
            optimizer.step()
            optimizer_steps += 1
    return {
        "policy_loss": policy_total / sample_count,
        "value_loss": value_total / sample_count,
        "entropy": entropy_total / sample_count,
        "updates": optimizer_steps,
    }

def shuffled_deck(original: Path, destination: Path, seed: int):
    """Shuffle just the main deck; do not modify cards or engine code."""
    lines = original.read_text().splitlines()
    begin, end = lines.index("#main") + 1, lines.index("#extra")
    cards = [line for line in lines[begin:end] if line.strip().isdigit()]
    random.Random(seed).shuffle(cards)
    destination.write_text("\n".join(lines[:begin] + cards + lines[end:]) + "\n")


def duration(seconds: float | None) -> str:
    """Human-readable time: 00:42, 12:04, or 2h 15m."""
    if seconds is None:
        return "estimating…"
    seconds = max(0, int(seconds))
    if seconds >= 3600:
        return f"{seconds // 3600}h {(seconds % 3600) // 60:02d}m"
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


class ReplayMonitor:
    """Read a duel's JSONL log while it runs, without altering engine or agent."""

    def __init__(self, replay_path: Path, notify, interval: float = 1.0):
        self.replay_path = replay_path
        self.notify = notify
        self.interval = interval
        self.decisions = 0
        self.turn = 0
        self.phase = "—"
        self.player = "—"
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._watch, name="replay-monitor", daemon=True)

    def start(self):
        self._thread.start()

    def close(self):
        self._stop.set()
        self._thread.join(timeout=3)

    def _watch(self):
        offset = 0
        while not self._stop.is_set():
            latest_observation = None
            if self.replay_path.is_file():
                try:
                    with self.replay_path.open("r", encoding="utf-8") as handle:
                        handle.seek(offset)
                        while True:
                            line_start = handle.tell()
                            line = handle.readline()
                            if not line or not line.endswith("\n"):
                                # Don't skip a line that hasn't finished being written.
                                offset = line_start
                                break
                            offset = handle.tell()
                            if '"type": "model_turn"' in line:
                                self.decisions += 1
                            elif '"type": "observation"' in line:
                                latest_observation = line
                    if latest_observation:
                        state = json.loads(latest_observation).get("state", {})
                        self.turn = state.get("turn", self.turn)
                        self.phase = state.get("phase", self.phase)
                        self.player = state.get("perspective_player", self.player)
                except (OSError, ValueError, json.JSONDecodeError):
                    pass  # A simultaneous write may leave a temporarily incomplete row.
            self.notify()
            self._stop.wait(self.interval)


def dashboard(*, args, history, active_game, active_started, monitor, phase, started, checkpoint):
    """Rich terminal dashboard, updated even during a long single duel."""
    done = len(history)
    wins = sum(r["outcome"] == "WIN" for r in history)
    losses = sum(r["outcome"] == "LOSS" for r in history)
    draws = sum(r["outcome"] == "DRAW" for r in history)
    skipped = sum(r["outcome"] == "SKIPPED" for r in history)
    decisive = wins + losses
    rate = f"{100 * wins / decisive:.1f}%" if decisive else "—"
    times = [r["seconds"] for r in history]
    eta = duration(sum(times) / len(times) * (args.games - done)) if times else "estimating…"

    progress = Progress(
        TextColumn("[bold]Games[/bold]"), BarColumn(bar_width=None),
        TaskProgressColumn(), expand=True,
    )
    progress.add_task("games", total=args.games, completed=done)

    overview = Table.grid(padding=(0, 3), expand=True)
    overview.add_column(ratio=1)
    overview.add_column(ratio=1)
    overview.add_column(ratio=1)
    overview.add_row(
        f"[green]Wins[/green] {wins}    [red]Losses[/red] {losses}",
        f"[bold]Win rate[/bold] {rate}",
        f"[bold]Draws / skipped[/bold] {draws} / {skipped}",
    )
    overview.add_row(
        f"[bold]Elapsed[/bold] {duration(time.monotonic() - started)}",
        f"[bold]Avg game[/bold] {duration(sum(times) / len(times)) if times else '—'}",
        f"[bold]ETA[/bold] {eta}",
    )
    step_total = sum(r["steps"] for r in history)
    overview.add_row(
        f"[bold]Collected steps[/bold] {step_total:,}",
        f"[bold]Learning rate[/bold] 3e-4",
        f"[bold]Snapshot[/bold] every {args.snapshot_every} games",
    )

    current = Table.grid(expand=True, padding=(0, 2))
    current.add_column(ratio=1)
    current.add_column(ratio=1)
    if active_game is None:
        current.add_row("[dim]No duel running[/dim]", "[dim]Finished[/dim]" if done == args.games else "[dim]Starting…[/dim]")
    elif phase == "training":
        current.add_row(
            f"[bold cyan]Game {active_game + 1}/{args.games}[/bold cyan] · PPO update",
            f"[bold]Time[/bold] {duration(time.monotonic() - active_started)}",
        )
    else:
        current.add_row(
            f"[bold cyan]Game {active_game + 1}/{args.games}[/bold cyan] · {phase}",
            f"[bold]Time[/bold] {duration(time.monotonic() - active_started)}",
        )
        if monitor is not None:
            current.add_row(
                f"[bold]Decisions[/bold] {monitor.decisions:,} / {args.max_decisions if args.max_decisions else '∞'}",
                f"[bold]Turn[/bold] {monitor.turn} · [bold]Phase[/bold] {monitor.phase} · [bold]Player[/bold] {monitor.player}",
            )

    recent = Table(expand=True, box=None, show_header=True, header_style="bold bright_white")
    recent.add_column("Game", justify="right", width=5)
    recent.add_column("Result", width=11)
    recent.add_column("Decisions", justify="right")
    recent.add_column("Learned steps", justify="right")
    recent.add_column("Duration", justify="right")
    recent.add_column("Policy loss", justify="right")
    recent.add_column("Entropy", justify="right")
    for r in history[-6:]:
        color = {"WIN": "green", "LOSS": "red", "DRAW": "yellow", "SKIPPED": "dim"}[r["outcome"]]
        p_loss = r["policy_loss"]
        entropy = r["entropy"]
        recent.add_row(
            str(r["game"]), f"[{color}]{r['outcome']}[/{color}]",
            f"{r['decisions']:,}", f"{r['steps']:,}", duration(r["seconds"]),
            "—" if p_loss is None else f"{p_loss:+.3f}",
            "—" if entropy is None else f"{entropy:.3f}",
        )
    if not history:
        recent.add_row("—", "[dim]Waiting for first result[/dim]", "—", "—", "—", "—", "—")

    return Panel(
        Group(
            Text(f"{args.deck1}  vs  {args.deck2}   •   Learner vs frozen snapshot   •   No LLM/API costs", style="dim"),
            Text(""), progress, Text(""), overview,
            Text(""), Panel(current, title="Current activity", border_style="cyan"),
            Text(""), recent,
            Text(""), Text(f"Checkpoint: {checkpoint}", style="dim"),
        ),
        title="[bold bright_cyan]YGO-Bench  |  PPO Self-Play Training[/bold bright_cyan]",
        border_style="bright_blue",
    )


def main():
    parser = argparse.ArgumentParser(description="PPO self-play with a live training dashboard")
    parser.add_argument("--deck1", default="EdiBirds")
    parser.add_argument("--deck2", default="EdiBirds")
    parser.add_argument("--games", type=int, default=5)
    parser.add_argument("--max-decisions", type=int, default=2000)
    parser.add_argument("--snapshot-every", type=int, default=10)
    parser.add_argument("--resume", action="store_true", help="Load saved model weights (optimizer restarts)")
    args = parser.parse_args()
    if args.games < 1 or args.snapshot_every < 1:
        parser.error("--games and --snapshot-every must be positive")
    torch.set_num_threads(1)
    torch.manual_seed(42)
    random.seed(42)

    console = Console()
    source_dir = PROJECT_ROOT / "resources" / "decks"
    sources = [source_dir / f"{name}.ydk" for name in (args.deck1, args.deck2)]
    for source in sources:
        if not source.is_file():
            parser.error(f"Missing deck: {source}")

    policy = SmallPolicy()
    checkpoint = PROJECT_ROOT / "bench_data" / "tiny_ppo_policy.pt"
    if args.resume:
        if not checkpoint.exists():
            parser.error(f"Cannot resume: checkpoint not found at {checkpoint}")
        policy.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    old_policy = copy.deepcopy(policy)
    old_policy.eval()
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
    learner = NeuralAgent(policy, collect=True)
    opponent = NeuralAgent(old_policy, collect=False)
    run_dir = PROJECT_ROOT / "bench_data" / "runs" / "tiny_ppo_selfplay"
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "training_history.csv"
    history = []
    fieldnames = ["game", "outcome", "reward", "decisions", "steps", "turns", "seconds",
                  "policy_loss", "value_loss", "entropy", "updates", "termination"]
    started = time.monotonic()
    active_game = None
    active_started = started
    monitor = None
    phase = "starting"
    live = None

    def redraw():
        if live is not None:
            live.update(dashboard(args=args, history=history, active_game=active_game,
                                  active_started=active_started, monitor=monitor,
                                  phase=phase, started=started, checkpoint=checkpoint))

    # Separate CSV file for each run (and keep a named checkpoint as before).
    session = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    metrics_path = run_dir / f"training_history_{session}.csv"
    with metrics_path.open("w", newline="") as logfile:
        writer = csv.DictWriter(logfile, fieldnames=fieldnames)
        writer.writeheader()
        try:
            with Live(dashboard(args=args, history=history, active_game=None,
                                active_started=started, monitor=None, phase=phase,
                                started=started, checkpoint=checkpoint),
                      console=console, refresh_per_second=3, transient=True) as session_live:
                live = session_live
                for game in range(args.games):
                    if game and game % args.snapshot_every == 0:
                        old_policy.load_state_dict(policy.state_dict())
                    active_game = game
                    active_started = time.monotonic()
                    seat = game % 2
                    agents = (learner, opponent) if seat == 0 else (opponent, learner)
                    phase = "Playing duel"
                    replay_path = run_dir / f"game_{game:06d}.jsonl"
                    replay_path.unlink(missing_ok=True)
                    monitor = ReplayMonitor(replay_path, redraw)
                    redraw()
                    with tempfile.TemporaryDirectory() as temporary:
                        root = Path(temporary)
                        d1, d2 = root / "player0.ydk", root / "player1.ydk"
                        shuffled_deck(sources[0], d1, 2 * game + 100)
                        shuffled_deck(sources[1], d2, 2 * game + 101)
                        monitor.start()
                        try:
                            result = run_duel(
                                d1, d2, agent1=agents[0], agent2=agents[1],
                                seed=game, max_decisions=args.max_decisions,
                                output_dir=run_dir, replay_name=replay_path.name,
                            )
                        finally:
                            monitor.close()
                    monitor = None
                    result.replay_path.unlink(missing_ok=True)
                    phase = "training"
                    redraw()
                    ppo_metrics = {"policy_loss": None, "value_loss": None, "entropy": None, "updates": 0}
                    if result.game_over:
                        reward = 0.0 if result.winner is None else (1.0 if result.winner == seat else -1.0)
                        outcome = "DRAW" if result.winner is None else ("WIN" if result.winner == seat else "LOSS")
                        ppo_metrics = ppo_update(policy, optimizer, learner.trajectory, reward)
                    else:
                        reward = None
                        outcome = "SKIPPED"
                    entry = {
                        "game": game + 1,
                        "outcome": outcome,
                        "reward": reward,
                        "decisions": result.decisions,
                        "steps": len(learner.trajectory),
                        "turns": result.turn_count,
                        "seconds": round(time.monotonic() - active_started, 2),
                        **ppo_metrics,
                        "termination": result.termination,
                    }
                    history.append(entry)
                    writer.writerow(entry)
                    logfile.flush()
                    if (game + 1) % 10 == 0 or game + 1 == args.games:
                        torch.save(policy.state_dict(), checkpoint)
                    active_game = None
                    phase = "between games"
                    redraw()
        except KeyboardInterrupt:
            console.print("[yellow]Training interrupted. Saving latest weights…[/yellow]")
        finally:
            if monitor is not None:
                monitor.close()
            torch.save(policy.state_dict(), checkpoint)

    wins = sum(r["outcome"] == "WIN" for r in history)
    losses = sum(r["outcome"] == "LOSS" for r in history)
    draws = sum(r["outcome"] == "DRAW" for r in history)
    skipped = sum(r["outcome"] == "SKIPPED" for r in history)
    summary = Table(title="Training summary", show_header=False, box=None)
    summary.add_column("Metric", style="bold cyan")
    summary.add_column("Value")
    for label, value in [
        ("Games played", str(len(history))),
        ("Wins / losses / draws", f"{wins} / {losses} / {draws}"),
        ("Unfinished games skipped", str(skipped)),
        ("Training steps collected", f"{sum(r['steps'] for r in history):,}"),
        ("Elapsed", duration(time.monotonic() - started)),
        ("Model weights", str(checkpoint)),
        ("Metrics CSV", str(metrics_path)),
    ]:
        summary.add_row(label, value)
    console.print(Panel(summary, title="[green]Training complete[/green]", border_style="green"))
    if args.resume:
        console.print("[dim]Resume loaded model weights, not optimizer state; learning rate schedule also restarts.[/dim]")
    console.print("[dim]Win rate against a self-play snapshot is not an independent skill benchmark.[/dim]")


if __name__ == "__main__":
    main()
