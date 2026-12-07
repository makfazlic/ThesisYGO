"""YGO-Bench PPO self-play v2: live dashboard, periodic Random evaluation and checkpoints.

Keeps the same SmallPolicy, encoding, and simplified PPO update as v1.
Evaluation uses STOCHASTIC policy sampling, not greedy argmax (which stalled games).

Run in YGO-Bench from the repo root:
  uv run python scripts/train_ygo_selfplay_v2.py --deck1 YugiKaiba_VanillaBeat \
      --deck2 YugiKaiba_VanillaBeat --games 1000 --resume

Requires: uv add torch rich numpy
No LLM/API charges.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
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


# ---------------------------------------------------------------------------
# Evaluation against a FIXED RandomAgent, without training or LLM calls.
# ---------------------------------------------------------------------------

class SamplingEvalAgent(BaseAgent):
    """Evaluate by sampling the policy; argmax previously caused stalled games.

    Uses a separate torch.Generator so evaluation never changes training RNG.
    The same seed is reused at each evaluation for comparable stochastic draws.
    """

    name = "tiny-ppo-evaluation"

    def __init__(self, network: SmallPolicy, *, seed: int):
        self.network = network
        self.generator = torch.Generator().manual_seed(seed)

    def predict(self, request):
        if not request.legal_actions:
            raise RuntimeError("YGO-Bench supplied no legal actions")
        if len(request.legal_actions) == 1:
            return request.legal_actions[0]
        with torch.inference_mode():
            logits, _value = self.network(*encode(request))
            probabilities = torch.softmax(logits, dim=0)
            selected = torch.multinomial(probabilities, num_samples=1,
                                         generator=self.generator)
        return request.legal_actions[int(selected.item())]


def wilson_interval(wins: int, games: int) -> tuple[float, float]:
    """95% Wilson score interval for wins / all games (draws/unfin count as no win)."""
    if games < 1:
        return 0.0, 1.0
    z = 1.96
    p = wins / games
    denominator = 1 + z * z / games
    midpoint = (p + z * z / (2 * games)) / denominator
    half_width = z * math.sqrt((p * (1 - p) + z * z / (4 * games)) / games) / denominator
    return max(0.0, midpoint - half_width), min(1.0, midpoint + half_width)


def fixed_random_eval(*, network, args, sources, at_game, run_dir,
                      per_game_writer, on_progress):
    """Fixed decks, fixed independent shuffles and fixed seeds across eval rounds.

    Learner's seat alternates every game. Game pairs share the same initial
    deck contents, but swap which agent is in which seat. No learning occurs.
    """
    from ygobench.agents.random_agent import RandomAgent

    eval_agent = SamplingEvalAgent(network, seed=args.eval_seed + 777)
    evaluation_work = run_dir / "eval_work"
    evaluation_work.mkdir(parents=True, exist_ok=True)
    wins = losses = draws = unfinished = invalid = total_decisions = 0
    seat_wins = [0, 0]
    completed = 0
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="ygo_ppo_eval_") as scratch:
        root = Path(scratch)
        for i in range(args.eval_games):
            pair = i // 2
            seat = i % 2
            engine_seed = args.eval_seed + pair
            ppo_deck = root / "eval_ppo.ydk"
            opponent_deck = root / "eval_random.ydk"
            # Same randomized starts for every checkpoint; never use training seeds.
            shuffled_deck(sources[0], ppo_deck, args.eval_seed * 2 + pair * 2)
            shuffled_deck(sources[1], opponent_deck, args.eval_seed * 2 + pair * 2 + 1)
            if seat == 0:
                paths = (ppo_deck, opponent_deck)
                agents = (eval_agent, RandomAgent(seed=engine_seed + 100000))
            else:
                paths = (opponent_deck, ppo_deck)
                agents = (RandomAgent(seed=engine_seed + 100000), eval_agent)
            result = run_duel(
                paths[0], paths[1], agent1=agents[0], agent2=agents[1],
                seed=engine_seed, max_decisions=args.max_decisions,
                output_dir=evaluation_work,
                replay_name=f"eval_at_{at_game:07d}_game_{i:04d}.jsonl",
            )
            invalid += result.illegal_actions[seat]
            total_decisions += result.decisions
            if not result.game_over:
                outcome = "UNFINISHED"
                unfinished += 1
            elif result.winner is None:
                outcome = "DRAW"
                draws += 1
                completed += 1
            elif result.winner == seat:
                outcome = "WIN"
                wins += 1
                seat_wins[seat] += 1
                completed += 1
            else:
                outcome = "LOSS"
                losses += 1
                completed += 1
            per_game_writer.writerow({
                "trained_games": at_game, "eval_game": i + 1,
                "seat": seat, "outcome": outcome,
                "decisions": result.decisions, "turns": result.turn_count,
                "termination": result.termination,
                "illegal_actions": result.illegal_actions[seat],
            })
            # Very verbose, frequently >100 KB per duel; save only compact metrics.
            result.replay_path.unlink(missing_ok=True)
            on_progress(i + 1, wins, losses, draws, unfinished)

    low, high = wilson_interval(wins, args.eval_games)
    return {
        "trained_games": at_game,
        "games": args.eval_games,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "unfinished": unfinished,
        "completed": completed,
        "win_rate": wins / args.eval_games,
        "win_rate_completed": wins / completed if completed else 0.0,
        "completion_rate": completed / args.eval_games,
        "ci_low": low,
        "ci_high": high,
        "seat0_wins": seat_wins[0],
        "seat1_wins": seat_wins[1],
        "ppo_errors": invalid,
        "avg_decisions": total_decisions / args.eval_games,
        "seconds": round(time.monotonic() - started, 2),
    }


# ---------------------------------------------------------------------------
# Safe checkpoints: v1-compatible weights + v2 optimizer/RNG/snapshot state.
# ---------------------------------------------------------------------------

def atomic_torch_save(value, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".writing")
    torch.save(value, temporary)
    temporary.replace(path)


def read_training_state(path: Path, policy: SmallPolicy, opponent: SmallPolicy,
                        optimizer, deck_names) -> tuple[int, int, str]:
    """Load full v2 state when available; fall back to original v1 weights."""
    if path.is_file():
        data = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(data, dict) or data.get("version") != 2:
            raise RuntimeError(f"Incompatible v2 state: {path}")
        recorded_decks = tuple(data.get("decks", ()))
        if recorded_decks and recorded_decks != tuple(deck_names):
            raise RuntimeError(
                f"Checkpoint was trained on {recorded_decks}, but you requested {tuple(deck_names)}. "
                "Use the original decks or start without --resume."
            )
        policy.load_state_dict(data["policy"])
        opponent.load_state_dict(data["opponent"])
        optimizer.load_state_dict(data["optimizer"])
        # Preserve the training sampling sequence across restarts, when present.
        if "torch_rng_state" in data:
            torch.set_rng_state(data["torch_rng_state"])
        if "python_rng_state" in data:
            random.setstate(data["python_rng_state"])
        return (int(data.get("games_completed", 0)),
                int(data.get("steps_collected", 0)), "v2 weights + optimizer + RNG")
    return 0, 0, ""


def save_state(*, policy, opponent, optimizer, completed, total_steps,
               args, model_file, state_file, milestone_dir=None):
    # Original external eval script expects a *plain* state_dict at this path.
    atomic_torch_save(policy.state_dict(), model_file)
    data = {
        "version": 2,
        "decks": (args.deck1, args.deck2),
        "policy": policy.state_dict(),
        "opponent": opponent.state_dict(),
        "optimizer": optimizer.state_dict(),
        "games_completed": completed,
        "steps_collected": total_steps,
        "torch_rng_state": torch.get_rng_state(),
        "python_rng_state": random.getstate(),
    }
    atomic_torch_save(data, state_file)
    if milestone_dir is not None:
        atomic_torch_save(policy.state_dict(), milestone_dir / f"policy_game_{completed:07d}.pt")
        atomic_torch_save(data, milestone_dir / f"state_game_{completed:07d}.pt")


def fmt_pct(ratio):
    return "—" if ratio is None else f"{ratio * 100:.1f}%"


def mini_sparkline(values):
    chars = "▁▂▃▄▅▆▇█"
    if not values:
        return "—"
    lo, hi = min(values), max(values)
    if hi - lo < 1e-8:
        return "▄" * len(values)
    return "".join(chars[min(7, int(7 * (v - lo) / (hi - lo)))] for v in values)


def dashboard(*, args, history, evaluations, active_game, active_started,
              monitor, phase, started, checkpoint, first_game, last_game,
              eval_progress=None, model_info=""):
    """Detailed but compact live dashboard, with independent evaluation trends."""
    done = len(history)
    wins = sum(r["outcome"] == "WIN" for r in history)
    losses = sum(r["outcome"] == "LOSS" for r in history)
    draws = sum(r["outcome"] == "DRAW" for r in history)
    skipped = sum(r["outcome"] == "SKIPPED" for r in history)
    decisive = wins + losses
    times = [r["seconds"] for r in history]
    # Wall-clock ETA includes evaluation overhead, unlike a per-duel-only ETA.
    elapsed = time.monotonic() - started
    eta = duration(elapsed / done * (args.games - done)) if done else "estimating…"
    current_lr = args.lr

    progress = Progress(
        TextColumn("[bold]Training games[/bold]"), BarColumn(bar_width=None),
        TaskProgressColumn(), expand=True,
    )
    progress.add_task("train", total=args.games, completed=done)
    main = Table.grid(padding=(0, 2), expand=True)
    for _ in range(3):
        main.add_column(ratio=1)
    main.add_row(
        f"[green]Wins[/green] {wins}  [red]Losses[/red] {losses}  [yellow]Draws[/yellow] {draws}",
        f"[bold]Self-play W%[/bold] {fmt_pct(wins / decisive if decisive else None)}  "
        f"[dim](not skill)[/dim]",
        f"[bold]Skipped[/bold] {skipped} / {done}",
    )
    main.add_row(
        f"[bold]Elapsed[/bold] {duration(elapsed)}   [bold]ETA[/bold] {eta}",
        f"[bold]Avg duel[/bold] {duration(sum(times) / len(times)) if times else '—'}",
        f"[bold]Games overall[/bold] {first_game + done:,} / {last_game:,}",
    )
    main.add_row(
        f"[bold]Train decisions[/bold] {sum(r['decisions'] for r in history):,}",
        f"[bold]Collected policy steps[/bold] {sum(r['steps'] for r in history):,}",
        f"[bold]LR[/bold] {current_lr:.0e}  [bold]Snapshot[/bold] / {args.snapshot_every}",
    )

    activity = Table.grid(padding=(0, 2), expand=True)
    activity.add_column(ratio=1)
    activity.add_column(ratio=1)
    if phase == "evaluation" and eval_progress is not None:
        i, w, l, d, u = eval_progress
        activity.add_row(
            f"[bold magenta]Random benchmark[/bold magenta]  "
            f"game {i}/{args.eval_games}",
            f"[green]W {w}[/green] / [red]L {l}[/red] / "
            f"[yellow]D {d}[/yellow] / [yellow]unfinished {u}[/yellow]",
        )
        activity.add_row(
            "[dim]Stochastic policy; unchanged weights and independent eval seeds[/dim]",
            f"[bold]Evaluation elapsed[/bold] {duration(time.monotonic() - active_started)}",
        )
    elif active_game is None:
        activity.add_row("[dim]Between games[/dim]", "[dim]No active duel[/dim]")
    else:
        activity.add_row(
            f"[bold cyan]Game {active_game + 1}/{args.games}[/bold cyan] · "
            f"{phase}",
            f"[bold]Current game time[/bold] {duration(time.monotonic() - active_started)}",
        )
        if monitor is not None:
            activity.add_row(
                f"[bold]Decisions[/bold] {monitor.decisions:,} / "
                f"{args.max_decisions if args.max_decisions else '∞'}",
                f"[bold]Turn[/bold] {monitor.turn} · "
                f"[bold]Phase[/bold] {monitor.phase} · Player {monitor.player}",
            )

    benchmark = Table.grid(expand=True, padding=(0, 2))
    benchmark.add_column(ratio=1)
    benchmark.add_column(ratio=1)
    benchmark.add_column(ratio=1)
    if evaluations:
        current = evaluations[-1]
        best = max(evaluations, key=lambda r: r["win_rate"])
        baseline = evaluations[0]
        change = (current["win_rate"] - baseline["win_rate"]) * 100
        benchmark.add_row(
            f"[bold green]Latest vs Random[/bold green] {fmt_pct(current['win_rate'])} "
            f"({current['wins']}/{current['games']})",
            f"[bold]Best[/bold] {fmt_pct(best['win_rate'])} at game {best['trained_games']:,}",
            f"[bold]Change since first test[/bold] {change:+.1f} pp",
        )
        benchmark.add_row(
            f"[bold]Finish rate[/bold] {fmt_pct(current['completion_rate'])}",
            f"[bold]95% CI[/bold] {fmt_pct(current['ci_low'])}–{fmt_pct(current['ci_high'])}",
            f"[bold]Eval trend[/bold] {mini_sparkline([r['win_rate'] for r in evaluations])}",
        )
    else:
        benchmark.add_row(
            "[dim]No Random evaluation yet[/dim]",
            f"[bold]Evaluate every[/bold] {args.eval_every} games",
            f"[bold]Benchmark games[/bold] {args.eval_games} each",
        )

    eval_recent = Table(expand=True, box=None, show_header=True,
                        header_style="bold bright_white")
    eval_recent.add_column("At game", justify="right")
    eval_recent.add_column("Wins / losses / draws / unfin", justify="right")
    eval_recent.add_column("Win %", justify="right")
    eval_recent.add_column("Finish %", justify="right")
    eval_recent.add_column("95% CI", justify="right")
    eval_recent.add_column("Avg decisions", justify="right")
    for ev in evaluations[-4:]:
        eval_recent.add_row(
            str(ev["trained_games"]),
            f"{ev['wins']}/{ev['losses']}/{ev['draws']}/{ev['unfinished']}",
            fmt_pct(ev["win_rate"]), fmt_pct(ev["completion_rate"]),
            f"{fmt_pct(ev['ci_low'])}–{fmt_pct(ev['ci_high'])}",
            f"{ev['avg_decisions']:.0f}",
        )
    if not evaluations:
        eval_recent.add_row("—", "—", "—", "—", "—", "—")

    recent = Table(expand=True, box=None, show_header=True,
                   header_style="bold bright_white")
    for name, align in (
        ("Game", "right"), ("Outcome", "left"), ("Decisions", "right"),
        ("Steps", "right"), ("Time", "right"), ("Policy loss", "right"),
        ("Value loss", "right"), ("Entropy", "right"),
    ):
        recent.add_column(name, justify=align)
    for row in history[-5:]:
        color = {"WIN": "green", "LOSS": "red", "DRAW": "yellow", "SKIPPED": "dim"}[row["outcome"]]
        recent.add_row(
            str(row["game"]), f"[{color}]{row['outcome']}[/{color}]",
            f"{row['decisions']:,}", f"{row['steps']:,}", duration(row["seconds"]),
            "—" if row["policy_loss"] is None else f"{row['policy_loss']:+.3f}",
            "—" if row["value_loss"] is None else f"{row['value_loss']:.3f}",
            "—" if row["entropy"] is None else f"{row['entropy']:.3f}",
        )
    if not history:
        recent.add_row(*(["—"] * 8))

    footnote = (
        f"[dim]Model: {checkpoint} | Save / {args.save_every} | "
        f"Numbered checkpoint / {args.checkpoint_every} | "
        f"Evaluation / {args.eval_every}[/dim]"
    )
    return Panel(
        Group(
            Text(f"{args.deck1} vs {args.deck2}  •  Learner vs frozen snapshot  •  "
                 f"No LLM/API cost  •  {model_info}", style="dim"),
            Text(""), progress, Text(""), main,
            Text(""), Panel(activity, title="Current activity", border_style="cyan"),
            Text(""), Panel(Group(benchmark, Text(""), eval_recent),
                           title="[green]Independent benchmark: PPO vs fixed Random[/green]",
                           border_style="green"),
            Text(""), recent, Text(""), Text.from_markup(footnote),
        ),
        title="[bold bright_cyan]YGO-Bench  |  PPO Self-Play v2[/bold bright_cyan]",
        border_style="bright_blue",
    )


def main():
    parser = argparse.ArgumentParser(
        description="Train tiny PPO with live Random evaluation and durable checkpoints."
    )
    parser.add_argument("--deck1", default="EdiBirds")
    parser.add_argument("--deck2", default="EdiBirds")
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--max-decisions", type=int, default=2000)
    parser.add_argument("--snapshot-every", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=10,
                        help="Update the latest checkpoint every N games")
    parser.add_argument("--checkpoint-every", type=int, default=500,
                        help="Save numbered weights + full training state")
    parser.add_argument("--eval-every", type=int, default=500,
                        help="Play independent Random benchmark every N training games")
    parser.add_argument("--eval-games", type=int, default=40,
                        help="Number of shuffled duels per benchmark (even recommended)")
    parser.add_argument("--eval-seed", type=int, default=40000,
                        help="Fixed evaluation seed, never used in training")
    parser.add_argument("--no-eval-start", action="store_true",
                        help="Skip baseline Random evaluation before training")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--resume", action="store_true",
                        help="Resume v2 optimizer/RNG if available, else v1 weights")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--legacy-games", type=int, default=0,
                        help="Number of games already trained with v1, when resuming v1 weights")
    args = parser.parse_args()
    for name in ("games", "snapshot_every", "save_every", "checkpoint_every",
                 "eval_every", "eval_games"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.max_decisions < 0:
        parser.error("--max-decisions must be nonnegative")
    if args.lr <= 0:
        parser.error("--lr must be positive")
    if args.legacy_games < 0:
        parser.error("--legacy-games cannot be negative")
    torch.set_num_threads(1)  # Efficient for this tiny per-decision CPU network.
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    console = Console()
    sources = [PROJECT_ROOT / "resources" / "decks" / f"{deck}.ydk"
               for deck in (args.deck1, args.deck2)]
    for source in sources:
        if not source.is_file():
            parser.error(f"Deck not found: {source}")

    policy = SmallPolicy()
    opponent_model = copy.deepcopy(policy)
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)
    model_file = PROJECT_ROOT / "bench_data" / "tiny_ppo_policy.pt"
    state_file = PROJECT_ROOT / "bench_data" / "tiny_ppo_training_state.pt"
    first_game = 0
    previous_steps = 0
    model_info = "new policy"
    if args.resume:
        if state_file.is_file():
            if args.legacy_games:
                parser.error("--legacy-games is only used when resuming a v1 weights-only checkpoint")
            first_game, previous_steps, model_info = read_training_state(
                state_file, policy, opponent_model, optimizer,
                (args.deck1, args.deck2),
            )
            for group in optimizer.param_groups:
                group["lr"] = args.lr
        elif model_file.is_file():
            policy.load_state_dict(
                torch.load(model_file, map_location="cpu", weights_only=True)
            )
            opponent_model.load_state_dict(policy.state_dict())
            first_game = args.legacy_games
            model_info = (f"v1 weights loaded (optimizer reset; previous games: {first_game:,})")
        else:
            parser.error(f"--resume requested but neither {state_file} nor {model_file} exists")
    opponent_model.eval()
    learner = NeuralAgent(policy, collect=True)
    snapshot = NeuralAgent(opponent_model, collect=False)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_dir = PROJECT_ROOT / "bench_data" / "runs" / "tiny_ppo_selfplay_v2" / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)
    milestone_dir = PROJECT_ROOT / "bench_data" / "checkpoints" / "tiny_ppo" / timestamp
    milestone_dir.mkdir(parents=True, exist_ok=True)
    train_csv = run_dir / "training_history.csv"
    eval_csv = run_dir / "evaluations.csv"
    eval_games_csv = run_dir / "evaluation_games.csv"
    meta_path = run_dir / "settings.json"
    meta_path.write_text(json.dumps(vars(args) | {"first_game": first_game,
                                                   "initial_model": model_info}, indent=2))
    train_fields = ["game", "outcome", "reward", "decisions", "steps", "turns",
                    "seconds", "policy_loss", "value_loss", "entropy", "updates",
                    "termination"]
    eval_fields = ["trained_games", "games", "wins", "losses", "draws", "unfinished",
                   "completed", "win_rate", "win_rate_completed", "completion_rate",
                   "ci_low", "ci_high", "seat0_wins", "seat1_wins", "ppo_errors",
                   "avg_decisions", "seconds"]
    eval_game_fields = ["trained_games", "eval_game", "seat", "outcome", "decisions",
                        "turns", "termination", "illegal_actions"]

    history = []
    evaluations = []
    started = time.monotonic()
    active_game = None
    active_started = started
    monitor = None
    phase = "starting"
    eval_progress = None
    last_game = first_game + args.games
    live = None
    total_previous = previous_steps
    current_absolute_game = first_game
    interrupted = False

    def redraw():
        if live is not None:
            live.update(dashboard(
                args=args, history=history, evaluations=evaluations,
                active_game=active_game, active_started=active_started,
                monitor=monitor, phase=phase, started=started,
                checkpoint=model_file, first_game=first_game,
                last_game=last_game, eval_progress=eval_progress,
                model_info=model_info,
            ))

    def benchmark(at_game, eval_writer, detail_writer):
        nonlocal phase, active_started, eval_progress
        phase = "evaluation"
        active_started = time.monotonic()
        eval_progress = (0, 0, 0, 0, 0)
        redraw()
        policy.eval()
        try:
            def progress_callback(count, w, l, d, u):
                nonlocal eval_progress
                eval_progress = (count, w, l, d, u)
                redraw()
            result = fixed_random_eval(
                network=policy, args=args, sources=sources, at_game=at_game,
                run_dir=run_dir, per_game_writer=detail_writer,
                on_progress=progress_callback,
            )
        finally:
            policy.train()
        evaluations.append(result)
        eval_writer.writerow(result)
        redraw()
        detail_file.flush()
        eval_file.flush()
        # Best policy (based on win / all games), chosen on this session's
        # *repeated* fixed eval set. Still not an independent held-out test.
        if result["win_rate"] >= max(e["win_rate"] for e in evaluations):
            atomic_torch_save(policy.state_dict(), milestone_dir / "best_vs_random.pt")
        eval_progress = None
        return result

    with (train_csv.open("w", newline="", encoding="utf-8") as train_file,
          eval_csv.open("w", newline="", encoding="utf-8") as eval_file,
          eval_games_csv.open("w", newline="", encoding="utf-8") as detail_file):
        train_writer = csv.DictWriter(train_file, fieldnames=train_fields)
        eval_writer = csv.DictWriter(eval_file, fieldnames=eval_fields)
        detail_writer = csv.DictWriter(detail_file, fieldnames=eval_game_fields)
        train_writer.writeheader()
        eval_writer.writeheader()
        detail_writer.writeheader()

        try:
            with Live(
                dashboard(args=args, history=history, evaluations=evaluations,
                          active_game=active_game, active_started=active_started,
                          monitor=monitor, phase=phase, started=started,
                          checkpoint=model_file, first_game=first_game,
                          last_game=last_game, model_info=model_info),
                console=console, refresh_per_second=3, transient=True,
            ) as session_live:
                live = session_live
                if not args.no_eval_start:
                    benchmark(first_game, eval_writer, detail_writer)
                for index in range(args.games):
                    absolute_game = first_game + index  # 0-based for seeds
                    if absolute_game and absolute_game % args.snapshot_every == 0:
                        opponent_model.load_state_dict(policy.state_dict())
                    active_game = index
                    active_started = time.monotonic()
                    seat = absolute_game % 2
                    agents = (learner, snapshot) if seat == 0 else (snapshot, learner)
                    phase = "Playing duel"
                    # Do not collide with original trainer's replay names.
                    replay_path = run_dir / f"train_game_{absolute_game:07d}.jsonl"
                    monitor = ReplayMonitor(replay_path, redraw)
                    redraw()
                    with tempfile.TemporaryDirectory(prefix="ygo_ppo_train_") as folder:
                        folder = Path(folder)
                        deck1 = folder / "p0.ydk"
                        deck2 = folder / "p1.ydk"
                        shuffled_deck(sources[0], deck1, 2 * absolute_game + 100)
                        shuffled_deck(sources[1], deck2, 2 * absolute_game + 101)
                        monitor.start()
                        try:
                            duel = run_duel(
                                deck1, deck2, agent1=agents[0], agent2=agents[1],
                                seed=absolute_game, max_decisions=args.max_decisions,
                                output_dir=run_dir, replay_name=replay_path.name,
                            )
                        finally:
                            monitor.close()
                    monitor = None
                    duel.replay_path.unlink(missing_ok=True)
                    phase = "PPO update"
                    redraw()
                    stats = {"policy_loss": None, "value_loss": None,
                             "entropy": None, "updates": 0}
                    if duel.game_over:
                        reward = (0.0 if duel.winner is None else
                                  (1.0 if duel.winner == seat else -1.0))
                        outcome = ("DRAW" if duel.winner is None else
                                   ("WIN" if duel.winner == seat else "LOSS"))
                        stats = ppo_update(policy, optimizer, learner.trajectory, reward)
                    else:
                        reward, outcome = None, "SKIPPED"
                    entry = {
                        "game": absolute_game + 1,
                        "outcome": outcome, "reward": reward,
                        "decisions": duel.decisions,
                        "steps": len(learner.trajectory),
                        "turns": duel.turn_count,
                        "seconds": round(time.monotonic() - active_started, 2),
                        **stats,
                        "termination": duel.termination,
                    }
                    history.append(entry)
                    total_previous += len(learner.trajectory)
                    current_absolute_game = absolute_game + 1
                    train_writer.writerow(entry)
                    train_file.flush()
                    phase = "between games"
                    active_game = None
                    if current_absolute_game % args.save_every == 0:
                        save_state(
                            policy=policy, opponent=opponent_model,
                            optimizer=optimizer, completed=current_absolute_game,
                            total_steps=total_previous, args=args,
                            model_file=model_file, state_file=state_file,
                        )
                    if current_absolute_game % args.checkpoint_every == 0:
                        save_state(
                            policy=policy, opponent=opponent_model,
                            optimizer=optimizer, completed=current_absolute_game,
                            total_steps=total_previous, args=args,
                            model_file=model_file, state_file=state_file,
                            milestone_dir=milestone_dir,
                        )
                    redraw()
                    if current_absolute_game % args.eval_every == 0:
                        benchmark(current_absolute_game, eval_writer, detail_writer)
                        active_game = None
                        phase = "between games"
                        redraw()
                # Guarantee an end-of-run benchmark even if not at interval.
                if not evaluations or evaluations[-1]["trained_games"] != current_absolute_game:
                    benchmark(current_absolute_game, eval_writer, detail_writer)
                # Always save final numbered milestone and resumable state.
                save_state(policy=policy, opponent=opponent_model,
                           optimizer=optimizer, completed=current_absolute_game,
                           total_steps=total_previous, args=args,
                           model_file=model_file, state_file=state_file,
                           milestone_dir=milestone_dir)
        except KeyboardInterrupt:
            interrupted = True
            console.print("[yellow]Interrupted. Saving most recent weights/state…[/yellow]")
        finally:
            if monitor is not None:
                monitor.close()
            # May have interrupted mid-eval, but training state is still valid.
            save_state(policy=policy, opponent=opponent_model,
                       optimizer=optimizer, completed=current_absolute_game,
                       total_steps=total_previous, args=args,
                       model_file=model_file, state_file=state_file)

    console.print("\n")
    summary = Table(title="PPO self-play v2 — training summary")
    summary.add_column("Metric", style="bold cyan")
    summary.add_column("Result")
    summary.add_row("Status", "Interrupted" if interrupted else "Completed")
    summary.add_row("Training games this run", str(len(history)))
    summary.add_row("Total training games (v2 counter)", str(current_absolute_game))
    summary.add_row("Trained steps this run", f"{sum(r['steps'] for r in history):,}")
    summary.add_row("Model weights", str(model_file))
    summary.add_row("Resumable state (+ optimizer)", str(state_file))
    summary.add_row("Milestone checkpoint folder", str(milestone_dir))
    summary.add_row("Training CSV", str(train_csv))
    summary.add_row("Random evaluation CSV", str(eval_csv))
    summary.add_row("Per-evaluation-game CSV", str(eval_games_csv))
    if evaluations:
        best = max(evaluations, key=lambda e: e["win_rate"])
        last = evaluations[-1]
        summary.add_row("Latest vs Random", fmt_pct(last["win_rate"]))
        summary.add_row("Best vs Random in this run",
                        f"{fmt_pct(best['win_rate'])} at game {best['trained_games']}")
    console.print(summary)
    console.print("[dim]Evaluation uses policy sampling, not greedy argmax. "
                  "Repeated use of fixed evaluation seeds may overfit the benchmark; "
                  "reserve new seeds for a final test.[/dim]")
    console.print("[dim]This is simplified PPO with sparse terminal rewards, not "
                  "production PPO/GAE. Self-play win rate does not measure progress.[/dim]")


if __name__ == "__main__":
    main()
