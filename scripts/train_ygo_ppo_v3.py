"""YGO-Bench v3: structured action-conditioned PPO + GAE + snapshot league.

Install this and ygo_ppo_v3.py into YGO-Bench/scripts/.
Requires Python 3.12, torch, numpy and a completed YGO-Bench engine setup.

Example:
  uv run --no-sync python scripts/train_ygo_ppo_v3.py \\
    --deck1 YugiKaiba_VanillaBeat --deck2 YugiKaiba_VanillaBeat \\
    --games 1000 --eval-every 250

On an existing tiny_ppo_policy.pt, can bootstrap by imitating the old v2
model on *winning games* before running new PPO. The new architecture and
checkpoint are separate and are NOT directly weight-compatible with v2.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import sys
import tempfile
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn

from ygo_ppo_v3 import StructuredPolicy, collate, encode, potential, shuffled_deck
from ygobench.agents.base import BaseAgent
from ygobench.agents.random_agent import RandomAgent
from ygobench.config import PROJECT_ROOT
from ygobench.engine.full_duel import run_duel

try:
    from rich.columns import Columns
    from rich.console import Console, Group
    from rich.live import Live
    from rich.panel import Panel
    from rich.progress import BarColumn, Progress, TaskProgressColumn, TextColumn
    from rich.table import Table
    from rich.text import Text
except ImportError:
    # Still train normally in a minimal environment. For the live UI: uv add rich
    Console = None


@dataclass
class Sample:
    features: dict
    action: int
    logp: float
    value: float
    phi: float


class V3Agent(BaseAgent):
    name = "ppo-v3"

    def __init__(self, policy: StructuredPolicy, *, seed=0, learn=False):
        self.policy = policy
        self.seed = seed
        self.learn = learn
        self.trajectory: list[Sample] = []
        self.generator = torch.Generator(device="cpu")
        self.generator.manual_seed(seed)

    def set_seed(self, seed):
        self.seed = seed

    def reset(self):
        self.trajectory = []
        self.generator.manual_seed(self.seed)

    def predict(self, request):
        features, actions = encode(request)
        with torch.inference_mode():
            logits, values = self.policy(collate([features]))
            probs = torch.softmax(logits[0, :len(actions)], dim=-1)
            choice = int(torch.multinomial(probs, 1, generator=self.generator).item())
            if self.learn:
                logp = float(torch.log(probs[choice].clamp_min(1e-12)))
                self.trajectory.append(Sample(
                    features, choice, logp, float(values[0]),
                    potential(request.observation),
                ))
        return actions[choice]


class V2Agent(BaseAgent):
    """Optional old, trained v2 agent for bootstrapping and tougher evaluation."""
    name = "ppo-v2-teacher"

    def __init__(self, checkpoint: Path, seed=0, collect=False):
        from train_ygo_selfplay_v2 import SmallPolicy, encode as old_encode
        self.policy = SmallPolicy()
        self.policy.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        self.policy.eval()
        self.old_encode = old_encode
        self.seed = seed
        self.generator = torch.Generator(device="cpu")
        self.generator.manual_seed(seed)
        self.collect = collect
        self.examples = []

    def set_seed(self, seed):
        self.seed = seed

    def reset(self):
        self.examples = []
        self.generator.manual_seed(self.seed)

    def predict(self, request):
        # V3 excludes meaningless 'shuffle_hand' choices. The teacher's
        # probabilities are renormalized across the same legal subset.
        features, actions = encode(request)
        with torch.inference_mode():
            logits, _ = self.policy(*self.old_encode(request))
            selected = [request.legal_actions.index(action) for action in actions]
            probs = torch.softmax(logits[selected], dim=0)
            chosen = int(torch.multinomial(probs, 1, generator=self.generator).item())
            if self.collect and len(actions) > 1:
                self.examples.append((features, probs.detach().clone()))
        return actions[chosen]


def ppo_update(policy, optimizer, samples, terminal_reward, *,
               gamma, gae_lambda, epochs, batch_size, clip, entropy_coef, value_coef):
    if not samples:
        return {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0,
                "entropy": 0.0, "batches": 0}

    n = len(samples)
    rewards = []
    for j in range(n):
        # Potential-based reward shaping: r' = r + gamma*Phi(s') - Phi(s).
        # This does NOT pay for no-op actions or repeated choice prompts.
        next_phi = samples[j + 1].phi if j + 1 < n else 0.0
        step_reward = gamma * next_phi - samples[j].phi
        if j == n - 1:
            step_reward += terminal_reward
        rewards.append(step_reward)

    advantages, returns = [0.0] * n, [0.0] * n
    gae = 0.0
    for j in range(n - 1, -1, -1):
        next_value = samples[j + 1].value if j + 1 < n else 0.0
        delta = rewards[j] + gamma * next_value - samples[j].value
        gae = delta + gamma * gae_lambda * gae
        advantages[j] = gae
        returns[j] = gae + samples[j].value

    advantages = torch.tensor(advantages, dtype=torch.float32)
    returns = torch.tensor(returns, dtype=torch.float32)
    if n > 1:
        advantages = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1e-6)
    old_lp = torch.tensor([s.logp for s in samples], dtype=torch.float32)
    old_v = torch.tensor([s.value for s in samples], dtype=torch.float32)
    chosen = torch.tensor([s.action for s in samples], dtype=torch.long)

    totals = {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0,
              "batches": 0}
    for _epoch in range(epochs):
        indices = list(range(n))
        random.shuffle(indices)
        for offset in range(0, n, batch_size):
            subset = indices[offset:offset + batch_size]
            feats = collate([samples[j].features for j in subset])
            logits, values = policy(feats)
            logs = torch.log_softmax(logits, dim=1)
            probs = torch.softmax(logits, dim=1)
            action_lp = logs.gather(1, chosen[subset].unsqueeze(1)).squeeze(1)
            ratio = torch.exp((action_lp - old_lp[subset]).clamp(-20, 20))
            adv = advantages[subset]
            policy_loss = -torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).mean()
            value_clipped = old_v[subset] + (values - old_v[subset]).clamp(-clip, clip)
            value_loss = 0.5 * torch.maximum(
                (values - returns[subset]).square(),
                (value_clipped - returns[subset]).square(),
            ).mean()
            entropy = -(probs * logs).sum(-1).mean()
            loss = policy_loss + value_coef * value_loss - entropy_coef * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            for name, value in (("loss", loss), ("policy_loss", policy_loss),
                                ("value_loss", value_loss), ("entropy", entropy)):
                totals[name] += float(value.detach())
            totals["batches"] += 1
    for k in ("loss", "policy_loss", "value_loss", "entropy"):
        totals[k] /= max(1, totals["batches"])
    return totals


def distill(policy, optimizer, examples, *, epochs=3, batch_size=64):
    """Behavioral warm start: KL(teacher || student), only legal candidates."""
    if not examples:
        return 0.0
    losses = []
    for _ in range(epochs):
        random.shuffle(examples)
        for offset in range(0, len(examples), batch_size):
            rows = examples[offset:offset + batch_size]
            inputs = collate([features for features, _ in rows])
            logits, _ = policy(inputs)
            target = torch.zeros_like(logits)
            for i, (_features, p) in enumerate(rows):
                target[i, :len(p)] = p
            loss = -(target * torch.log_softmax(logits, -1)).sum(-1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
    return sum(losses) / len(losses)


def save_torch(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".writing")
    torch.save(obj, tmp)
    tmp.replace(path)


def weights_of(policy):
    return {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}


def win_ci(wins, count):
    if not count:
        return (0, 1)
    z = 1.96
    p = wins / count
    div = 1 + z * z / count
    center = (p + z * z / (2 * count)) / div
    width = z * math.sqrt(p * (1 - p) / count + z * z / (4 * count**2)) / div
    return max(0, center - width), min(1, center + width)




def _duration(seconds):
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:d}h {minutes:02d}m" if hours else f"{minutes:d}m {seconds:02d}s"


def _percent(part, whole):
    return f"{100 * part / whole:.1f}%" if whole else "—"


def _fmt_loss(value):
    return f"{value:+.4f}" if value is not None else "—"


class TrainingDashboard:
    """Read-only terminal UI; never touches model, optimizer or RNG.

    Evaluation history is loaded from prior CSV runs so --resume shows a
    performance trend across separate terminal sessions.
    """

    def __init__(self, *, args, starting_game, starting_steps, best_random, runs_root,
                 has_teacher=False):
        self.args = args
        self.starting_game = starting_game
        self.games_done = starting_game
        self.steps_done = starting_steps
        self.best_random = best_random
        self.has_teacher = has_teacher
        self.run_start = time.monotonic()
        self.completed = 0
        self.last_saved = starting_game
        self.status = "Preparing first training duel"
        self.last_enemy = "—"
        self.last_outcome = "—"
        self.last_ppo = {}
        self.last_game = None
        self.recent = deque(maxlen=100)
        self.opponent_stats = defaultdict(lambda: defaultdict(int))
        self.history = defaultdict(list)
        self.eval_state = None
        self.console = Console() if Console is not None else None
        self.enabled = self.console is not None and sys.stdout.isatty() and not args.no_dashboard
        self.live = None
        self._load_eval_history(runs_root)
        if self.enabled:
            self.progress = Progress(
                TextColumn("[bold cyan]Training"),
                BarColumn(bar_width=None, complete_style="green", finished_style="green"),
                TaskProgressColumn(),
                expand=True,
            )
            self.task = self.progress.add_task("run", total=args.games, completed=0)
            self.live = Live(self.render(), console=self.console,
                             refresh_per_second=3, auto_refresh=False,
                             transient=False, vertical_overflow="ellipsis")

    def _load_eval_history(self, runs_root):
        runs_dir = runs_root.parent
        if not runs_dir.is_dir():
            return
        for csv_file in sorted(runs_dir.glob("*/evaluations.csv")):
            settings_file = csv_file.parent / "settings.json"
            try:
                settings = json.loads(settings_file.read_text())
                if (settings.get("deck1") != self.args.deck1 or
                    settings.get("deck2") != self.args.deck2 or
                    int(settings.get("eval_seed", 9000000)) != self.args.eval_seed):
                    continue
                with csv_file.open(newline="") as handle:
                    for row in csv.DictReader(handle):
                        if not row.get("opponent"):
                            continue
                        episode = int(row["trained_games"])
                        if episode > self.starting_game:
                            continue
                        result = {
                            "opponent": row["opponent"],
                            "games": int(row["games"]),
                            "wins": int(row["wins"]),
                            "losses": int(row["losses"]),
                            "draws": int(row["draws"]),
                            "unfinished": int(row["unfinished"]),
                            "win_rate": float(row["win_rate"]),
                            "completion_rate": float(row["completion_rate"]),
                            "ci_low": float(row["ci_low"]),
                            "ci_high": float(row["ci_high"]),
                            "avg_decisions": float(row["avg_decisions"]),
                        }
                        self.history[row["opponent"]].append((episode, result))
            except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
                continue
        for key in self.history:
            self.history[key].sort(key=lambda item: item[0])

    def start(self):
        if self.live is not None:
            self.live.start(refresh=True)
        else:
            print("Live dashboard unavailable (non-interactive terminal, --no-dashboard "
                  "or missing Rich). Showing periodic text logs.", flush=True)

    def stop(self):
        if self.live is not None:
            self.live.stop()
            self.live = None

    def refresh(self):
        if self.live is not None:
            self.progress.update(self.task, completed=self.completed)
            self.live.update(self.render(), refresh=True)

    def mark_saved(self, games_done, best_random=None):
        self.last_saved = games_done
        if best_random is not None:
            self.best_random = best_random
        self.refresh()

    def record_game(self, *, row, games_done, steps_done):
        self.games_done = games_done
        self.steps_done = steps_done
        self.completed += 1
        self.last_game = row
        self.last_ppo = row
        self.last_enemy = row["enemy"]
        self.last_outcome = row["outcome"]
        self.recent.append(row)
        self.opponent_stats[row["enemy"]][row["outcome"]] += 1
        self.status = f"Training completed game {self.completed:,}/{self.args.games:,}"
        self.refresh()

    def begin_eval(self, opponent, total):
        self.eval_state = {"opponent": opponent, "done": 0, "total": total,
                           "wins": 0, "losses": 0, "draws": 0, "unfinished": 0}
        self.status = f"Evaluating against {opponent}"
        self.refresh()

    def eval_progress(self, opponent, done, total, wins, losses, draws, unfinished):
        self.eval_state = {"opponent": opponent, "done": done, "total": total,
                           "wins": wins, "losses": losses, "draws": draws,
                           "unfinished": unfinished}
        self.refresh()

    def finish_eval(self, result, games_done):
        typ = result["opponent"]
        self.history[typ].append((games_done, result))
        self.eval_state = None
        prev = self.history[typ][-2][1]["win_rate"] if len(self.history[typ]) >= 2 else None
        delta = f" ({100 * (result['win_rate']-prev):+.1f} pp)" if prev is not None else ""
        self.status = (f"Evaluation vs {typ}: {result['wins']}/{result['games']} wins "
                       f"({_percent(result['wins'], result['games'])}){delta}")
        self.refresh()

    def render(self):
        a = self.args
        elapsed = time.monotonic() - self.run_start
        speed = elapsed / self.completed if self.completed else 0
        eta = _duration(speed * (a.games - self.completed)) if self.completed else "calculating…"
        summary = Text()
        summary.append(f"  New games: {self.completed:,}/{a.games:,}", style="bold")
        summary.append(f"  •  Overall: {self.games_done:,}  •  ")
        summary.append(f"Elapsed {_duration(elapsed)}  •  ETA ~{eta}", style="cyan")
        summary.append(f"\n  Decks: {a.deck1} vs {a.deck2}  •  ")
        summary.append("V2 teacher: " + ("yes" if self.has_teacher else "no"))
        summary.append("  •  Snapshot pool / GAE / action-aware policy")
        top = Panel(Group(self.progress, summary), title="[bold]YGO-Bench | PPO Self-Play v3[/bold]",
                    border_style="cyan", padding=(0, 1))

        recent = list(self.recent)
        count = len(recent)
        win_n = sum(x["outcome"] == "win" for x in recent)
        loss_n = sum(x["outcome"] == "loss" for x in recent)
        draw_n = sum(x["outcome"] == "draw" for x in recent)
        unfin_n = sum(x["outcome"] == "unfinished" for x in recent)
        mean_decisions = sum(x["decisions"] for x in recent) / count if count else 0
        mean_time = sum(x["seconds"] for x in recent) / count if count else 0
        train = Table.grid(padding=(0, 2))
        train.add_column(style="dim", no_wrap=True)
        train.add_column(justify="right")
        train.add_row("Last 100 W / L / D / U", f"{win_n}/{loss_n}/{draw_n}/{unfin_n}")
        train.add_row("Last 100 win rate", _percent(win_n, count))
        train.add_row("Duel completion", _percent(count-unfin_n, count))
        train.add_row("Mean decisions / duel", f"{mean_decisions:,.0f}" if count else "—")
        train.add_row("Mean duel duration", f"{mean_time:.1f}s" if count else "—")
        train.add_row("Total learner steps", f"{self.steps_done:,}")
        train.add_row("Last opponent / outcome", f"{self.last_enemy} / {self.last_outcome}")

        ppo = Table.grid(padding=(0, 2))
        ppo.add_column(style="dim", no_wrap=True)
        ppo.add_column(justify="right")
        ppo.add_row("Policy loss", _fmt_loss(self.last_ppo.get("policy_loss")))
        vloss = self.last_ppo.get("value_loss")
        ppo.add_row("Value loss", f"{vloss:.4f}" if vloss is not None else "—")
        ent = self.last_ppo.get("entropy")
        ppo.add_row("Policy entropy", f"{ent:.4f}" if ent is not None else "—")
        ppo.add_row("PPO minibatches", str(self.last_ppo.get("batches", "—")))
        ppo.add_row("Learning rate", f"{a.lr:g}")
        ppo.add_row("Last saved at game", f"{self.last_saved:,}")
        ppo.add_row("Snapshot every", f"{a.snapshot_every} games")
        details = Columns([
            Panel(train, title="Training | session / last 100", border_style="blue"),
            Panel(ppo, title="PPO | most recent update", border_style="magenta"),
        ], equal=True, expand=True)

        opponents = Table(show_header=True, header_style="bold cyan", expand=True,
                          box=None, padding=(0, 2))
        opponents.add_column("Training opponent")
        opponents.add_column("Games", justify="right")
        opponents.add_column("Wins", justify="right")
        opponents.add_column("Losses", justify="right")
        opponents.add_column("Unfinished", justify="right")
        opponents.add_column("Win rate", justify="right")
        for name in ("random", "snapshot", "v2"):
            stats = self.opponent_stats.get(name, {})
            n = sum(stats.values())
            if n or (name == "random" and not self.completed):
                opponents.add_row(name, str(n), str(stats.get("win", 0)),
                                  str(stats.get("loss", 0)), str(stats.get("unfinished", 0)),
                                  _percent(stats.get("win", 0), n))
        opp_panel = Panel(opponents, title="Self-play results by opponent (this session)",
                          border_style="blue", padding=(0, 1))

        benchmark = Table(show_header=True, header_style="bold green", expand=True,
                          box=None, padding=(0, 1))
        benchmark.add_column("Against")
        benchmark.add_column("At game", justify="right")
        benchmark.add_column("W / total", justify="right")
        benchmark.add_column("Win rate", justify="right")
        benchmark.add_column("95% CI", justify="right")
        benchmark.add_column("Δ vs prev", justify="right")
        benchmark.add_column("Finished", justify="right")
        benchmark.add_column("Decisions / duel", justify="right")
        benchmark.add_column("History (last 6)", overflow="fold")
        any_evals = False
        for name in ("random", "v2"):
            history = self.history[name]
            if not history:
                continue
            any_evals = True
            at, res = history[-1]
            previous = history[-2][1]["win_rate"] if len(history) > 1 else None
            delta = f"{(res['win_rate'] - previous)*100:+.1f} pp" if previous is not None else "—"
            trace = "  ".join(f"{game}:{100*item['win_rate']:.0f}%"
                              for game, item in history[-6:])
            benchmark.add_row(
                name, str(at), f"{res['wins']}/{res['games']}",
                f"[bold green]{100*res['win_rate']:.1f}%[/bold green]",
                f"{100*res['ci_low']:.0f}–{100*res['ci_high']:.0f}%",
                delta, f"{100*res['completion_rate']:.0f}%",
                f"{res['avg_decisions']:,.0f}", trace)
        if not any_evals:
            benchmark.add_row("Not measured yet", "—", "—", "—", "—", "—", "—", "—",
                              f"First evaluation after {a.eval_every} new games")
        best_text = f"Best vs Random: {100 * self.best_random:.1f}%" if self.best_random >= 0 else "Best vs Random: not evaluated"
        bench_panel = Panel(Group(benchmark, Text(best_text, style="dim")),
                            title="Independent benchmarks — MAIN PERFORMANCE SIGNAL",
                            border_style="green", padding=(0, 1))

        if self.eval_state:
            e = self.eval_state
            status_msg = (f"[bold yellow]BENCHMARKING vs {e['opponent']} "
                          f"{e['done']}/{e['total']}[/bold yellow]  |  "
                          f"W {e['wins']} • L {e['losses']} • D {e['draws']} "
                          f"• unfinished {e['unfinished']}")
        else:
            until = a.eval_every - (self.completed % a.eval_every)
            status_msg = f"[bold]Status:[/bold] {self.status}  |  Next benchmark in {until} new games"
        footer = Panel(status_msg + "\n[dim]Self-play win % is relative to changing opponents; compare the green benchmark over time. ETA is approximate.[/dim]",
                       border_style="yellow", padding=(0, 1))
        return Group(top, details, opp_panel, bench_panel, footer)


def run_one(*, agents, source_decks, root, seed, label, max_decisions,
            keep_replay=False):
    root.mkdir(parents=True, exist_ok=True)
    # Unique per-duel temp decks. Do not edit the user's original .ydk files.
    with tempfile.TemporaryDirectory(prefix="ygo_v3_deck_") as tmp:
        tmp = Path(tmp)
        decks = []
        for side, original in enumerate(source_decks):
            deck = tmp / f"p{side}.ydk"
            shuffled_deck(original, deck, seed * 2 + side)
            decks.append(deck)
        result = run_duel(decks[0], decks[1], agent1=agents[0], agent2=agents[1],
                          seed=seed, max_decisions=max_decisions,
                          output_dir=root, replay_name=f"{label}.jsonl")
    if not keep_replay:
        result.replay_path.unlink(missing_ok=True)
    return result


def run_eval(policy, *, opponent_kind, old_teacher, source_decks, eval_dir,
             games, seed, max_decisions, keep_replay=False, progress_callback=None):
    learner = V3Agent(policy, learn=False)
    wins = losses = draws = unfinished = illegal = decisions = 0
    for i in range(games):
        pair, seat = i // 2, i % 2
        engine_seed = seed + pair
        learner.set_seed(engine_seed + 150000)
        if opponent_kind == "random":
            enemy = RandomAgent(seed=engine_seed + 100000)
        elif opponent_kind == "v2":
            if old_teacher is None:
                raise ValueError("v2 checkpoint not configured")
            enemy = old_teacher
            enemy.set_seed(engine_seed + 100000)
        else:
            raise ValueError(opponent_kind)
        agents = (learner, enemy) if seat == 0 else (enemy, learner)
        decks = source_decks if seat == 0 else source_decks[::-1]
        result = run_one(agents=agents, source_decks=decks, root=eval_dir,
                         seed=engine_seed, label=f"{opponent_kind}_game_{i:04d}",
                         max_decisions=max_decisions, keep_replay=keep_replay)
        illegal += result.illegal_actions[seat]
        decisions += result.decisions
        if not result.game_over:
            unfinished += 1
        elif result.winner is None:
            draws += 1
        elif result.winner == seat:
            wins += 1
        else:
            losses += 1
        if progress_callback is not None:
            progress_callback(opponent_kind, i + 1, games, wins, losses, draws, unfinished)
    lower, upper = win_ci(wins, games)
    return {"opponent": opponent_kind, "games": games, "wins": wins,
            "losses": losses, "draws": draws, "unfinished": unfinished,
            "win_rate": wins / games, "completion_rate": 1 - unfinished / games,
            "ci_low": lower, "ci_high": upper, "illegal": illegal,
            "avg_decisions": decisions / games}


def bootstrap_from_v2(*, old_teacher, source_decks, root, games, seed,
                      max_decisions, model, optimizer, epochs, max_examples):
    if games <= 0 or old_teacher is None:
        return 0
    old_teacher.collect = True
    examples = []
    teacher_wins = 0
    try:
        for game in range(games):
            seat = game % 2
            game_seed = seed + 2_000_000 + game
            old_teacher.set_seed(game_seed + 3)
            enemy = RandomAgent(seed=game_seed + 5)
            agents = (old_teacher, enemy) if seat == 0 else (enemy, old_teacher)
            decks = source_decks if seat == 0 else source_decks[::-1]
            result = run_one(agents=agents, source_decks=decks, root=root,
                             seed=game_seed, label=f"bootstrap_{game:04d}",
                             max_decisions=max_decisions)
            if result.game_over and result.winner == seat:
                teacher_wins += 1
                remaining = max_examples - len(examples)
                examples.extend(old_teacher.examples[:max(0, remaining)])
            if (game + 1) % 10 == 0 or game + 1 == games:
                print(f"Bootstrap demonstrations: {game+1}/{games}; "
                      f"teacher wins {teacher_wins}; examples {len(examples)}", flush=True)
            if len(examples) >= max_examples:
                break
    finally:
        old_teacher.collect = False
    loss = distill(model, optimizer, examples, epochs=epochs)
    print(f"V2 imitation warm start complete: {len(examples)} examples, "
          f"{epochs} passes, cross entropy {loss:.4f}", flush=True)
    return len(examples)


def choose_enemy(*, game, pool, old_teacher, prob_random, prob_legacy, rng):
    draw = rng.random()
    if draw < prob_random or (not pool and old_teacher is None):
        return "random"
    if old_teacher is not None and draw < prob_random + prob_legacy:
        return "v2"
    if pool:
        return "snapshot"
    return "v2" if old_teacher is not None else "random"


def main():
    parser = argparse.ArgumentParser(description="YGO-Bench structured PPO v3")
    parser.add_argument("--deck1", default="YugiKaiba_VanillaBeat")
    parser.add_argument("--deck2", default="YugiKaiba_VanillaBeat")
    parser.add_argument("--games", type=int, default=1000, help="ADDITIONAL training duels")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-seed", type=int, default=9000000,
                        help="Fixed development evaluation seeds; reserve new seeds for final tests")
    parser.add_argument("--max-decisions", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--gamma", type=float, default=.997)
    parser.add_argument("--gae-lambda", type=float, default=.97)
    parser.add_argument("--clip", type=float, default=.2)
    parser.add_argument("--entropy-coef", type=float, default=.005)
    parser.add_argument("--value-coef", type=float, default=.5)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--snapshot-every", type=int, default=100)
    parser.add_argument("--pool-size", type=int, default=8)
    parser.add_argument("--prob-random", type=float, default=.30)
    parser.add_argument("--prob-legacy", type=float, default=.20)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--eval-games", type=int, default=40)
    parser.add_argument("--teacher-eval-games", type=int, default=20)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--bootstrap-games", type=int, default=30,
                        help="Imitate winning v2 games before NEW v3 training (0 to disable)")
    parser.add_argument("--bootstrap-epochs", type=int, default=3)
    parser.add_argument("--bootstrap-max-examples", type=int, default=6000)
    parser.add_argument("--legacy-checkpoint", type=Path,
                        default=PROJECT_ROOT / "bench_data" / "tiny_ppo_policy.pt")
    parser.add_argument("--no-legacy", action="store_true",
                        help="Start from scratch without v2 demonstrations/opponents")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-dashboard", action="store_true",
                        help="Disable Rich live dashboard and use plain text logs")
    args = parser.parse_args()
    positive = ("games", "max_decisions", "batch_size", "epochs", "snapshot_every", "pool_size",
                "eval_every", "eval_games", "log_every", "save_every", "bootstrap_epochs",
                "bootstrap_max_examples")
    for name in positive:
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.bootstrap_games < 0 or args.teacher_eval_games < 0:
        parser.error("--bootstrap-games and --teacher-eval-games cannot be negative")
    if not 0 < args.gamma <= 1 or not 0 <= args.gae_lambda <= 1:
        parser.error("invalid gamma or GAE lambda")
    if (args.prob_random < 0 or args.prob_legacy < 0 or
        args.prob_random + args.prob_legacy > 1):
        parser.error("opponent probabilities must be nonnegative and sum to <=1")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    src = tuple(PROJECT_ROOT / "resources" / "decks" / f"{name}.ydk"
                for name in (args.deck1, args.deck2))
    for deck in src:
        if not deck.is_file():
            parser.error(f"Deck not found: {deck}")
    model = StructuredPolicy()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    policy_path = PROJECT_ROOT / "bench_data" / "ppo_v3_policy.pt"
    best_path = PROJECT_ROOT / "bench_data" / "ppo_v3_best_random.pt"
    state_path = PROJECT_ROOT / "bench_data" / "ppo_v3_training_state.pt"
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    root = PROJECT_ROOT / "bench_data" / "runs" / "ppo_v3" / timestamp
    root.mkdir(parents=True, exist_ok=True)
    (root / "settings.json").write_text(json.dumps(vars(args), indent=2, default=str))
    pool: deque = deque(maxlen=args.pool_size)
    games_done, best_random, steps_done = 0, -1.0, 0
    if args.resume:
        if not state_path.is_file():
            parser.error(f"Cannot resume: no full v3 training state at {state_path}")
        old = torch.load(state_path, map_location="cpu", weights_only=True)
        if old.get("version") != 3:
            parser.error("Incompatible v3 checkpoint version")
        if tuple(old.get("decks", ())) != (args.deck1, args.deck2):
            parser.error("Resume deck names mismatch")
        model.load_state_dict(old["model"])
        optimizer.load_state_dict(old["optimizer"])
        for group in optimizer.param_groups:
            group["lr"] = args.lr
        pool.extend(old.get("pool", []))
        games_done = int(old["games"])
        steps_done = int(old.get("steps", 0))
        best_random = float(old.get("best_random", -1))
        torch.set_rng_state(old["torch_rng"])
        random.setstate(old["python_rng"])
        print(f"Resumed full v3 training at game {games_done}", flush=True)
    teacher = None
    if not args.no_legacy and args.legacy_checkpoint.is_file():
        teacher = V2Agent(args.legacy_checkpoint, seed=args.seed + 5000)
        print(f"Loaded pretrained v2 checkpoint as teacher: {args.legacy_checkpoint}", flush=True)
    elif not args.no_legacy:
        print("No old v2 model found; training from scratch.", flush=True)

    if args.resume:
        # Initializing the optional legacy teacher consumes torch RNG; restore
        # the exact saved sampling RNG only after constructing every network.
        torch.set_rng_state(old["torch_rng"])
        random.setstate(old["python_rng"])

    def save_all():
        save_torch(weights_of(model), policy_path)
        state = {"version": 3, "decks": (args.deck1, args.deck2),
                 "model": weights_of(model), "optimizer": optimizer.state_dict(),
                 "pool": list(pool), "games": games_done, "steps": steps_done,
                 "best_random": best_random, "torch_rng": torch.get_rng_state(),
                 "python_rng": random.getstate()}
        save_torch(state, state_path)

    if not args.resume and teacher is not None and args.bootstrap_games:
        print("Starting v2-to-v3 imitation warm start (winning duels only)...", flush=True)
        bootstrap_from_v2(old_teacher=teacher, source_decks=src,
                          root=root / "bootstrap", games=args.bootstrap_games,
                          seed=args.seed, max_decisions=args.max_decisions,
                          model=model, optimizer=optimizer, epochs=args.bootstrap_epochs,
                          max_examples=args.bootstrap_max_examples)
    if not pool:
        pool.append(weights_of(model))
    save_all()

    learner = V3Agent(model, learn=True)
    frozen = StructuredPolicy().eval()
    log_fields = ["game", "enemy", "outcome", "steps", "decisions", "turns",
                  "seconds", "policy_loss", "value_loss", "entropy", "batches"]
    eval_fields = ["trained_games", "opponent", "games", "wins", "losses", "draws",
                   "unfinished", "win_rate", "completion_rate", "ci_low", "ci_high",
                   "illegal", "avg_decisions"]
    started = time.monotonic()
    completed_in_session = 0
    wins_last = deque(maxlen=100)
    dashboard = TrainingDashboard(args=args, starting_game=games_done,
                                  starting_steps=steps_done, best_random=best_random,
                                  runs_root=root, has_teacher=teacher is not None)
    dashboard.start()
    try:
        with (root / "train.csv").open("w", newline="") as train_file, \
             (root / "evaluations.csv").open("w", newline="") as eval_file:
            writer = csv.DictWriter(train_file, fieldnames=log_fields)
            eval_writer = csv.DictWriter(eval_file, fieldnames=eval_fields)
            writer.writeheader()
            eval_writer.writeheader()
            for _ in range(args.games):
                game_start = time.monotonic()
                seat = games_done % 2
                engine_seed = args.seed + games_done * 997 + 10000
                learner.set_seed(engine_seed + 20000)
                enemy_type = choose_enemy(game=games_done, pool=pool,
                                          old_teacher=teacher,
                                          prob_random=args.prob_random,
                                          prob_legacy=args.prob_legacy, rng=random)
                if enemy_type == "random":
                    opponent = RandomAgent(seed=engine_seed + 30000)
                elif enemy_type == "v2":
                    opponent = teacher
                    opponent.set_seed(engine_seed + 30000)
                else:
                    frozen.load_state_dict(random.choice(list(pool)))
                    opponent = V3Agent(frozen, seed=engine_seed + 30000)
                agents = (learner, opponent) if seat == 0 else (opponent, learner)
                duel = run_one(agents=agents, source_decks=src,
                               root=root / "train_replays", seed=engine_seed,
                               label=f"game_{games_done + 1:07d}",
                               max_decisions=args.max_decisions)
                stats = {"policy_loss": None, "value_loss": None,
                         "entropy": None, "batches": 0}
                if duel.game_over:
                    reward = 0.0 if duel.winner is None else (1.0 if duel.winner == seat else -1.0)
                    outcome = "draw" if duel.winner is None else ("win" if reward > 0 else "loss")
                    stats = ppo_update(model, optimizer, learner.trajectory, reward,
                                       gamma=args.gamma, gae_lambda=args.gae_lambda,
                                       epochs=args.epochs, batch_size=args.batch_size,
                                       clip=args.clip, entropy_coef=args.entropy_coef,
                                       value_coef=args.value_coef)
                else:
                    outcome = "unfinished"  # no invented winner, no PPO update
                steps_done += len(learner.trajectory)
                games_done += 1
                completed_in_session += 1
                wins_last.append(outcome == "win")
                row = {"game": games_done, "enemy": enemy_type, "outcome": outcome,
                       "steps": len(learner.trajectory), "decisions": duel.decisions,
                       "turns": duel.turn_count, "seconds": round(time.monotonic() - game_start, 2),
                       **{k: stats[k] for k in ("policy_loss", "value_loss", "entropy", "batches")}}
                writer.writerow(row)
                train_file.flush()
                dashboard.record_game(row=row, games_done=games_done, steps_done=steps_done)
                if games_done % args.snapshot_every == 0:
                    pool.append(weights_of(model))
                if games_done % args.save_every == 0:
                    save_all()
                    dashboard.mark_saved(games_done, best_random)
                if not dashboard.enabled and completed_in_session % args.log_every == 0:
                    print(f"Game {completed_in_session:,}/{args.games:,} "
                          f"(overall {games_done:,}) | enemy {enemy_type:<8} | "
                          f"{outcome:<10} | last100 wins {sum(wins_last)}/{len(wins_last)} "
                          f"| steps {len(learner.trajectory)} | "
                          f"PPO {stats['policy_loss'] if stats['policy_loss'] is not None else 0:+.3f} "
                          f"| value {stats['value_loss'] if stats['value_loss'] is not None else 0:.3f} "
                          f"| elapsed {(time.monotonic() - started)/60:.1f}m", flush=True)
                if completed_in_session % args.eval_every == 0:
                    if not dashboard.enabled:
                        print(f"\nEvaluating saved candidate at game {games_done}...", flush=True)
                    model.eval()
                    opponent_types = [("random", args.eval_games)]
                    if teacher is not None and args.teacher_eval_games:
                        opponent_types.append(("v2", args.teacher_eval_games))
                    for typ, count in opponent_types:
                        dashboard.begin_eval(typ, count)
                        result = run_eval(model, opponent_kind=typ, old_teacher=teacher,
                                          source_decks=src, eval_dir=root / "eval_replays",
                                          games=count, seed=args.eval_seed,
                                          max_decisions=args.max_decisions,
                                          progress_callback=dashboard.eval_progress)
                        dashboard.finish_eval(result, games_done)
                        eval_writer.writerow({"trained_games": games_done, **result})
                        eval_file.flush()
                        if not dashboard.enabled:
                            print(f"  vs {typ}: {result['wins']}/{count} wins "
                              f"({100*result['win_rate']:.1f}% "
                              f"95% CI {100*result['ci_low']:.1f}–{100*result['ci_high']:.1f}%), "
                              f"finish {100*result['completion_rate']:.0f}%, "
                              f"illegal {result['illegal']}", flush=True)
                        if typ == "random" and result["win_rate"] > best_random:
                            best_random = result["win_rate"]
                            save_torch(weights_of(model), best_path)
                    model.train()
                    save_all()
                    dashboard.mark_saved(games_done, best_random)
                    if not dashboard.enabled:
                        print("", flush=True)
    except KeyboardInterrupt:
        if not dashboard.enabled:
            print("\nInterrupted; saving current v3 model and optimizer.", flush=True)
    finally:
        dashboard.stop()
        save_all()
        print("\nTraining finished or paused.")
        print("Model:", policy_path)
        print("Resumable checkpoint:", state_path)
        print("CSV/replays:", root)
        print("To continue: add --resume --games N (N additional games).", flush=True)


if __name__ == "__main__":
    main()
