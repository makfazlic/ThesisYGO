# YGO-Bench PPO v3 — structured policy, GAE, opponent league

A **new model architecture** designed for the user's local M2 MacBook Air (16 GB).
This is a **research prototype**, not a proven human-level agent. Neither the
framework nor the specific performance has been tested against the complete
ocgcore runtime here; the neural network, target features and optimizer have
been unit-tested offline. Training and evaluation must run inside your own
YGO-Bench environment.

## Install

From the `YGO-Bench/` repository root, extract this bundle so that you have:

```text
scripts/ygo_ppo_v3.py
scripts/train_ygo_ppo_v3.py
scripts/eval_ygo_ppo_v3.py
scripts/test_ygo_ppo_v3.py
scripts/register_ppo_v3.py
ygobench/agents/ppo_agent_v3.py
```

If you downloaded a ZIP to `~/Downloads/ygo_ppo_v3_bundle.zip`:

```bash
cd /Users/makfazlic/Desktop/Thesis-Protos/YGO-Bench
unzip -o ~/Downloads/ygo_ppo_v3_bundle.zip -d .
uv run --no-sync python scripts/test_ygo_ppo_v3.py
uv run --no-sync python scripts/register_ppo_v3.py
```

If your repo is elsewhere, `cd` to its actual location. Run `uv add 'torch==2.7.1'`
if torch isn't already installed, using the existing macOS-compatible version.

**The installer only adds the `ppo-v3` factory entry.** It backs up the
original `ygobench/agents/factory.py`. The existing `ppo` agent, v2 weights and
trainer are not touched.

## Start with 100 games to verify

```bash
uv run --no-sync python scripts/train_ygo_ppo_v3.py \
  --deck1 YugiKaiba_VanillaBeat \
  --deck2 YugiKaiba_VanillaBeat \
  --games 100 \
  --eval-every 100 \
  --eval-games 20
```

Then resume for longer training (the `--games` count means additional games):

```bash
uv run --no-sync python scripts/train_ygo_ppo_v3.py \
  --deck1 YugiKaiba_VanillaBeat \
  --deck2 YugiKaiba_VanillaBeat \
  --games 2000 \
  --resume \
  --eval-every 250 \
  --eval-games 40
```

The default **v2-to-v3 warm start** looks for
`bench_data/tiny_ppo_policy.pt`, and learns from 30 winning v2-teacher duels
before new PPO training. There is **no direct v2 weight loading** because the
new architecture differs; it uses behavior imitation from v2 instead.
`--no-legacy` disables the teacher and starts from scratch.

## Evaluate with new, independent seeds

```bash
uv run --no-sync python scripts/eval_ygo_ppo_v3.py \
  --deck1 YugiKaiba_VanillaBeat \
  --deck2 YugiKaiba_VanillaBeat \
  --opponent random \
  --games 200 \
  --seed 123456789
```

To evaluate against the older v2 checkpoint instead of Random:

```bash
uv run --no-sync python scripts/eval_ygo_ppo_v3.py \
  --opponent v2 --games 100 --seed 123456789
```

Both swap player seats, independently shuffle decks from seeded copies and
report wins, draws, unfinished games, invalid actions, and a Wilson interval.
Use a seed not used in training or periodic evaluation for final testing.

## Play/watch using YGO-Bench's official `duel`

```bash
uv run --no-sync ygo-bench duel \
  --deck1 YugiKaiba_VanillaBeat \
  --deck2 YugiKaiba_VanillaBeat \
  --agent1 ppo-v3 \
  --agent2 random \
  --seed 42
```

The official `duel` command creates its normal JSONL replay. If you have
already added deck shuffling to `full_duel.py`, it remains in effect. The
training/evaluation scripts shuffle external copies even without that patch.
To use the best-on-development-evaluation checkpoint in the official duel:

```bash
YGO_PPO_V3_CHECKPOINT=bench_data/ppo_v3_best_random.pt \
uv run --no-sync ygo-bench duel \
  --deck1 YugiKaiba_VanillaBeat \
  --deck2 YugiKaiba_VanillaBeat \
  --agent1 ppo-v3 --agent2 random --seed 43
```

## What changed from v2

- Explicit ownership of targets, target ATK/DEF/level, and action-command
  features. The **Man-Eater Bug effect** produces distinct action vectors for
  enemy versus friendly targets, including an interaction with `destroy`.
- Hashed card-ID embeddings and variable-sized, masked legal action scoring.
- PPO clipped policy objective, clipped value objective, **GAE**, per-duel
  advantage normalization, gradient clipping, modest potential-based shaping.
- A **league** of eight earlier v3 checkpoints, plus Random and, if present,
  the stronger older v2 as an opponent.
- Optional imitation warm-start from winning v2 games; reproducible shuffling,
  save/resume with optimizer and RNG, evaluation vs Random and v2.
- `shuffle_hand` filtered from *agent* candidate actions to avoid pointless
  loops without changing engine or legal-action generation.

## Files and safety

```text
bench_data/ppo_v3_policy.pt            latest v3 weights
bench_data/ppo_v3_best_random.pt       best on repeated development eval
bench_data/ppo_v3_training_state.pt    resume policy + optimizer + opponent pool
bench_data/runs/ppo_v3/...             CSV logs
bench_data/runs/ppo_v3_test/...        held-out evaluation CSV
```

These are **independent** from `bench_data/tiny_ppo_policy.pt` and v2 state.
Do not compare first-100-games v3 with the fully trained v2 until enough
learning has occurred. 92.5% vs Random is your **v2 reference point**, not an
expected v3 starting performance. Full expert-level Yu-Gi-Oh! still requires
richer datasets/opponents and controlled human testing.
