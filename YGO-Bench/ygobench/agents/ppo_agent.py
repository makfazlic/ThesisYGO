"""Load trained tiny PPO weights as a normal YGO-Bench full-duel agent.

Put this file in YGO-Bench/ygobench/agents/ppo_agent.py.
Requires scripts/train_ygo_selfplay_v2.py and bench_data/tiny_ppo_policy.pt.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

from ygobench.agents.base import BaseAgent
from ygobench.config import PROJECT_ROOT
from ygobench.engine.protocol import ActionChoice, DecisionRequest


class PPOAgent(BaseAgent):
    name = "ppo"

    def __init__(self, *, seed: int = 0, checkpoint: Path | None = None):
        # Reuse the EXACT encoding and network architecture used for training.
        scripts = str(PROJECT_ROOT / "scripts")
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
        from train_ygo_selfplay_v2 import SmallPolicy, encode

        self._encode = encode
        self._seed = seed
        self._rng = torch.Generator(device="cpu").manual_seed(seed)
        self.network = SmallPolicy()
        path = checkpoint or (PROJECT_ROOT / "bench_data" / "tiny_ppo_policy.pt")
        if not path.is_file():
            raise FileNotFoundError(f"PPO checkpoint not found: {path}")
        weights = torch.load(path, map_location="cpu", weights_only=True)
        self.network.load_state_dict(weights)
        self.network.eval()

    def reset(self) -> None:
        self._rng.manual_seed(self._seed)

    def predict(self, decision: DecisionRequest) -> ActionChoice:
        actions = decision.legal_actions
        if not actions:
            raise ValueError("No legal actions supplied")
        if len(actions) == 1:
            return actions[0]
        # Sample learned probabilities: greedy argmax previously caused loops.
        with torch.inference_mode():
            logits, _ = self.network(*self._encode(decision))
            index = torch.multinomial(
                torch.softmax(logits, dim=0),
                num_samples=1,
                generator=self._rng,
            ).item()
        return actions[int(index)]
