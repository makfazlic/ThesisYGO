"""Official YGO-Bench duel/arena adapter for structured PPO v3.

Install as ygobench/agents/ppo_agent_v3.py. Register 'ppo-v3' in factory.py.
Override checkpoint via the environment variable YGO_PPO_V3_CHECKPOINT.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

from ygobench.agents.base import BaseAgent
from ygobench.config import PROJECT_ROOT
from ygobench.engine.protocol import ActionChoice, DecisionRequest


class PPOAgentV3(BaseAgent):
    name = "ppo-v3"

    def __init__(self, *, seed: int = 0, checkpoint: Path | None = None):
        scripts = str(PROJECT_ROOT / "scripts")
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
        from ygo_ppo_v3 import StructuredPolicy, collate, encode

        self._collate, self._encode = collate, encode
        self.network = StructuredPolicy().eval()
        supplied = os.environ.get("YGO_PPO_V3_CHECKPOINT")
        path = checkpoint or (Path(supplied).expanduser() if supplied else
                              PROJECT_ROOT / "bench_data" / "ppo_v3_policy.pt")
        if not path.is_file():
            raise FileNotFoundError(f"No PPO-v3 checkpoint at {path}. Train v3 first.")
        weights = torch.load(path, map_location="cpu", weights_only=True)
        self.network.load_state_dict(weights)
        self._seed = int(seed)
        self._generator = torch.Generator(device="cpu")
        self.reset()

    def reset(self):
        self._generator.manual_seed(self._seed)

    def predict(self, decision: DecisionRequest) -> ActionChoice:
        features, legal = self._encode(decision)
        if len(legal) == 1:
            return legal[0]
        with torch.inference_mode():
            logits, _ = self.network(self._collate([features]))
            probs = torch.softmax(logits[0, :len(legal)], dim=-1)
            index = int(torch.multinomial(probs, 1, generator=self._generator).item())
        return legal[index]
