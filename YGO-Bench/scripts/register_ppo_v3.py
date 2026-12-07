"""Idempotently register PPO-v3 in YGO-Bench's official agent factory.

Run once from the project root:
  uv run --no-sync python scripts/register_ppo_v3.py
"""
from __future__ import annotations

import ast
from pathlib import Path

from ygobench.config import PROJECT_ROOT


def main():
    path = Path(PROJECT_ROOT) / "ygobench" / "agents" / "factory.py"
    if not path.is_file():
        raise SystemExit(f"Cannot find YGO-Bench agent factory at {path}")
    contents = path.read_text()
    if 'if agent_id == "ppo-v3":' in contents or "if agent_id == 'ppo-v3':" in contents:
        print("ppo-v3 is already registered in", path)
        return
    needle = "def create_agent(agent_id: str, *, seed: int = 0) -> BaseAgent:\n"
    if contents.count(needle) != 1:
        raise SystemExit("Factory signature changed; add the registration manually instead.")
    addition = ("    if agent_id == \"ppo-v3\":\n"
                "        from ygobench.agents.ppo_agent_v3 import PPOAgentV3\n"
                "        return PPOAgentV3(seed=seed)\n")
    new_contents = contents.replace(needle, needle + addition)
    ast.parse(new_contents, filename=str(path))
    backup = path.with_name("factory.py.pre_ppo_v3_backup")
    if not backup.exists():
        backup.write_text(contents)
    path.write_text(new_contents)
    print("Registered ppo-v3. Original factory backup:", backup)


if __name__ == "__main__":
    main()
