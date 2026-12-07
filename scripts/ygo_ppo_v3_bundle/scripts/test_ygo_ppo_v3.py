"""Small no-engine unit tests for the v3 encoder, target handling and PPO.

Run from YGO-Bench root:
  uv run --no-sync python scripts/test_ygo_ppo_v3.py
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import torch

from ygo_ppo_v3 import StructuredPolicy, collate, encode


def test_targets():
    # Mirrors the actual replay's Man-Eater Bug targeting prompt.
    observation = {
        "you": {"lp": 8000, "hand_count": 4, "monster_zone": [
            {"zone_index": 1, "code": 54652250, "name": "Man-Eater Bug",
             "position": "face_up_defense", "attack": 450, "defense": 600,
             "type_flags": ["monster", "effect", "flip"]}]},
        "opponent": {"lp": 8000, "hand_count": 5, "monster_zone": [
            {"zone_index": 1, "code": 97590747, "name": "La Jinn",
             "position": "face_up_attack", "attack": 1800, "defense": 1000,
             "type_flags": ["monster", "normal"]}]},
        "chain": [{"code": 54652250, "desc": "FLIP: Target 1 monster on the field; destroy it."}],
        "decision": {"responder": "select_card", "cards": [
            {"name": "La Jinn", "controller": "opponent", "location": "monster_zone",
             "sequence": 1, "code": 97590747},
            {"name": "Man-Eater Bug", "controller": "you", "location": "monster_zone",
             "sequence": 1, "code": 54652250}], "min": 1, "max": 1},
        "phase": "battle", "turn": 2, "turn_player": "opponent",
    }
    from collections import namedtuple
    Act = namedtuple("Act", "tool arguments label")
    request = SimpleNamespace(
        observation=observation, player=0, decision_type="select_card",
        legal_actions=(
            Act("select_card", {"indices": [0], "cancel": False}, "La Jinn"),
            Act("select_card", {"indices": [1], "cancel": False}, "Man-Eater Bug"),
        ))
    features, actions = encode(request)
    assert len(actions) == 2
    af = features["af"]
    assert af[0, 16] == 1 and af[0, 15] == 0, "opponent target must be recognized"
    assert af[1, 15] == 1 and af[1, 16] == 0, "own target must be recognized"
    assert af[0, 31] == 1 and af[1, 30] == 1, "effect-target interaction missing"
    assert math.isclose(float(af[0, 22]), 1800/4000, abs_tol=1e-5), "target ATK did not resolve"
    return request


def test_ppo(request):
    from train_ygo_ppo_v3 import Sample, ppo_update
    model = StructuredPolicy()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    encoded, actions = encode(request)
    logits, value = model(collate([encoded]))
    probs = torch.softmax(logits[0, :len(actions)], -1)
    samples = []
    for i in range(8):
        selected = i % 2
        samples.append(Sample(encoded, selected,
                              float(torch.log(probs[selected]).detach()),
                              float(value[0].detach()), 0.0))
    stats = ppo_update(model, optimizer, samples, 1.0, gamma=.997,
                       gae_lambda=.97, epochs=2, batch_size=4,
                       clip=.2, entropy_coef=.005, value_coef=.5)
    assert stats["batches"] == 4
    for key in ("loss", "policy_loss", "value_loss", "entropy"):
        assert math.isfinite(stats[key]), (key, stats)
    return stats


if __name__ == "__main__":
    request = test_targets()
    print("Target owner, effect, and ATK encoding: PASS")
    print("Batched PPO+GAE update: PASS", test_ppo(request))
