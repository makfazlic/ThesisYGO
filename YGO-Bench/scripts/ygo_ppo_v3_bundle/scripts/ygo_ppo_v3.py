"""Shared structured observation/action encoder and actor-critic for YGO-Bench v3.

Install as scripts/ygo_ppo_v3.py. Only uses information visible in the
per-player DecisionRequest; it deliberately masks facedown opponent cards.
"""
from __future__ import annotations

import hashlib
import random
from pathlib import Path

import torch
from torch import nn

CARD_VOCAB = 16384
CARD_DIM = 24
CARD_FEATS = 16
STATE_FEATS = 30
ACTION_FEATS = 46
MAX_CARDS = 64


def card_id(value) -> int:
    try:
        number = int(value)
        return 1 + (number % (CARD_VOCAB - 1)) if number else 0
    except (ValueError, TypeError):
        return 0


def token_id(value: str, modulo: int = 512) -> int:
    digest = hashlib.blake2b(value.lower().encode("utf8"), digest_size=8).digest()
    return 1 + int.from_bytes(digest, "little") % (modulo - 1)


def owner_of(card: dict, perspective: int) -> str:
    val = card.get("controller", card.get("owner"))
    if isinstance(val, int):
        return "you" if val == perspective else "opponent"
    if val in ("you", "opponent"):
        return val
    return "unknown"


def public_card_code(card: dict, owner: str, zone: str) -> int:
    if owner == "opponent" and (card.get("face_down") or
      (str(card.get("position", "")).startswith("face_down") and zone not in ("graveyard", "banished")) or
      zone == "hand"):
        return 0
    return card_id(card.get("code"))


def occupied(side: dict, zone: str):
    return [c for c in side.get(zone, []) if isinstance(c, dict) and not c.get("empty")]


def card_features(card: dict, owner: str, zone: str, perspective: int):
    code = public_card_code(card, owner, zone)
    visible = bool(code)
    flags = set(card.get("type_flags") or []) if visible else set()
    pos = str(card.get("position", ""))
    loc_num = {"hand": 1, "monster_zone": 2, "spell_trap_zone": 3,
               "graveyard": 4, "banished": 5}.get(zone, 0)
    features = [
        1.0 if owner == "you" else -1.0,
        loc_num / 5.0,
        float(card.get("zone_index", card.get("sequence", 0)) or 0) / 7.0,
        float(visible),
        float(bool(card.get("face_down")) or pos.startswith("face_down")),
        min(2.0, float(card.get("attack", 0) or 0) / 4000.0) if visible else 0.0,
        min(2.0, float(card.get("defense", 0) or 0) / 4000.0) if visible else 0.0,
        float(card.get("level", 0) or 0) / 12.0 if visible else 0.0,
        float("monster" in flags),
        float("effect" in flags),
        float("spell" in flags),
        float("trap" in flags),
        float(zone == "hand"),
        float("attack" in pos),
        float("defense" in pos),
        1.0,
    ]
    return code, features


def potential(obs: dict) -> float:
    """Small visible-state potential; used only as gamma-consistent shaping.

    No hidden opponent cards, no reward for shuffling or repeating actions.
    """
    you, opp = obs.get("you") or {}, obs.get("opponent") or {}
    lp_delta = (float(you.get("lp", 8000)) - float(opp.get("lp", 8000))) / 8000.0
    you_mon = occupied(you, "monster_zone")
    opp_mon = occupied(opp, "monster_zone")
    atk_you = sum(float(c.get("attack", 0) or 0) for c in you_mon)
    atk_opp = sum(float(c.get("attack", 0) or 0) for c in opp_mon
                  if not c.get("face_down") and not str(c.get("position", "")).startswith("face_down"))
    # Very small board incentive; terminal winning still dominates the objective.
    return 0.20 * max(-1.0, min(1.0, lp_delta)) + \
           0.04 * max(-1.0, min(1.0, (atk_you - atk_opp) / 8000.0)) + \
           0.02 * max(-1.0, min(1.0, (len(you_mon) - len(opp_mon)) / 5.0))


def relevant_action_card(request, action):
    """Resolve the concrete target/source behind a legal engine action.

    Especially important for select_card indices (Man-Eater Bug targets).
    """
    decision = request.observation.get("decision") or {}
    args = action.arguments
    tool = action.tool
    candidate = None
    if tool in ("select_idlecmd", "select_battlecmd"):
        for row in decision.get("choices") or []:
            if (row.get("command") == args.get("command") and
                    row.get("index") == args.get("index")):
                candidate = row.get("card")
                break
    elif tool in ("select_card", "select_tribute", "select_sum"):
        indices = args.get("indices") or []
        cards = decision.get("cards") or decision.get("optional_cards") or []
        if indices and isinstance(indices[0], int) and 0 <= indices[0] < len(cards):
            candidate = cards[indices[0]]
    elif tool == "select_chain":
        i = args.get("index")
        cards = decision.get("cards") or []
        if isinstance(i, int) and 0 <= i < len(cards):
            candidate = cards[i]
    elif tool == "select_unselect_card":
        i = args.get("index")
        cards = (decision.get("selectable_cards") or []) + (decision.get("selected_cards") or [])
        if isinstance(i, int) and 0 <= i < len(cards):
            candidate = cards[i]
    return candidate if isinstance(candidate, dict) else None


def enrich_target(candidate: dict, obs: dict, perspective: int):
    """Fill target ATK/DEF/type from matching *visible* cards on the field.

    Decision prompts sometimes give only code/name/controller/sequence, not stats.
    """
    result = candidate.copy()
    owner = owner_of(result, perspective)
    location = str(result.get("location", ""))
    # Match exact zone and slot first; do not infer opponent hidden identities.
    side = obs.get(owner) or {}
    zones = [location] if location in ("hand", "monster_zone", "spell_trap_zone", "graveyard") else \
            ["monster_zone", "spell_trap_zone", "hand", "graveyard"]
    for zone in zones:
        for field_card in occupied(side, zone):
            if ("sequence" in result and
                int(field_card.get("zone_index", field_card.get("sequence", -2))) != int(result["sequence"])):
                continue
            # If both have codes, don't accidentally copy stats from the wrong card.
            if field_card.get("code") and result.get("code") and \
               str(field_card["code"]) != str(result["code"]):
                continue
            result = {**field_card, **result}
            if "location" not in result:
                result["location"] = zone
            return result
    return result


def encode(request, *, remove_shuffle: bool = True):
    """Return tensors and the corresponding engine-legal candidate actions."""
    obs = request.observation
    you, opp = obs.get("you") or {}, obs.get("opponent") or {}
    numbers = []
    for side in (you, opp):
        mons = occupied(side, "monster_zone")
        spells = occupied(side, "spell_trap_zone")
        visible_attacks = [float(c.get("attack", 0) or 0) for c in mons
                           if side is you or (not c.get("face_down") and
                               not str(c.get("position", "")).startswith("face_down"))]
        numbers += [
            float(side.get("lp", 8000)) / 8000.0,
            float(side.get("deck_count", 40)) / 40.0,
            float(side.get("hand_count", 0)) / 10.0,
            float(side.get("grave_count", 0)) / 40.0,
            float(side.get("banished_count", 0)) / 40.0,
            float(side.get("extra_deck_count", 0)) / 15.0,
            len(mons) / 7.0,
            len(spells) / 5.0,
            sum(visible_attacks) / 10000.0,
            max(visible_attacks, default=0.0) / 4000.0,
        ]
    phase = str(obs.get("phase", ""))
    numbers += [float(obs.get("turn", 1)) / 50.0,
                float(obs.get("turn_player") == "you"),
                float(phase == "draw"), float(phase == "standby"),
                float(phase == "main1"), float(phase == "battle"),
                float(phase == "main2"), float(phase == "end"),
                float(bool(obs.get("chain"))),
                float(obs.get("turn", 1) > 40)]
    assert len(numbers) == STATE_FEATS

    card_codes, card_nums = [], []
    # Most strategically relevant zones first; graves last if truncation needed.
    for owner, side in (("you", you), ("opponent", opp)):
        for zone, maximum in (("monster_zone", 7), ("spell_trap_zone", 5),
                              ("hand", 10), ("graveyard", 10)):
            for c in occupied(side, zone)[:maximum]:
                idx, feat = card_features(c, owner, zone, request.player)
                card_codes.append(idx)
                card_nums.append(feat)
    card_codes = card_codes[:MAX_CARDS]
    card_nums = card_nums[:MAX_CARDS]
    if not card_codes:
        card_codes, card_nums = [0], [[0.0] * CARD_FEATS]

    actions = tuple(a for a in request.legal_actions
                    if not (remove_shuffle and a.tool == "select_idlecmd"
                            and a.arguments.get("command") == "shuffle_hand"))
    if not actions:
        actions = request.legal_actions
    if not actions:
        raise ValueError("No legal YGO-Bench actions")

    active = (obs.get("chain") or [{}])[-1]
    if not isinstance(active, dict):
        active = {}
    source_code = card_id(active.get("code"))
    effect_desc = str(active.get("desc", "")).lower()
    destroy_effect = "destroy" in effect_desc
    control_effect = "control" in effect_desc
    a_tool, a_command, a_card, a_nums = [], [], [], []
    decision = obs.get("decision") or {}
    for j, a in enumerate(actions):
        args, tool = a.arguments, a.tool
        command = str(args.get("command", ""))
        target = relevant_action_card(request, a)
        if target:
            target = enrich_target(target, obs, request.player)
        else:
            target = {}
        owner = owner_of(target, request.player)
        zone = str(target.get("location", ""))
        card_code = public_card_code(target, owner, zone)
        flags = set(target.get("type_flags") or []) if card_code else set()
        if owner == "opponent" and (target.get("face_down") or
                                   str(target.get("position", "")).startswith("face_down")):
            card_code = 0
            flags = set()
        attack = float(target.get("attack", 0) or 0) / 4000.0 if card_code else 0.0
        defense = float(target.get("defense", 0) or 0) / 4000.0 if card_code else 0.0
        indices = args.get("indices") or []
        idx = args.get("index")
        idx = idx if isinstance(idx, int) else 0
        mine, theirs = float(owner == "you"), float(owner == "opponent")
        position = str(target.get("position", ""))
        pos_arg = args.get("position")
        pos_bit = int(pos_arg) if isinstance(pos_arg, int) else 0
        places = args.get("places") or []
        place = places[0] if places and isinstance(places[0], dict) else {}
        place_loc = str(place.get("location", ""))
        place_owner = place.get("player")
        place_seat = place_owner if isinstance(place_owner, int) else -1
        numbers_action = [
            min(1.0, len(actions) / 64.0), j / max(1, len(actions) - 1),
            idx / 32.0, len(indices) / 5.0,
            float(bool(args.get("cancel"))), float(args.get("index") is None),
            float(command == "shuffle_hand"),
            float(command in ("to_end_phase", "to_main_phase_2", "to_battle_phase")),
            float("attack" in command),
            float(command in ("summon", "spsummon")),
            float(command == "activate"), float(command.startswith("set_")),
            float(tool == "select_card"), float(tool == "select_place"),
            float(tool == "select_tribute"), mine, theirs,
            float(owner == "unknown"), float(bool(card_code)),
            float("monster" in flags or zone == "monster_zone"),
            float("spell" in flags), float("trap" in flags),
            attack, defense,
            float(target.get("level", 0) or 0) / 12.0 if card_code else 0.0,
            float(bool(target.get("face_down")) or position.startswith("face_down")),
            float("attack" in position),
            float(zone == "hand"), float(zone == "monster_zone"),
            float(destroy_effect),
            float(destroy_effect) * mine,
            float(destroy_effect) * theirs,
            float(control_effect) * theirs,
            float(a.label.startswith("passive")),
            float(bool(card_code)),
            float(bool(card_code) and card_code == source_code),
            float(args.get("accept") is True),
            float(args.get("accept") is False),
            float(bool(pos_bit & 1)),  # face-up attack
            float(bool(pos_bit & 4)),  # face-up defense
            float(bool(pos_bit & 2)),  # face-down attack
            float(bool(pos_bit & 8)),  # face-down defense
            float(place.get("sequence", 0) or 0) / 7.0,
            float(place_loc == "monster_zone"),
            float(place_seat == request.player),
            float(tool == "select_chain" and args.get("index") is None),
        ]
        assert len(numbers_action) == ACTION_FEATS
        a_tool.append(token_id(tool))
        a_command.append(token_id(command or tool))
        a_card.append(card_code)
        a_nums.append(numbers_action)

    return {
        "s": torch.tensor(numbers, dtype=torch.float32),
        "cards": torch.tensor(card_codes, dtype=torch.long),
        "cardf": torch.tensor(card_nums, dtype=torch.float32),
        "tools": torch.tensor(a_tool, dtype=torch.long),
        "commands": torch.tensor(a_command, dtype=torch.long),
        "targets": torch.tensor(a_card, dtype=torch.long),
        "source": torch.tensor(source_code, dtype=torch.long),
        "af": torch.tensor(a_nums, dtype=torch.float32),
    }, actions


def collate(encoded: list[dict]):
    b = len(encoded)
    mc = max(len(x["cards"]) for x in encoded)
    ma = max(len(x["tools"]) for x in encoded)
    out = {
        "s": torch.stack([x["s"] for x in encoded]),
        "cards": torch.zeros((b, mc), dtype=torch.long),
        "cardf": torch.zeros((b, mc, CARD_FEATS), dtype=torch.float32),
        "tools": torch.zeros((b, ma), dtype=torch.long),
        "commands": torch.zeros((b, ma), dtype=torch.long),
        "targets": torch.zeros((b, ma), dtype=torch.long),
        "source": torch.stack([x["source"] for x in encoded]),
        "af": torch.zeros((b, ma, ACTION_FEATS), dtype=torch.float32),
        "mask": torch.zeros((b, ma), dtype=torch.bool),
    }
    for j, x in enumerate(encoded):
        n, a = len(x["cards"]), len(x["tools"])
        out["cards"][j, :n] = x["cards"]
        out["cardf"][j, :n] = x["cardf"]
        out["tools"][j, :a] = x["tools"]
        out["commands"][j, :a] = x["commands"]
        out["targets"][j, :a] = x["targets"]
        out["af"][j, :a] = x["af"]
        out["mask"][j, :a] = True
    return out


class StructuredPolicy(nn.Module):
    """Variable-action masked actor-critic with explicit card/target semantics."""
    def __init__(self, hidden: int = 128):
        super().__init__()
        self.card_embedding = nn.Embedding(CARD_VOCAB, CARD_DIM, padding_idx=0)
        self.tool_embedding = nn.Embedding(512, 12, padding_idx=0)
        self.command_embedding = nn.Embedding(512, 12, padding_idx=0)
        self.card_encoder = nn.Sequential(nn.Linear(CARD_DIM + CARD_FEATS, 64), nn.ReLU(),
                                          nn.Linear(64, 48), nn.ReLU())
        self.state_encoder = nn.Sequential(nn.Linear(STATE_FEATS + 48 * 2 + CARD_DIM, hidden),
                                           nn.LayerNorm(hidden), nn.Tanh())
        self.action_encoder = nn.Sequential(nn.Linear(hidden + 12 + 12 + CARD_DIM + ACTION_FEATS, hidden),
                                            nn.Tanh(), nn.Linear(hidden, 1))
        self.value_head = nn.Linear(hidden, 1)

    def forward(self, batch):
        card_emb = self.card_embedding(batch["cards"])
        card_features = self.card_encoder(torch.cat([card_emb, batch["cardf"]], dim=-1))
        occupied_mask = batch["cardf"][..., -1] > 0
        denominator = occupied_mask.sum(1).clamp_min(1).unsqueeze(-1)
        avg = (card_features * occupied_mask.unsqueeze(-1)).sum(1) / denominator
        peak = card_features.masked_fill(~occupied_mask.unsqueeze(-1), -1e8).max(1).values
        peak = torch.where(occupied_mask.any(1).unsqueeze(-1), peak, torch.zeros_like(peak))
        state = self.state_encoder(torch.cat([
            batch["s"], avg, peak, self.card_embedding(batch["source"])
        ], dim=-1))
        expanded_state = state.unsqueeze(1).expand(-1, batch["tools"].shape[1], -1)
        action_features = torch.cat([
            expanded_state, self.tool_embedding(batch["tools"]),
            self.command_embedding(batch["commands"]),
            self.card_embedding(batch["targets"]), batch["af"]
        ], dim=-1)
        logits = self.action_encoder(action_features).squeeze(-1)
        logits = logits.masked_fill(~batch["mask"], -1e9)
        return logits, self.value_head(state).squeeze(-1)


def shuffled_deck(original: Path, destination: Path, seed: int):
    """Seeded external deck shuffle: works even without patching the engine."""
    lines = original.read_text().splitlines()
    begin, end = lines.index("#main") + 1, lines.index("#extra")
    cards = [row for row in lines[begin:end] if row.strip().isdigit()]
    random.Random(seed).shuffle(cards)
    destination.write_text("\n".join(lines[:begin] + cards + lines[end:]) + "\n")
