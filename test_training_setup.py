"""Lightweight consistency checks for the 84-input policy and human data.

Run: python test_training_setup.py
"""
import json
from pathlib import Path

from data_collection import INPUT_COUNT, canonical_action, encode_state_84
from game import ACTION_COUNT, GameState, apply_action, legal_actions
from neural_net import PolicyNetwork, masked_logits, choose_neural_action


def main():
    import torch

    model = PolicyNetwork()
    assert sum(p.numel() for p in model.parameters()) == 13305
    assert model(torch.zeros(INPUT_COUNT)).shape == (ACTION_COUNT,)
    for player in (0, 1):
        state = GameState()
        state.turn = player
        assert len(encode_state_84(state)) == 84
        for a in legal_actions(state):
            assert canonical_action(canonical_action(a, player), player) == a
        assert choose_neural_action(model, state) in legal_actions(state)
        assert masked_logits(model, state).shape == (57,)

    path = Path("data/human_games.jsonl")
    if path.exists():
        count = 0
        moves = 0
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            game = json.loads(line)
            for record in game["moves"]:
                assert len(record["state"]) == 84
                assert record["action"] in record["legal_actions"]
                moves += 1
            count += 1
        print(f"Validated {count} recorded games / {moves} moves")
    print("PASS: 84 features, 57 actions, 13,305 params, canonical/legal moves")


if __name__ == "__main__":
    main()
