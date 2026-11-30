"""84 -> 64 -> 64 -> 57 MLP policy for Mini Quoridor.

Coordinates are canonicalized so the current player always aims UP.
The model emits canonical action logits; game actions are converted back
to the physical board before they are applied.
"""
import torch
from torch import nn

from game import ACTION_COUNT, GameState, legal_actions
from data_collection import INPUT_COUNT, canonical_action, encode_state_84


def encode_state(state: GameState) -> torch.Tensor:
    return torch.tensor(encode_state_84(state), dtype=torch.float32)


class PolicyNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(INPUT_COUNT, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, ACTION_COUNT),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


def masked_logits(model: PolicyNetwork, state: GameState) -> torch.Tensor:
    logits = model(encode_state(state))
    legal = legal_actions(state)
    if not legal:
        raise ValueError("Game already finished")
    canonical_legal = [canonical_action(a, state.turn) for a in legal]
    mask = torch.full_like(logits, -1e9)
    mask[canonical_legal] = 0.0
    return logits + mask


def choose_neural_action(model: PolicyNetwork, state: GameState) -> int:
    with torch.no_grad():
        canonical = int(masked_logits(model, state).argmax().item())
    # Reflecting vertically twice restores original board coordinates.
    return canonical_action(canonical, state.turn)


def load_model(path: str, device: str = "cpu") -> PolicyNetwork:
    model = PolicyNetwork().to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.eval()
    return model
