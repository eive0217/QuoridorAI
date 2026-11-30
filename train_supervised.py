"""Behavioral cloning from completed human-vs-heuristic games.

Usage:
    python train_supervised.py
    python train_supervised.py --epochs 150 --loss-weight 0.3

The split is done by game, not by move (24 training / 6 validation
for 30 games), to prevent same-game information leakage.
"""
import argparse
import json
import random
from pathlib import Path

import torch
from torch import nn

from data_collection import INPUT_COUNT
from game import ACTION_COUNT
from neural_net import PolicyNetwork


def read_games(path):
    games = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            game = json.loads(line)
            if game.get("opponent") != "heuristic" or game.get("result") not in ("win", "loss"):
                raise ValueError(f"Invalid game at line {line_number}")
            if not game.get("moves"):
                raise ValueError(f"Empty moves at line {line_number}")
            for move in game["moves"]:
                state = move["state"]
                action = move["action"]
                legal = move["legal_actions"]
                if len(state) != INPUT_COUNT or not (0 <= action < ACTION_COUNT):
                    raise ValueError(f"Invalid state/action at line {line_number}")
                if action not in legal or not all(0 <= a < ACTION_COUNT for a in legal):
                    raise ValueError(f"Invalid legal actions at line {line_number}")
            games.append(game)
    if len(games) < 2:
        raise ValueError("At least two completed games are required")
    return games


def prepare(games):
    rows = []
    for game in games:
        weight = 1.0 if game["result"] == "win" else 0.3
        for move in game["moves"]:
            legal_mask = torch.full((ACTION_COUNT,), -1e9)
            legal_mask[move["legal_actions"]] = 0.0
            rows.append((
                torch.tensor(move["state"], dtype=torch.float32),
                int(move["action"]),
                legal_mask,
                weight,
            ))
    return rows


def measure(model, rows):
    model.eval()
    with torch.no_grad():
        inputs = torch.stack([r[0] for r in rows])
        labels = torch.tensor([r[1] for r in rows], dtype=torch.long)
        masks = torch.stack([r[2] for r in rows])
        logits = model(inputs) + masks
        loss = nn.functional.cross_entropy(logits, labels).item()
        accuracy = (logits.argmax(dim=1) == labels).float().mean().item()
    return loss, accuracy


def train(path, save, epochs, lr, seed, val_games, patience, loss_weight):
    random.seed(seed)
    torch.manual_seed(seed)
    games = read_games(path)
    random.shuffle(games)
    val_games = max(1, min(val_games, len(games) - 1))
    train_games, valid_games = games[:-val_games], games[-val_games:]
    train_rows, valid_rows = prepare(train_games), prepare(valid_games)
    # Optional weight for actions in lost games; retain all samples.
    for i, row in enumerate(train_rows):
        train_rows[i] = (row[0], row[1], row[2], 1.0 if row[3] == 1.0 else loss_weight)

    model = PolicyNetwork()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best = float("inf")
    no_improvement = 0
    save_path = Path(save)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Games: {len(games)}, train: {len(train_games)}, validation: {len(valid_games)}")
    print(f"Moves: train {len(train_rows)}, validation {len(valid_rows)}")
    for epoch in range(1, epochs + 1):
        model.train()
        random.shuffle(train_rows)
        total = 0.0
        for start in range(0, len(train_rows), 32):
            batch = train_rows[start:start + 32]
            inputs = torch.stack([r[0] for r in batch])
            labels = torch.tensor([r[1] for r in batch], dtype=torch.long)
            mask = torch.stack([r[2] for r in batch])
            weights = torch.tensor([r[3] for r in batch])
            logits = model(inputs) + mask
            losses = nn.functional.cross_entropy(logits, labels, reduction="none")
            loss = (losses * weights).sum() / weights.sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * len(batch)

        val_loss, val_acc = measure(model, valid_rows)
        if val_loss < best - 1e-5:
            best = val_loss
            no_improvement = 0
            torch.save(model.state_dict(), save_path)
        else:
            no_improvement += 1
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"Epoch {epoch:3d} | train loss {total / len(train_rows):.3f} | "
                  f"val loss {val_loss:.3f} | val accuracy {val_acc:.1%}")
        if no_improvement >= patience:
            print(f"Early stopping at epoch {epoch} (patience={patience})")
            break

    best_model = PolicyNetwork()
    best_model.load_state_dict(torch.load(save_path, map_location="cpu", weights_only=True))
    train_loss, train_acc = measure(best_model, train_rows)
    val_loss, val_acc = measure(best_model, valid_rows)
    print(f"Saved best model: {save_path}")
    print(f"Train accuracy: {train_acc:.1%}; validation accuracy: {val_acc:.1%}")
    print("Validation accuracy measures human-action imitation, NOT game win rate.")
    print("Next: python evaluate.py --games 100 --opponent heuristic")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/human_games.jsonl")
    p.add_argument("--save", default="models/mini_quoridor.pth")
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-games", type=int, default=6)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--loss-weight", type=float, default=0.3,
                   help="Relative training weight of actions from lost games")
    a = p.parse_args()
    train(a.data, a.save, a.epochs, a.lr, a.seed, a.val_games, a.patience, a.loss_weight)
