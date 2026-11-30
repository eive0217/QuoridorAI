"""Evaluate neural Mini Quoridor against seeded heuristic/random opponents.

Alternates the model's player side and reports side-specific results.
Usage: python evaluate.py --model models/mini_quoridor_rl_best.pth --games 100 --opponent heuristic
"""
import argparse
import random

from game import GameState, apply_action
from agents import random_action, heuristic_action
from neural_net import load_model, choose_neural_action


def evaluate(path: str, games: int, opponent: str, seed: int = 123, max_turns: int = 150):
    if games <= 0:
        raise ValueError("--games must be positive")
    random.seed(seed)
    model = load_model(path)
    bot = random_action if opponent == "random" else heuristic_action
    results = {"win": 0, "loss": 0, "draw": 0}
    by_side = {0: {"win": 0, "loss": 0, "draw": 0},
               1: {"win": 0, "loss": 0, "draw": 0}}

    for i in range(games):
        state = GameState()
        neural_player = i % 2
        for _ in range(max_turns):
            action = (choose_neural_action(model, state)
                      if state.turn == neural_player else bot(state))
            state = apply_action(state, action)
            if state.winner is not None:
                break
        outcome = ("draw" if state.winner is None else
                   "win" if state.winner == neural_player else "loss")
        results[outcome] += 1
        by_side[neural_player][outcome] += 1

        if (i + 1) % 20 == 0 or i + 1 == games:
            print(f"Completed {i + 1}/{games}", flush=True)

    print(f"{games} games vs {opponent}: {results} | win rate = "
          f"{100 * results['win'] / games:.1f}%")
    for side, counts in by_side.items():
        n = sum(counts.values())
        if n:
            print(f"  {'First (P0)' if side == 0 else 'Second (P1)'}: "
                  f"{counts} | win rate = {100 * counts['win'] / n:.1f}%")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/mini_quoridor_rl_best.pth")
    p.add_argument("--games", type=int, default=100)
    p.add_argument("--opponent", choices=["random", "heuristic"], default="random")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--max-turns", type=int, default=150)
    args = p.parse_args()
    evaluate(args.model, args.games, args.opponent, args.seed, args.max_turns)
