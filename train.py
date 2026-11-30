"""Stable-ish Mini Quoridor REINFORCE experiment with checkpoint selection.

Keeps the 84 -> 64 -> 64 -> 57 policy. Uses opponent-distance shaping,
a mixture of self-play / frozen starting-policy / heuristic opponents, periodic
held-out matches, and saves the best evaluated checkpoint.

Example:
 python train.py --episodes 1000
"""
import argparse
import random
from collections import deque
from pathlib import Path

import torch
from torch.distributions import Categorical

from game import GameState, apply_action, shortest_distance
from agents import heuristic_action
from data_collection import canonical_action
from neural_net import PolicyNetwork, masked_logits, choose_neural_action


def play_evaluation(model, games=20, seed=2027, max_turns=100):
    """Balanced, deterministic-seeded games vs heuristic. Does not change training RNG."""
    saved_py = random.getstate()
    saved_torch = torch.get_rng_state()
    wins = [0, 0]
    losses = [0, 0]
    draws = [0, 0]
    try:
        random.seed(seed)
        model.eval()
        with torch.no_grad():
            for idx in range(games):
                side = idx % 2
                state = GameState()
                for _ in range(max_turns):
                    if state.turn == side:
                        action = choose_neural_action(model, state)
                    else:
                        action = heuristic_action(state)
                    state = apply_action(state, action)
                    if state.winner is not None:
                        break
                if state.winner is None:
                    draws[side] += 1
                elif state.winner == side:
                    wins[side] += 1
                else:
                    losses[side] += 1
    finally:
        random.setstate(saved_py)
        torch.set_rng_state(saved_torch)
        model.train()
    return {"win": sum(wins), "loss": sum(losses), "draw": sum(draws),
            "first_wins": wins[0], "second_wins": wins[1],
            "score": (sum(wins) + 0.5 * sum(draws)) / games}


def checkpoint(model, destination):
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def train(episodes, init, best_path, last_path, lr, seed, eval_every, eval_games,
          frozen_prob, heuristic_prob, max_turns, own_weight, opponent_weight):
    if frozen_prob < 0 or heuristic_prob < 0 or frozen_prob + heuristic_prob > 1:
        raise ValueError("Opponent probabilities must be >=0 and sum to <=1")
    if episodes <= 0 or eval_every <= 0 or eval_games < 2 or max_turns <= 0:
        raise ValueError("Invalid training/evaluation counts")
    if own_weight < 0 or opponent_weight < 0:
        raise ValueError("Distance reward weights must be nonnegative")

    if init and (Path(init).resolve() == Path(best_path).resolve() or Path(init).resolve() == Path(last_path).resolve()):
        raise ValueError("Training outputs must not overwrite --init checkpoint")
    random.seed(seed)
    torch.manual_seed(seed)
    model = PolicyNetwork()
    frozen = PolicyNetwork()
    if init:
        weights = torch.load(init, map_location="cpu", weights_only=True)
        model.load_state_dict(weights)
        frozen.load_state_dict(weights)
        print(f"Continuing reinforcement learning from: {init}", flush=True)
    else:
        frozen.load_state_dict(model.state_dict())
        print("WARNING: no --init; starting from random weights", flush=True)
    frozen.eval()
    for param in frozen.parameters():
        param.requires_grad_(False)

    print(f"Route shaping weights: own={own_weight}, opponent={opponent_weight}", flush=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    baseline = play_evaluation(model, games=eval_games)
    best_score = baseline["score"]
    checkpoint(model, best_path)
    print(f"Baseline: {baseline} | best saved: {best_path}", flush=True)

    recent = deque(maxlen=100)
    for episode in range(1, episodes + 1):
        model.train()
        state = GameState()
        trajectories = {0: [], 1: []}
        # During self-play both sides learn; otherwise only learner side learns.
        r = random.random()
        mode = ("frozen" if r < frozen_prob else
                "heuristic" if r < frozen_prob + heuristic_prob else "self")
        learner_side = random.randrange(2)
        for _ in range(max_turns):
            who = state.turn
            own_before = shortest_distance(state, who)
            foe_before = shortest_distance(state, 1 - who)
            learner_turn = mode == "self" or who == learner_side

            if not learner_turn and mode == "heuristic":
                action = heuristic_action(state)
                logprob = entropy = None
            elif not learner_turn:
                action = choose_neural_action(frozen, state)
                logprob = entropy = None
            else:
                dist = Categorical(logits=masked_logits(model, state))
                pick = dist.sample()
                action = canonical_action(int(pick.item()), who)
                logprob = dist.log_prob(pick)
                entropy = dist.entropy()

            next_state = apply_action(state, action)
            own_after = shortest_distance(next_state, who)
            foe_after = shortest_distance(next_state, 1 - who)

            # Separate incentives: shorten our own route and lengthen the opponent route.
            # Distances are shortest legal wall-respecting paths, not Euclidean distances.
            # A positive own_gain means we moved closer to our goal.
            # A positive foe_delay means the opponent now needs more steps.
            own_gain = own_before - own_after
            foe_delay = foe_after - foe_before
            own_bonus = own_weight * max(-3, min(3, own_gain))
            block_bonus = opponent_weight * max(-3, min(3, foe_delay))
            reward = own_bonus + block_bonus - 0.002
            if next_state.winner == who:
                reward += 1.0
            trajectories[who].append((logprob, entropy, reward))
            state = next_state
            if state.winner is not None:
                break

        recent.append(state.winner)
        terms = []
        for player, seq in trajectories.items():
            rewards = [r for _, _, r in seq]
            if state.winner is not None and state.winner != player and rewards:
                rewards[-1] -= 1.0
            running = 0.0
            returns = []
            for reward in reversed(rewards):
                running = reward + 0.98 * running
                returns.append(running)
            returns.reverse()
            for (logprob, entropy, _), outcome in zip(seq, returns):
                if logprob is not None:
                    terms.append(-logprob * outcome - 0.01 * entropy)
        if terms:
            loss = torch.stack(terms).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        if episode % 100 == 0:
            print(f"Episode {episode}/{episodes} | recent winner P0:"
                  f"{sum(w == 0 for w in recent)} P1:"
                  f"{sum(w == 1 for w in recent)} draws:"
                  f"{sum(w is None for w in recent)}", flush=True)

        if episode % eval_every == 0 or episode == episodes:
            evaluation = play_evaluation(model, games=eval_games)
            print(f"Evaluation at {episode}: {evaluation}", flush=True)
            if evaluation["score"] > best_score:
                best_score = evaluation["score"]
                checkpoint(model, best_path)
                print(f"NEW BEST: {best_score:.1%} saved to {best_path}", flush=True)

    checkpoint(model, last_path)
    print(f"Last checkpoint: {last_path}", flush=True)
    print(f"Best checkpoint: {best_path}; best evaluated score: {best_score:.1%}", flush=True)
    print("Checkpoint scoring is noisy with small eval samples. Re-evaluate on 100+ games.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--init", default="models/mini_quoridor_rl_best.pth")
    parser.add_argument("--best", default="models/mini_quoridor_rl_v3_best.pth")
    parser.add_argument("--last", default="models/mini_quoridor_rl_v3_last.pth")
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--eval-games", type=int, default=20)
    parser.add_argument("--frozen-prob", type=float, default=0.35)
    parser.add_argument("--heuristic-prob", type=float, default=0.25)
    parser.add_argument("--max-turns", type=int, default=100)
    parser.add_argument("--own-weight", type=float, default=0.04,
                        help="Reward per step reduced from own shortest path")
    parser.add_argument("--opponent-weight", type=float, default=0.04,
                        help="Reward per step added to opponent shortest path")
    args = parser.parse_args()
    train(args.episodes, args.init, args.best, args.last, args.lr, args.seed,
          args.eval_every, args.eval_games, args.frozen_prob,
          args.heuristic_prob, args.max_turns,
          args.own_weight, args.opponent_weight)
