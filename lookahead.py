"""Distance-aware lookahead for Mini Quoridor.

Score each legal action by how much it shortens OUR shortest route and how
much it lengthens the OPPONENT's route. For the best candidates, also
evaluate the opponent's strongest immediate response.

This is an inference-time planner. It does not change the .pth weights.
"""
from dataclasses import dataclass

import torch

from game import SIZE, GameState, apply_action, legal_actions, shortest_distance
from data_collection import canonical_action
from neural_net import PolicyNetwork, encode_state


@dataclass(frozen=True)
class MoveAnalysis:
    action: int
    own_before: int
    own_after: int
    opponent_before: int
    opponent_after: int
    immediate_score: float
    worst_reply_score: float
    total_score: float


def position_value(state: GameState, player: int) -> float:
    """High is good for player. Based on reachable BFS routes, not straight lines."""
    if state.winner == player:
        return 100.0
    if state.winner == 1 - player:
        return -100.0
    own = shortest_distance(state, player)
    opponent = shortest_distance(state, 1 - player)
    # Walls are scarce; all else equal, prefer preserving them.
    wall_balance = state.remaining[player] - state.remaining[1 - player]
    return 1.0 * (opponent - own) + 0.15 * wall_balance


def analyze_actions(state: GameState, model: PolicyNetwork | None = None,
                    lookahead_candidates: int = 4) -> list[MoveAnalysis]:
    """Return legal moves best-first. Search opponent replies for top candidates.

    Expensive two-ply expansion is limited to the 4 best immediate candidates.
    The neural policy contributes only a small tie-breaker preference.
    """
    actor = state.turn
    actions = legal_actions(state)
    if not actions:
        return []
    own_before = shortest_distance(state, actor)
    opp_before = shortest_distance(state, 1 - actor)

    policy_preference = {}
    if model is not None:
        with torch.no_grad():
            logits = model(encode_state(state))
            canonical = [canonical_action(a, actor) for a in actions]
            max_logit = max(logits[i].item() for i in canonical)
            for action, index in zip(actions, canonical):
                # Small relative preference only; distance calculation dominates.
                policy_preference[action] = 0.04 * max(-2.0, logits[index].item() - max_logit)

    candidates = []
    for action in actions:
        nxt = apply_action(state, action)
        own_after = shortest_distance(nxt, actor)
        opp_after = shortest_distance(nxt, 1 - actor)
        own_gain = own_before - own_after
        opp_delay = opp_after - opp_before
        wall_cost = 0.15 if action >= SIZE * SIZE else 0.0
        immediate = (own_gain + opp_delay - wall_cost
                     + policy_preference.get(action, 0.0))
        if nxt.winner == actor:
            immediate += 100.0
        candidates.append((immediate, action, nxt, own_after, opp_after))

    candidates.sort(reverse=True, key=lambda item: item[0])
    top_actions = {item[1] for item in candidates[:max(1, lookahead_candidates)]}
    analyses = []
    for immediate, action, nxt, own_after, opp_after in candidates:
        if nxt.winner == actor:
            worst_response = 100.0
            total = 100.0
        elif action in top_actions:
            # Opponent minimizes OUR positional value. Include their wins.
            replies = legal_actions(nxt)
            worst_response = min(
                (position_value(apply_action(nxt, reply), actor) for reply in replies),
                default=position_value(nxt, actor),
            )
            # Main criterion is safety after best reply, plus immediate path progress.
            total = worst_response + 0.20 * immediate
        else:
            # Unexpanded actions must not overtake expanded actions due to
            # incomparable scoring. Kept for diagnostics only.
            worst_response = position_value(nxt, actor)
            total = float('-inf')
        analyses.append(MoveAnalysis(
            action, own_before, own_after, opp_before, opp_after,
            immediate, worst_response, total,
        ))
    analyses.sort(key=lambda row: row.total_score, reverse=True)
    return analyses


def choose_lookahead_action(state: GameState, model: PolicyNetwork | None = None,
                            lookahead_candidates: int = 4) -> int:
    ranked = analyze_actions(state, model, lookahead_candidates)
    if not ranked:
        raise ValueError("Cannot select an action from a finished game")
    return ranked[0].action
