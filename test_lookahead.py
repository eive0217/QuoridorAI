"""Quick checks for the inference-time distance lookahead.

Run: python test_lookahead.py
No pretrained .pth file required for these checks.
"""
import unittest

from game import GameState, apply_action, legal_actions, shortest_distance, SIZE
from lookahead import analyze_actions, choose_lookahead_action


class LookaheadTests(unittest.TestCase):
    def test_move_toward_goal_reduces_own_distance(self):
        state = GameState()
        action = 3 * SIZE + 2  # P0: (4,2) -> (3,2)
        self.assertIn(action, legal_actions(state))
        nxt = apply_action(state, action)
        self.assertEqual(shortest_distance(state, 0), 4)
        self.assertEqual(shortest_distance(nxt, 0), 3)
        self.assertEqual(shortest_distance(nxt, 1), 4)

    def test_analysis_reports_correct_distances(self):
        state = GameState()
        scores = analyze_actions(state, lookahead_candidates=2)
        self.assertEqual(len(scores), len(legal_actions(state)))
        self.assertEqual(scores[0].action, choose_lookahead_action(state, lookahead_candidates=2))
        move = next(x for x in scores if x.action == 3 * SIZE + 2)
        self.assertEqual(move.own_before, 4)
        self.assertEqual(move.own_after, 3)
        self.assertEqual(move.opponent_before, 4)
        self.assertEqual(move.opponent_after, 4)

    def test_p1_can_choose_legal_action(self):
        state = GameState()
        state.turn = 1
        choice = choose_lookahead_action(state, lookahead_candidates=2)
        self.assertIn(choice, legal_actions(state))

    def test_does_not_change_original_state(self):
        state = GameState()
        original = state.clone()
        choose_lookahead_action(state, lookahead_candidates=2)
        self.assertEqual(state, original)


if __name__ == "__main__":
    unittest.main()
