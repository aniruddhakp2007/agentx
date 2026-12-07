import unittest
from time import perf_counter

from client.board import BoardState
from client.types import Action, PlacedBomb, TurnState, move
from strategy import (
    _collision_action_score,
    _opponent_escape_analysis,
    evaluate_action,
)


def make_state(
    *,
    pos=(4, 4),
    opp=None,
    obstacles=(),
    trails=(),
    pickup=False,
    has_bomb=False,
    placed=None,
):
    board = BoardState(
        size=9,
        pos=pos,
        opp=opp,
        obstacles=set(obstacles),
        trails=set(trails),
    )
    board.mark_vision(pos)
    return TurnState(
        t=4,
        pos=pos,
        opp=opp,
        trails=list(trails),
        pickup=pickup,
        has_bomb=has_bomb,
        placed=placed,
        strikes=0,
        deadline_ms=0,
        board=board,
    )


class StrategyTests(unittest.TestCase):
    def evaluate(self, state, match_state=None):
        legal = state.board.legal_moves()
        fallback = move(legal[0])
        action = evaluate_action(
            state,
            match_state or {},
            legal,
            fallback,
            perf_counter() + 0.5,
        )
        self.assertIsInstance(action, Action)
        self.assertEqual(action.kind, "MOVE")
        self.assertIn(action.dir, legal)
        return action

    def test_chooses_only_from_legal_moves(self):
        state = make_state(pos=(4, 4), opp=(4, 6), obstacles={(3, 4), (5, 4)})

        self.evaluate(state)

    def test_returns_fallback_when_deadline_has_expired(self):
        state = make_state(pos=(4, 4))
        legal = state.board.legal_moves()
        fallback = move(legal[-1])

        action = evaluate_action(
            state,
            {},
            legal,
            fallback,
            perf_counter() - 0.01,
        )

        self.assertEqual(action, fallback)

    def test_does_not_chase_pickup_into_immediate_dead_end(self):
        blocked = {
            (3, 3), (3, 4), (3, 5), (4, 5),
            (5, 3), (5, 4), (5, 5),
        }
        state = make_state(
            pos=(4, 3),
            obstacles=blocked,
            pickup=True,
        )

        action = self.evaluate(state)

        self.assertNotEqual(action.dir, "E")

    def test_does_not_place_bomb_on_distant_untrapped_opponent(self):
        state = make_state(pos=(4, 4), opp=(0, 0), has_bomb=True)

        action = self.evaluate(state)

        self.assertEqual(action.kind, "MOVE")

    def test_open_board_gives_opponent_an_escape_route(self):
        state = make_state(pos=(4, 4), opp=(4, 6), has_bomb=True)

        can_escape, reachable = _opponent_escape_analysis(
            state.board,
            state.opp,
            2,
            perf_counter() + 0.5,
        )

        self.assertTrue(can_escape)
        self.assertTrue(reachable[1])
        self.assertTrue(reachable[2])

    def test_avoids_active_bomb_square(self):
        state = make_state(
            pos=(4, 4),
            placed=PlacedBomb(pos=(4, 5), pt=2, cd=3),
        )

        action = self.evaluate(state)

        self.assertNotEqual(action.dir, "E")

    def test_collision_scores_forced_win_loss_and_draw(self):
        pos = (4, 4)
        opp = (4, 6)
        contested = (4, 5)

        def score_for(passable):
            obstacles = {
                (row, col)
                for row in range(9)
                for col in range(9)
                if (row, col) not in passable
            }
            state = make_state(pos=pos, opp=opp, obstacles=obstacles)
            return _collision_action_score(
                state,
                contested,
                perf_counter() + 0.5,
            )

        self.assertEqual(score_for({pos, opp, contested, (3, 4)}), float("inf"))
        self.assertEqual(score_for({pos, opp, contested, (3, 6)}), float("-inf"))
        self.assertEqual(score_for({pos, opp, contested}), 0.0)

    def test_selects_forced_win_from_opponent_collision(self):
        pos = (4, 4)
        opp = (4, 6)
        contested = (4, 5)
        passable = {pos, opp, contested, (3, 4)}
        obstacles = {
            (row, col)
            for row in range(9)
            for col in range(9)
            if (row, col) not in passable
        }
        state = make_state(pos=pos, opp=opp, obstacles=obstacles)

        action = self.evaluate(state)

        self.assertEqual(action.dir, "E")


if __name__ == "__main__":
    unittest.main()
