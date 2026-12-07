import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from client.board import BoardState
from client.types import EndInfo, StartInfo, TurnState, move
from training_data import append_episode, new_episode_context, record_turn


class TrainingDataTests(unittest.TestCase):
    def test_writes_observation_action_and_terminal_reward_without_secrets(self):
        start = StartInfo(
            match_id="match-1",
            resume_token="sensitive-resume-token",
            you="A",
            size=9,
            pos=(4, 3),
            opp_start=(4, 5),
            obstacles=[(1, 1)],
            turn_timeout_ms=3000,
            max_strikes=3,
            raw={"token": "sensitive-raw-token"},
        )
        board = BoardState(
            size=9,
            pos=(4, 3),
            opp=(4, 5),
            obstacles={(1, 1)},
            trails={(3, 3)},
        )
        board.mark_vision((4, 3))
        state = TurnState(
            t=7,
            pos=(4, 3),
            opp=(4, 5),
            trails=[(3, 3)],
            pickup=False,
            has_bomb=False,
            placed=None,
            strikes=0,
            deadline_ms=2500,
            board=board,
            raw={"resumeToken": "sensitive-turn-token"},
        )
        match_state = {
            "match_id": start.match_id,
            "you": start.you,
            "opp_last_seen": start.opp_start,
            "opp_last_seen_turn": 0,
            "tracked_bomb_pos": None,
            "_training_episode": new_episode_context(start),
        }

        record_turn(match_state, state, ["N", "E"], move("N"))
        with tempfile.TemporaryDirectory() as temp_dir:
            log_path = Path(temp_dir) / "episodes.jsonl"
            with patch("training_data.EPISODE_LOG_PATH", log_path):
                append_episode(
                    match_state,
                    EndInfo(winner="A", reason="NO_MOVES", t=19, you="A"),
                )

            episode = json.loads(log_path.read_text(encoding="utf-8").strip())

        self.assertEqual(episode["result"]["terminal_reward"], 1.0)
        self.assertEqual(episode["turns"][0]["reward"], 1.0)
        self.assertTrue(episode["turns"][0]["done"])
        self.assertEqual(episode["turns"][0]["observation"]["opp"], [4, 5])
        self.assertEqual(episode["turns"][0]["action"]["direction"], "N")
        self.assertNotIn("sensitive", json.dumps(episode))

    def test_loss_and_draw_rewards_are_distinct(self):
        start = StartInfo(
            match_id="match-2",
            resume_token="resume",
            you="A",
            size=9,
            pos=(4, 3),
            opp_start=(4, 5),
            obstacles=[],
            turn_timeout_ms=3000,
            max_strikes=3,
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            log_path = Path(temp_dir) / "episodes.jsonl"
            with patch("training_data.EPISODE_LOG_PATH", log_path):
                for winner in ("B", None):
                    match_state = {
                        "match_id": start.match_id,
                        "you": start.you,
                        "_training_episode": new_episode_context(start),
                    }
                    append_episode(
                        match_state,
                        EndInfo(winner=winner, reason="test", t=0, you="A"),
                    )

            episodes = [
                json.loads(line)
                for line in log_path.read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual(
            [episode["result"]["terminal_reward"] for episode in episodes],
            [-1.0, 0.0],
        )


if __name__ == "__main__":
    unittest.main()
