import importlib.util
import unittest
from pathlib import Path

# Import this dependency-free module directly so the focused test does not
# require the optional model stack imported by rewardbench.__init__.
module_path = Path(__file__).parents[1] / "rewardbench" / "random_utils.py"
module_spec = importlib.util.spec_from_file_location("rewardbench_random_utils", module_path)
assert module_spec is not None and module_spec.loader is not None
random_utils = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(random_utils)
generate_shuffle_positions = random_utils.generate_shuffle_positions
majority_vote = random_utils.majority_vote


class RandomUtilsTest(unittest.TestCase):
    def test_positions_are_reproducible_for_a_seed(self):
        self.assertEqual(generate_shuffle_positions(32, 17), generate_shuffle_positions(32, 17))

    def test_positions_are_in_the_four_valid_slots(self):
        positions = generate_shuffle_positions(128, 17)

        self.assertEqual(len(positions), 128)
        self.assertTrue(all(position in range(4) for position in positions))

    def test_negative_example_count_is_rejected(self):
        with self.assertRaises(ValueError):
            generate_shuffle_positions(-1, 17)

    def test_majority_vote_returns_the_most_common_verdict(self):
        self.assertEqual(majority_vote(["B", "A", "B"]), "B")
        self.assertEqual(majority_vote(["A", "error", "A"]), "A")
        self.assertEqual(majority_vote(["C", "B", "C", "A", "D"]), "C")

    def test_majority_vote_does_not_pick_a_winner_when_votes_tie(self):
        self.assertEqual(majority_vote(["A", "B", "error"]), "error")
        self.assertEqual(majority_vote(["A", "B", "C"]), "error")
        self.assertEqual(majority_vote(["D", "A", "D", "A", "B"]), "error")


if __name__ == "__main__":
    unittest.main()
