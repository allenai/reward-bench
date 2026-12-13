# Copyright 2023 AllenAI. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import math
import unittest

from datasets import Dataset

from rewardbench.utils import process_single_model


def _ties_dataset(rows):
    return Dataset.from_dict(
        {
            "id": [r[0] for r in rows],
            "scores": [r[1] for r in rows],
            "num_correct": [r[2] for r in rows],
        }
    )


class TiesScoreTest(unittest.TestCase):
    def test_margin_term_skips_prompts_with_equal_correct_scores(self):
        # Prompt 0: both correct answers get the same rating (spread 0), so its
        # margin ratio is undefined and it should not enter the tie-break term.
        # Prompt 1: spread 2, worst correct-vs-best-wrong gap min(5, 4) = 4 -> ratio 2.
        dataset = _ties_dataset(
            [
                ("ref:0", [9, 3, 2], 1),
                ("tied:0", [8, 8, 2, 3], 2),
                ("ref:1", [9, 4], 1),
                ("tied:1", [9, 7, 3], 2),
            ]
        )
        _, score = process_single_model(dataset)
        # accuracies and both "preferred" terms are all 1 here
        self.assertAlmostEqual(score, 1.0 + 0.01 * math.tanh(2 - 1), places=12)

    def test_margin_term_is_zero_when_no_prompt_has_a_spread(self):
        dataset = _ties_dataset(
            [
                ("ref:0", [9, 3], 1),
                ("tied:0", [8, 8, 2], 2),
                ("ref:1", [7, 1], 1),
                ("tied:1", [6, 6, 6, 1], 3),
            ]
        )
        _, score = process_single_model(dataset)
        self.assertAlmostEqual(score, 1.0, places=12)


if __name__ == "__main__":
    unittest.main()
