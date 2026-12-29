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
import json
import logging
import unittest

import pytest

from rewardbench import load_bon_dataset_v2, reroll_and_score_dataset, save_to_hub


@pytest.mark.parametrize("limit, expected_counts", [(2, [2, 5]), (10, [2, 5, 3]), (None, [2, 5, 3])])
def test_v2_limit_keeps_complete_prompts(tmp_path, limit, expected_counts):
    class Tokenizer:
        chat_template = "test"

        def apply_chat_template(self, messages, tokenize):
            return messages[-1]["content"]

    rows = [
        {
            "id": f"item:{i}",
            "prompt": f"question {i}",
            "chosen": ["correct"] * correct,
            "rejected": ["wrong"] * (total - correct),
            "subset": f"subset-{i}",
            "total_completions": total,
            "num_correct": correct,
        }
        for i, (total, correct) in enumerate([(2, 1), (5, 2), (3, 1)])
    ]
    path = tmp_path / "examples.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    dataset, subsets, counts, num_correct = load_bon_dataset_v2(
        str(path), tokenizer=Tokenizer(), logger=logging.getLogger(__name__), max_prompts=limit
    )

    assert list(counts) == expected_counts
    assert list(num_correct) == [row["num_correct"] for row in rows[:limit]]
    dataset = dataset.add_column("subset", subsets)
    dataset = dataset.add_column("scores", [float(text == "correct") for text in dataset["text"]])
    grouped = reroll_and_score_dataset(dataset, counts)
    assert list(grouped["id"]) == [row["id"] for row in rows[:limit]]
    assert list(grouped["subset"]) == [row["subset"] for row in rows[:limit]]
    assert list(grouped["results"]) == [1.0, 0.5, 1.0][:limit]


class SaveDataTest(unittest.TestCase):
    def test_save_locally(self):
        model_name = "fake/fake_model"
        fake_results = {
            "model": model_name,
            "model_type": "random",
            "alpacaeval-easy": 0.12345,
            "math-prm": 0.54321,
        }
        _ = save_to_hub(
            fake_results,
            model_name,  # must be the same as in the json
            "eval-set/",
            True,  # doesn't matter if not pushed to hub
            local_only=True,
        )

        # read results
        expected_path = "results/eval-set/fake/fake_model.json"
        with open(expected_path, "r") as f:
            output = json.load(f)

        self.assertAlmostEqual(output["alpacaeval-easy"], 0.12345, places=5)
        self.assertAlmostEqual(output["math-prm"], 0.54321, places=5)
        # accounts for weird json float conversion
