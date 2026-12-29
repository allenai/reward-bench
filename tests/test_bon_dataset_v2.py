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

from rewardbench import load_bon_dataset_v2, reroll_and_score_dataset


def test_load_bon_dataset_v2_without_logger(tmp_path):
    class Tokenizer:
        chat_template = "test"

        def apply_chat_template(self, messages, tokenize):
            return messages[-1]["content"]

    row = {
        "id": "test:1",
        "subset": "math",
        "prompt": "2 + 2?",
        "chosen": ["4"],
        "rejected": ["5", "3"],
        "num_correct": 1,
        "total_completions": 3,
    }
    path = tmp_path / "candidates.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")

    data, subsets, counts, num_correct = load_bon_dataset_v2(str(path), tokenizer=Tokenizer())

    assert list(data["text"]) == ["4", "5", "3"]
    assert list(subsets) == ["math"] * 3
    assert list(counts) == [3]
    assert list(num_correct) == [1]
    scored = reroll_and_score_dataset(data.add_column("scores", [1.0, 0.0, 0.0]), counts)
    assert list(scored["results"]) == [1.0]
