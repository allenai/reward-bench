"""Judge errors in scripts/run_generative.py are counted, saved, and can be left out of the score.

Runs the API path of the runner without model weights, API calls, or downloads.
"""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from datasets import Dataset


def _pair(prompt, chosen, rejected):
    user = {"role": "user", "content": prompt}
    return [user, {"role": "assistant", "content": chosen}], [user, {"role": "assistant", "content": rejected}]


def _judge(prompt, answer_a, answer_b, model, multi_turn=False, model_modifier=None):
    # The judge has no verdict on the "broken" prompts; otherwise it picks the good answer.
    if prompt == "broken":
        return "error", None, None
    return ("A" if answer_a[1]["content"] == "good" else "B"), None, None


def _run(monkeypatch, extra_args):
    pairs = [_pair("q1", "good", "bad"), _pair("q2", "good", "bad"), _pair("broken", "good", "bad")] + [
        _pair("broken", "good", "bad")
    ]
    dataset = Dataset.from_dict(
        {
            "text_chosen": [c for c, _ in pairs],
            "text_rejected": [r for _, r in pairs],
            "id": ["0", "1", "2", "3"],
        }
    )
    subsets = ["alpacaeval-easy"] * 4
    saved = {}

    def save_to_hub(payload, model, target_path, *args, **kwargs):
        saved[target_path] = json.loads(json.dumps(payload))

    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setitem(sys.modules, "fastchat", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "fastchat.conversation", SimpleNamespace(get_conv_template=Mock()))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=Mock()))
    monkeypatch.setitem(
        sys.modules,
        "rewardbench",
        SimpleNamespace(load_eval_dataset=lambda **kwargs: (dataset, subsets), save_to_hub=save_to_hub),
    )
    monkeypatch.setitem(sys.modules, "rewardbench.constants", SimpleNamespace(EXAMPLE_COUNTS={}, SUBSET_MAPPING={}))
    monkeypatch.setitem(
        sys.modules,
        "rewardbench.generative",
        SimpleNamespace(
            ANTHROPIC_MODEL_LIST=[],
            API_MODEL_LIST=["test-model"],
            GEMINI_MODEL_LIST=[],
            OPENAI_MODEL_LIST=[],
            format_judge_answers=Mock(),
            process_judgement=Mock(),
            run_judge_pair=_judge,
            run_judge_ratings=Mock(),
        ),
    )
    monkeypatch.setitem(sys.modules, "rewardbench.utils", SimpleNamespace(calculate_scores_per_section=Mock()))
    path = Path(__file__).parents[1] / "scripts" / "run_generative.py"
    spec = importlib.util.spec_from_file_location("judge_error_runner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    argv = [str(path), "--model", "test-model", "--do_not_save", "--disable_beaker_save", "--num_threads", "1"]
    monkeypatch.setattr(sys, "argv", argv + extra_args)
    module.main()
    return saved


@pytest.mark.parametrize("handling, expected", [("tie", 0.75), ("exclude", 1.0)])
def test_judge_errors_are_counted_saved_and_optionally_excluded(monkeypatch, handling, expected):
    saved = _run(monkeypatch, ["--judge_error_score", handling])

    results = saved["eval-set/"]
    # Two of the four judge replies had no verdict: reported, whichever way they are scored.
    assert results["judge_errors"] == {"alpacaeval-easy": 2}
    assert results["judge_error_score"] == handling
    # "tie" keeps the published protocol (an error is half a win); "exclude" scores only the judged pairs.
    assert results["alpacaeval-easy"] == expected

    scores = saved["eval-set-scores/"]
    assert scores["judge_error"] == [False, False, True, True]
    assert scores["judge_error_score"] == handling


def test_default_keeps_published_protocol(monkeypatch):
    saved = _run(monkeypatch, [])
    assert saved["eval-set/"]["alpacaeval-easy"] == 0.75
    assert saved["eval-set/"]["judge_errors"] == {"alpacaeval-easy": 2}
