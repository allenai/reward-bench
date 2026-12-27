from types import SimpleNamespace

import pytest
import torch

from rewardbench import DPODataCollatorWithPadding, DPOInference


def test_dpo_collator_pads_prompt_left_and_completions_right():
    features = [
        {
            "prompt_input_ids": [1, 2, 3],
            "prompt_attention_mask": [1, 1, 1],
            "chosen_input_ids": [1, 2, 3, 4],
            "chosen_attention_mask": [1, 1, 1, 1],
            "chosen_labels": [-100, -100, -100, 4],
            "prompt": "a",
        },
        {
            "prompt_input_ids": [5],
            "prompt_attention_mask": [1],
            "chosen_input_ids": [5, 6],
            "chosen_attention_mask": [1, 1],
            "chosen_labels": [-100, 6],
            "prompt": "b",
        },
    ]
    batch = DPODataCollatorWithPadding(pad_token_id=0, label_pad_token_id=-100)(features)

    assert torch.equal(batch["prompt_input_ids"], torch.tensor([[1, 2, 3], [0, 0, 5]]))
    assert torch.equal(batch["prompt_attention_mask"], torch.tensor([[1, 1, 1], [0, 0, 1]]))
    assert torch.equal(batch["chosen_input_ids"], torch.tensor([[1, 2, 3, 4], [5, 6, 0, 0]]))
    assert torch.equal(batch["chosen_attention_mask"], torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]]))
    assert torch.equal(batch["chosen_labels"], torch.tensor([[-100, -100, -100, 4], [-100, 6, -100, -100]]))
    assert batch["prompt"] == ["a", "b"]


@pytest.fixture
def char_dpo():
    class CharTokenizer:
        bos_token_id, eos_token_id, pad_token_id = 1, 2, 0

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": list(map(ord, text)), "attention_mask": [1] * len(text)}

    model = torch.nn.Identity()
    model.config = SimpleNamespace(is_encoder_decoder=False)
    return DPOInference(model, None, CharTokenizer(), accelerator=None)


def test_dpo_tokenize_row_keeps_prompt_text_quoted_in_answers(char_dpo):
    dpo = char_dpo
    prompt = "Repeat me."
    answers = {"chosen": prompt, "rejected": "I will not say Repeat me."}
    row = dpo.tokenize_row({"prompt": prompt, **{f"text_{key}": prompt + text for key, text in answers.items()}})

    for key, answer in answers.items():
        assert row[f"{key}_input_ids"] == [1, *map(ord, prompt + answer), 2]
        assert row[f"{key}_labels"] == [-100] * (1 + len(prompt)) + [*map(ord, answer), 2]


@pytest.mark.parametrize("long_key", ["chosen", "rejected"])
def test_dpo_uses_remaining_space_for_each_response(char_dpo, long_key):
    char_dpo.max_length = 10
    char_dpo.max_prompt_length = 6
    short_key = "rejected" if long_key == "chosen" else "chosen"
    feature = {"prompt": "Q", f"text_{long_key}": "Qabcdefghijk", f"text_{short_key}": "Q12345"}

    row = char_dpo.tokenize_row(feature)

    # BOS and the question leave eight positions. The shorter answer fits with EOS.
    for key, answer in [(long_key, list(map(ord, "abcdefgh"))), (short_key, [*map(ord, "12345"), 2])]:
        assert row[f"{key}_input_ids"] == [1, ord("Q"), *answer]
        assert row[f"{key}_attention_mask"] == [1] * (2 + len(answer))
        assert row[f"{key}_labels"] == [-100, -100, *answer]


def test_dpo_keeps_prompt_truncation_for_long_prompts(char_dpo):
    char_dpo.max_length = 10
    char_dpo.max_prompt_length = 6
    row = char_dpo.tokenize_row({"prompt": "Question", "text_chosen": "Questionabcde", "text_rejected": "Questionx"})
    assert row["chosen_input_ids"] == list(map(ord, "estionabcd"))
    assert row["chosen_labels"] == [-100] * 6 + list(map(ord, "abcd"))
    assert row["rejected_labels"] == [-100] * 6 + [ord("x"), 2]
