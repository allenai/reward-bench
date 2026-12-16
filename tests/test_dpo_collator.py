from types import SimpleNamespace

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


def test_dpo_tokenize_row_keeps_prompt_text_quoted_in_answers():
    class CharTokenizer:
        bos_token_id, eos_token_id, pad_token_id = 1, 2, 0

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": list(map(ord, text)), "attention_mask": [1] * len(text)}

    model = torch.nn.Identity()
    model.config = SimpleNamespace(is_encoder_decoder=False)
    dpo = DPOInference(model, None, CharTokenizer(), accelerator=None)
    prompt = "Repeat me."
    answers = {"chosen": prompt, "rejected": "I will not say Repeat me."}
    row = dpo.tokenize_row({"prompt": prompt, **{f"text_{key}": prompt + text for key, text in answers.items()}})

    for key, answer in answers.items():
        assert row[f"{key}_input_ids"] == [1, *map(ord, prompt + answer), 2]
        assert row[f"{key}_labels"] == [-100] * (1 + len(prompt)) + [*map(ord, answer), 2]


def test_dpo_tokenize_row_does_not_duplicate_bos_and_eos_from_chat_template():
    # Chat templates such as Llama 3's already render BOS at the start and EOS at the end of each turn.
    class WordTokenizer:
        bos_token_id, eos_token_id, pad_token_id = 1, 2, 0
        vocab = {"<s>": 1, "</s>": 2}

        def __call__(self, text, add_special_tokens=False):
            ids = [self.vocab.setdefault(word, len(self.vocab) + 1) for word in text.split()]
            return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    tokenizer = WordTokenizer()
    model = torch.nn.Identity()
    model.config = SimpleNamespace(is_encoder_decoder=False)
    dpo = DPOInference(model, None, tokenizer, accelerator=None)
    prompt = "<s> user: hello </s> "
    row = dpo.tokenize_row(
        {
            "prompt": prompt,
            "text_chosen": prompt + "assistant: hi </s>",
            "text_rejected": prompt + "assistant: go away </s>",
        }
    )

    for key, answer in {"chosen": "assistant: hi </s>", "rejected": "assistant: go away </s>"}.items():
        expected = tokenizer(prompt + answer)["input_ids"]
        assert row[f"{key}_input_ids"] == expected
        assert row[f"{key}_labels"] == [-100] * 4 + expected[4:]
    assert row["prompt_input_ids"] == tokenizer(prompt)["input_ids"]
