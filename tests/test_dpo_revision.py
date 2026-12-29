import json
from types import SimpleNamespace

import pytest
import torch
from datasets import Dataset

from rewardbench import rewardbench as cli


class CharTokenizer:
    chat_template = None
    bos_token = eos_token = "</s>"
    bos_token_id, eos_token_id, pad_token_id = 1, 2, 0

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(map(ord, text)), "attention_mask": [1] * len(text)}


class ToyModel(torch.nn.Module):
    """Predicts the same favorite character at every position."""

    def __init__(self, favorite):
        super().__init__()
        self.config = SimpleNamespace(is_encoder_decoder=False)
        self.favorite = ord(favorite)

    def forward(self, input_ids, attention_mask):
        logits = torch.zeros(*input_ids.shape, 128)
        logits[..., self.favorite] = 5.0
        return SimpleNamespace(logits=logits)


@pytest.mark.parametrize("revision, accuracy", [(None, 0.0), ("step-100", 1.0)])
def test_dpo_scores_the_requested_revision(monkeypatch, tmp_path, revision, accuracy):
    def build_model(name, revision=None, **kwargs):
        if name == "base":
            assert revision is None  # --revision belongs to --model only
            return ToyModel("q")
        return ToyModel("y" if revision == "step-100" else "n")

    prefs = Dataset.from_dict({"prompt": ["q"], "text_chosen": ["qy"], "text_rejected": ["qn"]})
    monkeypatch.setitem(cli.DPO_MODEL_CONFIG, "default", {"model_builder": build_model})
    monkeypatch.setattr(cli, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda *a, **k: CharTokenizer()))
    monkeypatch.setattr(cli, "load_and_process_dataset", lambda *a, **k: prefs)

    cli.rewardbench(
        cli.Args(dataset="prefs", model="policy", ref_model="base", revision=revision, output_dir=f"{tmp_path}/")
    )

    assert json.loads((tmp_path / "policy.json").read_text())["accuracy"] == accuracy
