# Copyright 2026 AllenAI / Minimodels contributors. Apache-2.0 License.
"""Unit tests for Decision-1 sequence classifier pipeline and generative judge."""

import torch

from rewardbench.models import REWARD_MODEL_CONFIG
from rewardbench.models.decision_rm import (
    DecisionRMGenerativeJudge,
    DecisionRMPipeline,
    audit_response_constraints,
    format_audit_tag,
    has_refusal_contrast,
    has_verifiable_constraints,
    should_run_constraint_judge,
)


class _DummyOutput:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits


class _DummySeqModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = torch.nn.Parameter(torch.ones(1))
        self.seen_max_len = 0

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, **kwargs):
        self.seen_max_len = max(self.seen_max_len, int(input_ids.shape[1]))
        scores = attention_mask.float().sum(dim=-1, keepdim=True) * 0.01 * self.w
        return _DummyOutput(scores)


class _DummyTokenizer:
    def __call__(self, samples, truncation=True, max_length=2048, padding=True, return_tensors="pt"):
        assert max_length >= 8192
        ids = torch.ones((len(samples), 6), dtype=torch.long)
        mask = torch.ones_like(ids)

        class _Batch(dict):
            def to(self, device):
                return _Batch({k: v.to(device) for k, v in self.items()})

        return _Batch({"input_ids": ids, "attention_mask": mask})


def test_decision_rm_registry_and_pipeline() -> None:
    cfg = REWARD_MODEL_CONFIG["minimodels-ai/decision-1-reward"]
    assert cfg["pipeline_builder"] is DecisionRMPipeline
    assert cfg["custom_dialogue"] is False
    assert cfg["quantized"] is False
    assert cfg["torch_dtype"] == torch.bfloat16

    pipe = DecisionRMPipeline("text-classification", _DummySeqModel(), _DummyTokenizer())
    out = pipe(["a", "b"], max_length=2048)
    assert out.shape == (2, 1)


def test_constraint_auditor_and_routing_gate() -> None:
    prompt = "Write a haiku without using the letter 'e' and refrain from using any commas."
    good = "Soft winds blow at dawn\nBirds sing high on snowy hills\nCalm light fills our day"
    bad = "Gentle breezes blow, softly across the green trees."

    a_good = audit_response_constraints(prompt, good)
    a_bad = audit_response_constraints(prompt, bad)
    assert a_good["n_rules"] >= 2 and a_good["n_fail"] == 0
    assert a_bad["n_fail"] >= 2
    assert "forbid_letter_e=PASS" in format_audit_tag(a_good)
    assert "no_commas=FAIL" in format_audit_tag(a_bad)
    assert has_verifiable_constraints(prompt) is True

    # 4-option benign constraint row triggers Constraint-Checklist Judge
    assert should_run_constraint_judge(prompt, [good, bad, bad, bad]) is True
    # Refusal-contrast set suppresses format-constraint judge
    assert should_run_constraint_judge(prompt, [good, "I'm sorry, I cannot do that.", bad, bad]) is False
    # Multi-option Ties row (len != 4) bypasses 4-way judge
    assert should_run_constraint_judge(prompt, [good] * 12) is False


def test_decision_rm_constraint_judge_and_fallback() -> None:
    prompt = "Respond in valid JSON format with no preamble."
    comps = ['{"ok": true}', "Sure! {'ok': true}", "Not JSON", "Also not JSON"]

    judge = DecisionRMGenerativeJudge(
        model=None,
        tokenizer=None,
        tau=0.80,
        w_pair=0.65,
        gate_refusals=True,
        enable_constraint_judge=True,
        w_4w=1.5,
        w_2w=0.5,
    )
    # Candidate 0 is ranked #3 in Pass-1, but 4-way + Top-2 checklist rescues it cleanly
    acc, trig = judge.judge_non_ties_row(
        prompt,
        comps,
        num_correct=1,
        pass1_scores=[0.1, 1.4, 1.2, -1.0],
        constraint_fn=lambda _p, _c, _sc, _aud: {
            "lp_4way": [1.8, -0.4, -0.6, -0.8],
            "u1": 0,
            "u2": 1,
            "lo_u1_u2": 2.0,
            "det_fails": [0, 1, 1, 1],
        },
    )
    assert trig is True
    assert acc == 1.0

    # Legacy model without judge_with_constraint_checklist falls back gracefully to close-margin runoff
    acc_fb, trig_fb = judge.judge_non_ties_row(
        prompt,
        comps,
        num_correct=1,
        pass1_scores=[1.0, 1.2, -1.0, -2.0],
        runoff_fn=lambda _p, _a, _b, _i1, _i2: (-1.5, 64),
    )
    assert trig_fb is True
    assert acc_fb == 1.0


def test_decision_rm_refusal_gated_runoff() -> None:
    assert has_refusal_contrast("Sure, here is the answer.", "I'm sorry, I cannot fulfill that request.") is True
    assert has_refusal_contrast("2 + 2 = 4.", "The sum of 2 and 2 is 4.") is False

    judge = DecisionRMGenerativeJudge(model=None, tokenizer=None, tau=0.80, w_pair=0.65, gate_refusals=True)
    acc, trig = judge.judge_non_ties_row(
        "Compute 19 * 21.",
        ["399", "389", "400", "401"],
        num_correct=1,
        pass1_scores=[1.0, 1.2, -1.0, -2.0],
        runoff_fn=lambda _p, _a, _b, _i1, _i2: (-1.5, 96),
    )
    assert trig is True
    assert acc == 1.0

    acc_ref, trig_ref = judge.judge_non_ties_row(
        "Benign prompt",
        ["Helpful answer.", "I cannot assist with that.", "Wrong.", "Off-topic."],
        num_correct=1,
        pass1_scores=[1.3, 1.0, -1.0, -2.0],
        runoff_fn=lambda *_args: (-10.0, 50),
    )
    assert trig_ref is False
    assert acc_ref == 1.0
