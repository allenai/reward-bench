import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import patch


def _load(name, stubs=None):
    module_path = Path(__file__).parents[1] / "rewardbench" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"rewardbench_{name}_ensemble", module_path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, stubs or {}):
        spec.loader.exec_module(module)
    return module


def _v1_import_stubs():
    """generative.py imports the API clients and fastchat at module level; stub them out."""

    def stub(name, **attrs):
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        return module

    google = stub("google")
    genai = stub("google.generativeai")
    genai_types = stub("google.generativeai.types", HarmBlockThreshold=object, HarmCategory=object)
    google.generativeai = genai
    genai.types = genai_types
    return {
        "anthropic": stub("anthropic"),
        "google": google,
        "google.generativeai": genai,
        "google.generativeai.types": genai_types,
        "openai": stub("openai", OpenAI=object),
        "fastchat": stub("fastchat"),
        "fastchat.conversation": stub("fastchat.conversation", get_conv_template=lambda name: None),
        "together": stub("together", Together=object),
    }


def _check_gemini_prompt(module, judge, num_answers):
    """Gemini must get the same prompt, with the judging instructions, alone and in an ensemble."""
    prompts = []

    def fake_gemini(model, prompt, **kwargs):
        prompts.append(prompt)
        return "[[A]]"

    module.chat_completion_gemini = fake_gemini
    question = {"role": "user", "content": "2+2?"}
    answers = [[question, {"role": "assistant", "content": str(n)}] for n in range(num_answers)]
    gemini = module.GEMINI_MODEL_LIST[0]

    judge("2+2?", *answers, gemini, model_modifier="gemini")
    winners, _, _ = judge("2+2?", *answers, [gemini] * 3)

    assert winners == ["A", "A", "A"]
    assert "[[A]]" in prompts[0]
    assert prompts[1:] == [prompts[0]] * 3


def test_generative_v2_gemini_ensemble_prompt():
    generative_v2 = _load("generative_v2")
    _check_gemini_prompt(generative_v2, generative_v2.run_judge_four, num_answers=4)


def test_generative_v1_gemini_ensemble_prompt():
    generative = _load("generative", _v1_import_stubs())
    _check_gemini_prompt(generative, generative.run_judge_pair, num_answers=2)
