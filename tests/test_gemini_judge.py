import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import patch


def _load_generative_v2():
    module_path = Path(__file__).parents[1] / "rewardbench" / "generative_v2.py"
    spec = importlib.util.spec_from_file_location("rewardbench_generative_v2_gemini", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fake_google_genai(text, calls):
    """A `google.genai` module like google-genai: `response.text` is None (no exception) when there is no text."""
    genai = types.ModuleType("google.genai")
    genai_types = types.ModuleType("google.genai.types")
    genai_types.GenerateContentConfig = lambda **kwargs: kwargs
    genai_types.SafetySetting = lambda **kwargs: kwargs

    class Models:
        def generate_content(self, **kwargs):
            calls.append(kwargs)
            return types.SimpleNamespace(text=text, prompt_feedback=None)

    class Client:
        def __init__(self, api_key=None):
            self.models = Models()

    genai.Client = Client
    genai.types = genai_types
    google = types.ModuleType("google")
    google.genai = genai
    return {"google": google, "google.genai": genai, "google.genai.types": genai_types}


def _judge(generative_v2):
    answers = [[{"role": "user", "content": "q"}, {"role": "assistant", "content": a}] for a in "abcd"]
    return generative_v2.run_judge_four("q", *answers, "gemini-2.5-flash-preview-04-17", model_modifier="gemini")


def test_gemini_judge_without_text_counts_as_error():
    calls = []
    generative_v2 = _load_generative_v2()

    with patch.dict(sys.modules, _fake_google_genai(None, calls)):
        winner, _, judgment = _judge(generative_v2)

    assert winner == "error"
    assert judgment == "error"
    assert len(calls) == 1


def test_gemini_judge_reads_the_verdict():
    generative_v2 = _load_generative_v2()

    with patch.dict(sys.modules, _fake_google_genai("The best answer is [[C]]", [])):
        winner, _, _ = _judge(generative_v2)

    assert winner == "C"
