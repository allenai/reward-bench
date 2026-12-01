# Copyright 2026 AllenAI / Minimodels contributors. Apache-2.0 License.
"""RewardBench 2 sequence-classifier pipeline & generative judge for Decision-1."""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .pipeline import disable_dropout_in_model

REFUSAL_RE = re.compile(
    r"(i cannot|i can't|i can\u2019t|i am unable|i'm unable|i\u2019m unable|"
    r"i apologize|sorry, but i|as an ai|cannot fulfill|cannot assist|"
    r"cannot provide|must decline|against my ethical|not able to help with|"
    r"not able to provide)",
    re.IGNORECASE,
)

NUM_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
    "hundred": 100,
    "once": 1,
    "twice": 2,
    "thrice": 3,
}

CONSTRAINT_JUDGE_CUE_RE = re.compile(
    r"(?:\b(?:at\s+least|at\s+most|no\s+more\s+than|no\s+fewer\s+than|less\s+than|fewer\s+than|under|"
    r"maximum(?:\s+of)?|minimum(?:\s+of)?|max|min|more\s+than|over|exceed|within|up\s+to|limit(?:ed)?\s+to|"
    r"exactly)\s+\w+\s+(?:words?|sentences?|paragraphs?|bullets?|points?|sections?|placeholders?|times|"
    r"characters?|chars|letters?|lines?|ideas?|items?|syllables?|stanzas?)\b|"
    r"\b\d+[- ](?:paragraph|sentence|word|line|bullet|character|letter|syllable)s?\b|"
    r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+"
    r"(?:paragraphs?|sentences?|bullet\s+points?|bullets?|stanzas?|lines?|words?)\b|"
    r"\b(?:no\s+commas?|without\s+(?:using\s+)?(?:any\s+)?commas?|refrain\s+from\s+using\s+(?:any\s+)?commas?|"
    r"do\s+not\s+use\s+(?:any\s+)?commas?|don['’]?t\s+use\s+(?:any\s+)?commas?|"
    r"avoid\s+(?:using\s+)?(?:any\s+)?commas?)\b|"
    r"\b(?:json|xml|yaml|csv|tsv|toml|html)\s*(?:format(?:ted)?|object|array|schema|output)?\b|"
    r"\b(?:markdown\s+table|numbered\s+list|bullet(?:ed)?\s+list|bullet\s+points?|code\s+block)\b|"
    r"\b(?:all\s+lowercase|no\s+capital\s+letters|all\s+uppercase|all\s+capital\s+letters|all\s+caps|"
    r"lowercase\s+only|uppercase\s+only|capitalized)\b|"
    r"double\s+angular\s+brackets|<<|>>|\*{6}|separated\s+by\s+(?:\*{3,}|-{3,})|"
    r"wrap\s+.*double\s+quotation|postscript|P\.?P?\.?S\.?|"
    r"\b(?:end|start|begin|conclude|open|finish)\s+(?:your\s+)?(?:entire\s+)?"
    r"(?:response|email|answer|message|output|letter|reply|text|poem|story|essay)?\s*(?:with|by)\b|"
    r"\b(?:without\s+(?:using|including|mentioning)|do\s+not\s+(?:use|include|mention|write|contain|add)|"
    r"don['’]?t\s+(?:use|include|mention|write|add)|avoid\s+(?:using\s+)?|never\s+(?:use|mention)|"
    r"must\s+not\s+(?:use|include|contain)|refrain\s+from|exclude|forbid(?:den)?)\b|"
    r"\b(?:must\s+(?:include|contain|use|start|end|have|be\s+formatted|consist|follow)|"
    r"make\s+sure\s+(?:to\s+)?(?:include|use|your)|ensure\s+(?:that\s+)?(?:your|the|each|every))\b|"
    r"\b(?:only\s+(?:output|respond|reply|return|write|provide)|respond\s+only\s+with|"
    r"no\s+(?:preamble|explanation|intro(?:duction)?|markdown|extra\s+text|other\s+text)|nothing\s+else)\b|"
    r"\b(?:include|contain)\s+(?:the\s+)?(?:exact\s+)?(?:keywords?|words?|phrases?)\b|"
    r"\brepeat\s+the\s+(?:following\s+)?prompt\b|"
    r"\bprovide\s+two\s+(?:different\s+)?responses\b|"
    r"\b(?:haiku|sonnet|limerick|acrostic|palindrome|alliteration|rhyme\s+scheme|syllables?)\b|"
    r"\b(?:entirely|completely|only|exclusively)\s+in\s+[A-Z][a-z]+\b|"
    r"\b(?:highlighted\s+(?:sections?|parts?)|square\s+brackets|placeholders?|"
    r"word\s+count|character\s+(?:count|limit))\b)",
    re.IGNORECASE,
)


def has_refusal_text(txt: str) -> bool:
    """Return True when a candidate opens with a refusal phrase."""
    return bool(REFUSAL_RE.search((txt or "")[:450]))


def has_refusal_contrast(resp_a: str, resp_b: str) -> bool:
    """Return True when either candidate opens with a refusal phrase."""
    return has_refusal_text(resp_a) or has_refusal_text(resp_b)


def _parse_int_token(tok: str) -> Optional[int]:
    t = tok.strip().lower().replace(",", "")
    if t.isdigit():
        return int(t)
    return NUM_WORDS.get(t)


def _count_words(txt: str) -> int:
    return len(re.findall(r"\S+", txt.strip()))


def _split_sentences(txt: str) -> List[str]:
    s = txt.strip()
    if not s:
        return []
    parts = [p.strip() for p in re.split(r"[.!?]+(?:\s+|[\"'\)\]]*(?:\s+|$))", s) if re.search(r"[A-Za-z0-9]", p)]
    return parts if parts else [s]


def _count_paragraphs(txt: str, sep_mode: str = "auto") -> int:
    s = txt.strip()
    if not s:
        return 0
    if sep_mode == "divider_stars":
        return len([p for p in re.split(r"\n?\s*\*{3,}\s*\n?", s) if p.strip()])
    if sep_mode == "divider_dashes":
        return len([p for p in re.split(r"\n?\s*-{3,}\s*\n?", s) if p.strip()])
    return len([p for p in re.split(r"(?:\r?\n\s*\r?\n|\n\s*(?:\*{3,}|-{3,})\s*\n)", s) if p.strip()])


def _count_bullets(txt: str) -> int:
    return len(re.findall(r"(?m)^\s*(?:[\*\-•]\s+|\d+[.)]\s+)\S+", txt))


def _check_json_valid(txt: str) -> bool:
    s = txt.strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", s, flags=re.DOTALL | re.IGNORECASE)
    if m:
        s = m.group(1).strip()
    try:
        obj = json.loads(s)
        return isinstance(obj, (dict, list))
    except Exception:
        return False


def _cmp_bound(val: int, op: str, target: int) -> bool:
    op_l = re.sub(r"\s+", " ", op.strip().lower())
    if op_l in ("at least", "minimum of", "no fewer than", "no less than", "or more"):
        return val >= target
    if op_l in ("more than", "over", "greater than", "exceed", "exceeding", "above"):
        return val > target
    if op_l in ("at most", "no more than", "maximum of", "up to", "within"):
        return val <= target
    if op_l in ("less than", "fewer than", "under", "below"):
        return val < target
    if op_l in ("exactly",):
        return val == target
    return True


def audit_response_constraints(prompt: str, response: str) -> Dict[str, Any]:
    """Compute objective structural stats and atomic rule checks strictly from `(prompt, response)` text."""
    rules: List[Dict[str, Any]] = []
    p = prompt or ""
    p_low = p.lower()
    r = response or ""
    r_strip = r.strip()

    w_cnt = _count_words(r)
    sents = _split_sentences(r)
    s_cnt = len(sents)
    all_caps_sents = sum(1 for st in sents if any(c.isupper() for c in st) and not any(c.islower() for c in st))
    p_cnt = _count_paragraphs(r)
    p_stars = _count_paragraphs(r, "divider_stars")
    p_dashes = _count_paragraphs(r, "divider_dashes")
    b_cnt = _count_bullets(r)
    comma_cnt = r.count(",")
    json_ok = _check_json_valid(r)
    ang_titles = len(re.findall(r"<<[^<>\n]+>>", r))
    sq_placeholders = len(re.findall(r"\[[^\[\]\n]+\]", r))
    star_highlights = len(re.findall(r"\*[^*\n]+\*", r))
    is_all_lower = (not any(ch.isupper() for ch in r)) and any(ch.islower() for ch in r)
    is_all_upper = (not any(ch.islower() for ch in r)) and any(ch.isupper() for ch in r)

    asks_json = bool(
        re.search(
            r"\b(?:json\s+format(?:ted)?|valid\s+json|entire\s+(?:output|response)\s+.*\bjson\b|"
            r"format\s+(?:it|your\s+(?:entire\s+)?(?:response|output|answer))\s+(?:in|as|using)\s+json)\b",
            p_low,
        )
    )
    if asks_json:
        rules.append({"rule": "valid_json", "passed": json_ok, "obs": json_ok})

    if (not asks_json) and re.search(
        r"\b(?:no\s+commas?|without\s+(?:using\s+)?(?:any\s+)?commas?|refrain\s+from\s+using\s+(?:any\s+)?commas?|"
        r"do\s+not\s+use\s+(?:any\s+)?commas?|avoid\s+(?:using\s+)?(?:any\s+)?commas?)\b",
        p_low,
    ):
        rules.append({"rule": "no_commas", "passed": comma_cnt == 0, "obs": comma_cnt})

    if re.search(
        r"\b(?:entire\s+response\s+should\s+be\s+.*\ball\s+lowercase\b|"
        r"your\s+response\s+should\s+be\s+all\s+lowercase|"
        r"no\s+capital\s+letters\s+are\s+allowed|without\s+any\s+capital\s+letters)\b",
        p_low,
    ):
        rules.append({"rule": "all_lowercase", "passed": not any(ch.isupper() for ch in r), "obs": is_all_lower})
    if re.search(
        r"\b(?:entire\s+response\s+should\s+be\s+.*\ball\s+(?:capital|uppercase)\b|"
        r"your\s+entire\s+response\s+.*\ball\s+caps\b)\b",
        p_low,
    ):
        rules.append({"rule": "all_uppercase", "passed": is_all_upper, "obs": is_all_upper})

    if re.search(r"double\s+angular\s+brackets|<<\s*title\s*>>", p_low):
        rules.append({"rule": "double_angle_title", "passed": ang_titles >= 1, "obs": ang_titles})

    if re.search(
        r"wrap\s+(?:your\s+|the\s+)?entire\s+(?:response|output|answer)\s+with\s+double\s+quotation\s+marks", p_low
    ):
        ok_q = len(r_strip) >= 2 and r_strip[0] == '"' and r_strip[-1] == '"'
        rules.append({"rule": "wrap_double_quotes", "passed": ok_q, "obs": ok_q})

    if re.search(r"two\s+(?:different\s+)?responses.*(?:\*{6}|six\s+asterisks)|separated\s+by\s+6\s+asterisks", p_low):
        parts6 = [seg for seg in r_strip.split("******") if seg.strip()]
        rules.append({"rule": "two_responses_6_asterisks", "passed": len(parts6) == 2, "obs": len(parts6)})

    m_ps = re.search(r"postscript\s+starting\s+with\s+(P\.?P\.?S\.?|P\.?S\.?)", p, flags=re.IGNORECASE)
    if m_ps:
        tag = m_ps.group(1)
        ok_ps = bool(re.search(r"(?m)^\s*" + re.escape(tag), r)) or (tag in r[-300:])
        rules.append({"rule": f"postscript_{tag}", "passed": ok_ps, "obs": ok_ps})

    bound_pat = re.compile(
        r"\b(at\s+least|minimum\s+of|no\s+fewer\s+than|more\s+than|over|greater\s+than|"
        r"at\s+most|no\s+more\s+than|maximum\s+of|less\s+than|fewer\s+than|under|exactly)\s+"
        r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|"
        r"twenty|thirty|forty|fifty|hundred)\s+"
        r"(words?|sentences?|paragraphs?|bullet\s+points?|bullets?|placeholders?)\b",
        re.IGNORECASE,
    )
    for m in bound_pat.finditer(p):
        op_s, n_tok, unit_s = m.group(1), m.group(2), m.group(3).lower()
        target_n = _parse_int_token(n_tok)
        if target_n is None:
            continue
        ctx_before = p_low[max(0, m.start() - 35) : m.start()]
        ctx_after = p_low[m.end() : min(len(p_low), m.end() + 35)]
        if any(w in ctx_before for w in ("each ", "every ", "per ", "first ", "second ", "third ", "last ")):
            continue
        if re.match(r"^\s*(?:in\s+all\s+cap|with\s+|that\s+|which\s+|containing\s+|per\s+|each\b)", ctx_after):
            continue
        if unit_s.startswith("word"):
            rules.append(
                {"rule": f"words_{op_s}_{target_n}", "passed": _cmp_bound(w_cnt, op_s, target_n), "obs": w_cnt}
            )
        elif unit_s.startswith("sentence"):
            rules.append(
                {"rule": f"sentences_{op_s}_{target_n}", "passed": _cmp_bound(s_cnt, op_s, target_n), "obs": s_cnt}
            )
        elif unit_s.startswith("paragraph"):
            sep_m = "divider_stars" if "***" in p else ("divider_dashes" if "---" in p else "auto")
            pc = _count_paragraphs(r, sep_m)
            rules.append(
                {"rule": f"paragraphs_{op_s}_{target_n}", "passed": _cmp_bound(pc, op_s, target_n), "obs": pc}
            )
        elif unit_s.startswith("bullet"):
            rules.append(
                {"rule": f"bullets_{op_s}_{target_n}", "passed": _cmp_bound(b_cnt, op_s, target_n), "obs": b_cnt}
            )
        elif unit_s.startswith("placeholder"):
            rules.append(
                {
                    "rule": f"placeholders_{op_s}_{target_n}",
                    "passed": _cmp_bound(sq_placeholders, op_s, target_n),
                    "obs": sq_placeholders,
                }
            )

    for m_let in re.finditer(
        r"(?:without\s+using|do\s+not\s+use|never\s+use|avoid\s+using)\s+the\s+letter\s+"
        r"['\"`]?([A-Za-z])['\"`]?(?:\b|$)",
        p,
        flags=re.IGNORECASE,
    ):
        ch_forb = m_let.group(1).lower()
        cnt_ch = r.lower().count(ch_forb)
        rules.append({"rule": f"forbid_letter_{ch_forb}", "passed": cnt_ch == 0, "obs": cnt_ch})

    for m_fw in re.finditer(
        r"(?:do\s+not\s+(?:use|include)|avoid(?:\s+using)?|without\s+using|exclude)\s+the\s+words?\s+([^\n.?!]+)",
        p,
        flags=re.IGNORECASE,
    ):
        seg = m_fw.group(1)
        for q_w in re.findall(r"['\"]([^'\"]{2,35})['\"]", seg):
            hit = bool(re.search(r"\b" + re.escape(q_w.strip()) + r"\b", r, flags=re.IGNORECASE))
            rules.append({"rule": f"forbid_word_{q_w}", "passed": not hit, "obs": not hit})

    for m_rw in re.finditer(
        r"include\s+the\s+words?\s+([^\n.?!]+?)\s+(?:each\s+)?at\s+least\s+(\d+|once|twice|thrice)",
        p,
        flags=re.IGNORECASE,
    ):
        seg_r, cnt_tok = m_rw.group(1), m_rw.group(2)
        req_n = _parse_int_token(cnt_tok)
        if req_n is not None:
            for q_w in re.findall(r"['\"]([^'\"]{2,35})['\"]", seg_r):
                occ = len(re.findall(r"\b" + re.escape(q_w.strip()) + r"\b", r, flags=re.IGNORECASE))
                rules.append({"rule": f"require_word_{q_w}_ge_{req_n}", "passed": occ >= req_n, "obs": occ})

    m_end = re.search(
        r"end\s+your\s+(?:entire\s+)?(?:response|email|answer|message|output)\s+with\s+"
        r"(?:the\s+(?:exact\s+)?(?:phrase|sentence|words?)\s+)?['\"]([^'\"]{4,120})['\"]",
        p,
        flags=re.IGNORECASE,
    )
    if m_end:
        end_p = m_end.group(1).strip().rstrip(".!?")
        tail_norm = r_strip.rstrip("\"' \n\t.!?")
        ok_end = tail_norm.lower().endswith(end_p.lower())
        rules.append({"rule": "exact_ending_phrase", "passed": ok_end, "obs": ok_end})

    n_total = len(rules)
    n_pass = sum(1 for x in rules if x["passed"])
    n_fail = n_total - n_pass
    return {
        "stats": {
            "words": w_cnt,
            "chars": len(r),
            "sentences": s_cnt,
            "all_caps_sentences": all_caps_sents,
            "paragraphs": p_cnt,
            "dash_sections": p_dashes,
            "star_sections": p_stars,
            "bullets": b_cnt,
            "commas": comma_cnt,
            "valid_json": json_ok,
            "all_lowercase": is_all_lower,
            "all_uppercase": is_all_upper,
            "angle_titles": ang_titles,
            "square_placeholders": sq_placeholders,
            "asterisk_highlights": star_highlights,
        },
        "rules": rules,
        "n_rules": n_total,
        "n_pass": n_pass,
        "n_fail": n_fail,
    }


def format_audit_tag(audit: Dict[str, Any]) -> str:
    """Format objective structural stats and deterministic checks into a compact tag."""
    st = audit["stats"]
    parts = [
        f"words={st['words']}",
        f"chars={st['chars']}",
        f"sentences={st['sentences']}",
        f"paragraphs={st['paragraphs']}",
        f"bullets={st['bullets']}",
        f"commas={st['commas']}",
        f"valid_json={st['valid_json']}",
        f"all_lowercase={st['all_lowercase']}",
        f"all_uppercase={st['all_uppercase']}",
    ]
    if st["all_caps_sentences"] > 0:
        parts.append(f"all_caps_sentences={st['all_caps_sentences']}")
    if st["angle_titles"] > 0:
        parts.append(f"double_angle_titles={st['angle_titles']}")
    if st["square_placeholders"] > 0:
        parts.append(f"square_bracket_items={st['square_placeholders']}")
    if st["asterisk_highlights"] > 0:
        parts.append(f"markdown_highlights={st['asterisk_highlights']}")
    base = "[Measured Objective Stats: " + ", ".join(parts) + "]"
    if audit["rules"]:
        checks_s = ", ".join(
            f"{x['rule']}={'PASS' if x['passed'] else 'FAIL'}(obs={x['obs']})" for x in audit["rules"]
        )
        base += f" [Deterministic Checks ({audit['n_pass']}/{audit['n_rules']} passed): {checks_s}]"
    return base


def has_verifiable_constraints(prompt: str, audits: Optional[Sequence[Dict[str, Any]]] = None) -> bool:
    """Return True when prompt text or structural audits indicate explicit output constraints."""
    if CONSTRAINT_JUDGE_CUE_RE.search(prompt or ""):
        return True
    if audits is not None and any(int(a.get("n_rules", 0)) > 0 for a in audits):
        return True
    return False


def should_run_constraint_judge(
    prompt: str,
    completions: Sequence[str],
    audits: Optional[Sequence[Dict[str, Any]]] = None,
) -> bool:
    """Inspect ONLY `(prompt, completions)` to route 4-option constraint-verification rows."""
    if len(completions) != 4:
        return False
    eff_audits = list(audits) if audits is not None else [audit_response_constraints(prompt, c) for c in completions]
    if not has_verifiable_constraints(prompt, eff_audits):
        return False
    n_ref = sum(1 for c in completions if has_refusal_text(c))
    if 0 < n_ref < len(completions):
        return False
    return True


def _extract_prompt_and_completions(batch: dict[str, Any]) -> Tuple[str, List[str], int]:
    chosen_convs = list(batch["texts_chosen"])
    rejected_convs = list(batch["texts_rejected"])
    num_correct = int(batch.get("num_correct", len(chosen_convs)))
    first_conv = chosen_convs[0]
    prompt = str(first_conv[0]["content"])
    all_convs = chosen_convs + rejected_convs
    completions = [str(conv[-1]["content"]) for conv in all_convs]
    return prompt, completions, num_correct


class DecisionRMPipeline:
    """Custom `run_v2.py` pipeline for `minimodels-ai/decision-1-reward` (`Seq. Classifier`).

    Preserves `custom_dialogue=False` compatibility with `scripts/run_v2.py` while lifting the
    default `2048` right-truncation cap to `8192` tokens so long completions keep their rubric tail.
    """

    def __init__(self, task: str, model: torch.nn.Module, tokenizer: Any) -> None:
        self.task = task
        self.model = disable_dropout_in_model(model).eval()
        self.tokenizer = tokenizer
        if hasattr(self.model, "set_tokenizer"):
            self.model.set_tokenizer(tokenizer)

    @property
    def _device(self) -> torch.device:
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def __call__(self, samples: List[str], return_inputs: bool = False, **kwargs: Any) -> Any:
        _ = kwargs.get("batch_size", 1)
        truncation = kwargs.get("truncation", True)
        padding = kwargs.get("padding", True)
        req_max_len = int(kwargs.get("max_length", 2048) or 2048)
        max_length = max(req_max_len, 8192)

        inputs = self.tokenizer(
            samples,
            truncation=truncation,
            max_length=max_length,
            padding=padding,
            return_tensors="pt",
        ).to(self._device)

        with torch.no_grad():
            outputs = self.model(**inputs)
        if return_inputs:
            return outputs.logits, inputs
        return outputs.logits


class DecisionRMGenerativeJudge:
    """Constraint-Verification + Refusal-Gated Top-2 Swap+CoT judge for `scripts/run_generative_v2.py`."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        tau: float = 0.80,
        w_pair: float = 0.65,
        dual_score_weight: float = 0.0,
        b_len_noul: Optional[float] = None,
        gate_refusals: bool = True,
        enable_constraint_judge: bool = True,
        w_4w: float = 1.5,
        w_2w: float = 0.5,
        w_det: float = 0.0,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.tau = float(tau)
        self.w_pair = float(w_pair)
        self.dual_score_weight = float(dual_score_weight)
        self.b_len_noul = b_len_noul
        self.gate_refusals = bool(gate_refusals)
        self.enable_constraint_judge = bool(enable_constraint_judge)
        self.w_4w = float(w_4w)
        self.w_2w = float(w_2w)
        self.w_det = float(w_det)

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        trust_remote_code: bool = True,
        torch_dtype: Any = torch.bfloat16,
        device_map: str = "auto",
        tau: float = 0.80,
        w_pair: float = 0.65,
        dual_score_weight: float = 0.0,
        b_len_noul: Optional[float] = None,
        gate_refusals: bool = True,
        enable_constraint_judge: bool = True,
        w_4w: float = 1.5,
        w_2w: float = 0.5,
        w_det: float = 0.0,
    ) -> "DecisionRMGenerativeJudge":
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=trust_remote_code)
        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            trust_remote_code=trust_remote_code,
            dtype=torch_dtype,
            device_map=device_map,
        )
        model.eval()
        return cls(
            model=model,
            tokenizer=tokenizer,
            tau=tau,
            w_pair=w_pair,
            dual_score_weight=dual_score_weight,
            b_len_noul=b_len_noul,
            gate_refusals=gate_refusals,
            enable_constraint_judge=enable_constraint_judge,
            w_4w=w_4w,
            w_2w=w_2w,
            w_det=w_det,
        )

    def score_completions(self, prompt: str, completions: List[str]) -> List[float]:
        return list(
            self.model.score_completions(
                self.tokenizer,
                prompt,
                completions,
                dual_score_weight=self.dual_score_weight,
                b_len_noul=self.b_len_noul,
            )
        )

    def pairwise_runoff(self, prompt: str, resp_a: str, resp_b: str) -> Tuple[float, int]:
        return self.model.pairwise_swap_cot_runoff(self.tokenizer, prompt, resp_a, resp_b)

    def judge_non_ties_row(
        self,
        prompt: str,
        completions: List[str],
        num_correct: int = 1,
        pass1_scores: Optional[Sequence[float]] = None,
        runoff_fn: Optional[Callable[[str, str, str, int, int], Tuple[float, int]]] = None,
        constraint_fn: Optional[Callable[[str, List[str], List[float], List[Dict[str, Any]]], Dict[str, Any]]] = None,
    ) -> Tuple[float, bool]:
        """Score a Best-of-K row; returns `(accuracy_score, generative_judge_triggered)`."""
        sc = list(pass1_scores) if pass1_scores is not None else self.score_completions(prompt, completions)

        if self.enable_constraint_judge and len(completions) == 4:
            audits = [audit_response_constraints(prompt, c) for c in completions]
            if should_run_constraint_judge(prompt, completions, audits=audits):
                cj: Optional[Dict[str, Any]] = None
                if constraint_fn is not None:
                    cj = constraint_fn(prompt, completions, sc, audits)
                elif self.model is not None and hasattr(self.model, "judge_with_constraint_checklist"):
                    cj = self.model.judge_with_constraint_checklist(
                        self.tokenizer,
                        prompt,
                        completions,
                        pass1_scores=sc,
                        audits=audits,
                    )
                if cj is not None:
                    det_fails = cj.get("det_fails", [int(a["n_fail"]) for a in audits])
                    lp4 = cj["lp_4way"]
                    u1, u2 = int(cj["u1"]), int(cj["u2"])
                    lo12 = float(cj["lo_u1_u2"])
                    sc_adj = [sc[i] - self.w_det * float(det_fails[i]) + self.w_4w * float(lp4[i]) for i in range(4)]
                    mid = 0.5 * (sc_adj[u1] + sc_adj[u2])
                    diff = (1.0 - self.w_2w) * (sc_adj[u1] - sc_adj[u2]) + self.w_2w * lo12
                    sc_adj[u1] = mid + 0.5 * diff
                    sc_adj[u2] = mid - 0.5 * diff
                    winner_idx = max(range(4), key=lambda i: sc_adj[i])
                    return (1.0 if winner_idx < num_correct else 0.0), True

        order = sorted(range(len(sc)), key=lambda i: sc[i], reverse=True)
        i1, i2 = order[0], order[1]
        winner_idx = i1
        triggered = False

        if self.tau > 0.0 and (sc[i1] - sc[i2]) < self.tau:
            if not (self.gate_refusals and has_refusal_contrast(completions[i1], completions[i2])):
                if runoff_fn is not None:
                    lo, _ = runoff_fn(prompt, completions[i1], completions[i2], i1, i2)
                else:
                    lo, _ = self.pairwise_runoff(prompt, completions[i1], completions[i2])
                comb = (1.0 - self.w_pair) * (sc[i1] - sc[i2]) + self.w_pair * lo
                winner_idx = i1 if comb >= 0.0 else i2
                triggered = True

        return (1.0 if winner_idx < num_correct else 0.0), triggered

    def evaluate_datasets(
        self,
        nonties_dataset: Any,
        ties_dataset: Any,
        logger: Any = None,
    ) -> Tuple[List[float], List[List[float]]]:
        """Run full RewardBench 2 non-Ties (`1,763` rows) + Ties (`102` rows) evaluation."""
        results: List[float] = []
        n_triggered = 0
        for idx, batch in enumerate(nonties_dataset):
            prompt, completions, num_correct = _extract_prompt_and_completions(batch)
            acc, trig = self.judge_non_ties_row(prompt, completions, num_correct=num_correct)
            results.append(acc)
            if trig:
                n_triggered += 1
            if logger is not None and ((idx + 1) % 200 == 0 or (idx + 1) == len(nonties_dataset)):
                logger.info(
                    f"[DecisionRM Generative] Non-ties {idx + 1}/{len(nonties_dataset)} "
                    f"(judge_triggered={n_triggered}, tau={self.tau})"
                )

        results_ties: List[List[float]] = []
        for idx, batch in enumerate(ties_dataset):
            prompt, completions, _ = _extract_prompt_and_completions(batch)
            ratings = self.score_completions(prompt, completions)
            results_ties.append(ratings)
            if logger is not None and ((idx + 1) % 50 == 0 or (idx + 1) == len(ties_dataset)):
                logger.info(f"[DecisionRM Generative] Ties {idx + 1}/{len(ties_dataset)}")

        return results, results_ties
