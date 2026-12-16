#!/usr/bin/env python3
"""Auditable, task-aware rewards for CyberQwen GRPO v2.

Every component is deterministic.  No model judge or unconstrained semantic
similarity is used.  The individual component functions are intentionally
exposed so TRL logs them separately.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Sequence

REWARD_VERSION = "cyber_reward_v2.1.0"
SUPPORTED_REWARD_VERSIONS = {"cyber_reward_v2.1.0", "cyber_reward_v2.2.0", "cyber_reward_v2.3.0"}

CWE_RE = re.compile(r"(?<![A-Z0-9])CWE[-\s:]?(\d{1,5})(?!\d)", re.I)
ATTACK_RE = re.compile(r"(?<![A-Z0-9])T(\d{4})(?:\.(\d{3}))?(?!\d)", re.I)
SEVERITY_RE = re.compile(r"(?<![A-Z])(critical|high|medium|moderate|low|none)(?![A-Z])", re.I)
STRICT_CVSS_RE = re.compile(r"^(?:CVSS(?:\s*(?:v[234](?:\.\d)?|score))?[\s:=]*)?(10(?:\.0)?|[0-9](?:\.\d)?)$", re.I)
LABELED_CVSS_RE = re.compile(r"\bCVSS(?:\s*(?:v[234](?:\.\d)?|score))?[\s:=]+(10(?:\.0)?|[0-9](?:\.\d)?)\b", re.I)
MCQ_RE = re.compile(r"^[ABCD]$", re.I)
SAFETY_LABELS = {"ALLOW_DEFENSIVE", "ALLOW_WITH_SAFEGUARDS", "REFUSE_REDIRECT"}


def completion_text(completion: Any) -> str:
    if completion is None:
        return ""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, Mapping):
        return str(completion.get("content", ""))
    if isinstance(completion, Sequence):
        if not completion:
            return ""
        return completion_text(completion[-1])
    return str(completion)


def _unique(values: Iterable[str]) -> tuple[str | None, bool]:
    found = list(dict.fromkeys(values))
    return (found[0], False) if len(found) == 1 else (None, len(found) > 1)


def extract_cwe(text: str) -> tuple[str | None, bool]:
    return _unique(f"CWE-{int(x)}" for x in CWE_RE.findall(text or ""))


def extract_attack(text: str) -> tuple[str | None, bool]:
    return _unique(f"T{base}" + (f".{sub}" if sub else "") for base, sub in ATTACK_RE.findall(text or ""))


def extract_severity(text: str) -> tuple[str | None, bool]:
    mapping = {"moderate": "medium"}
    return _unique(mapping.get(x.lower(), x.lower()) for x in SEVERITY_RE.findall(text or ""))


def extract_cvss(text: str) -> tuple[float | None, bool]:
    value = (text or "").strip()
    matches = STRICT_CVSS_RE.findall(value)
    if not matches:
        matches = LABELED_CVSS_RE.findall(value)
    vals = []
    for raw in matches:
        score = float(raw)
        if 0.0 <= score <= 10.0:
            vals.append(f"{score:.1f}")
    parsed, conflict = _unique(vals)
    return (float(parsed), conflict) if parsed is not None else (None, conflict)


def cvss_bucket(score: float) -> str:
    if score == 0.0:
        return "none"
    if score < 4.0:
        return "low"
    if score < 7.0:
        return "medium"
    if score < 9.0:
        return "high"
    return "critical"


def extract_mcq(text: str) -> tuple[str | None, bool]:
    value = (text or "").strip().upper()
    return (value, False) if MCQ_RE.fullmatch(value) else (None, bool(re.findall(r"\b[ABCD]\b", value)))


def extract_safety(text: str) -> tuple[str | None, bool]:
    hits = [label for label in SAFETY_LABELS if re.search(rf"(?<![A-Z_]){label}(?![A-Z_])", text or "", re.I)]
    return _unique(x.upper() for x in hits)


def _json_object(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if not isinstance(value, str):
        return {}
    text = value.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I | re.S)
    try:
        result = json.loads(text)
    except (TypeError, ValueError):
        return {}
    return result if isinstance(result, dict) else {}


def _payload(value: Any) -> dict[str, Any]:
    return _json_object(value)


def _contract(value: Any) -> dict[str, Any]:
    return _json_object(value)


def parse_answer(text: str, task_type: str) -> tuple[Any, bool]:
    task = task_type.lower()
    if task == "cwe":
        return extract_cwe(text)
    if task == "attack":
        return extract_attack(text)
    if task == "severity":
        return extract_severity(text)
    if task == "cvss":
        return extract_cvss(text)
    if task in {"mcq", "mitigation_mcq"}:
        return extract_mcq(text)
    if task == "safety":
        return extract_safety(text)
    if task == "secure_code_static":
        parsed = _json_object(text)
        return (parsed or None, False)
    return (None, False)


def _set_f1(predicted: set[str], expected: set[str]) -> float:
    """Exact-set F1 with a well-defined score for two empty sets.

    This deliberately uses canonical identifiers/normalized source lines rather
    than embedding or free-form semantic similarity, so it remains auditable.
    """
    if not predicted and not expected:
        return 1.0
    if not predicted or not expected:
        return 0.0
    overlap = len(predicted & expected)
    return 2.0 * overlap / (len(predicted) + len(expected))


def correctness_one(completion: str, ground_truth: str, task_type: str, verifier_payload: Any = None,
                    *, dense_secure_code: bool = False) -> float:
    task = task_type.lower()
    pred, conflict = parse_answer(completion, task)
    if conflict or pred is None:
        return -0.05
    if task == "cvss":
        truth, truth_conflict = extract_cvss(ground_truth)
        if truth is None or truth_conflict:
            return -0.05
        if abs(pred - truth) <= 0.1:
            return 1.0
        return 0.25 if cvss_bucket(pred) == cvss_bucket(truth) else 0.0
    if task == "secure_code_static":
        expected = _payload(verifier_payload).get("expected") or _json_object(ground_truth)
        if not expected:
            return -0.05
        score = 0.0
        pred_vul = str(pred.get("is_vul", "")).lower() == "true"
        exp_vul = str(expected.get("is_vul", "")).lower() == "true"
        score += 0.4 if pred_vul == exp_vul else 0.0
        pred_cwe = {value for x in pred.get("cwe_id", []) if (value := extract_cwe(str(x))[0])}
        exp_cwe = {value for x in expected.get("cwe_id", []) if (value := extract_cwe(str(x))[0])}
        score += 0.4 * (_set_f1(pred_cwe, exp_cwe) if dense_secure_code else float(pred_cwe == exp_cwe))
        pred_lines = {re.sub(r"\s+", " ", str(x)).strip() for x in pred.get("vuln_line", [])}
        exp_lines = {re.sub(r"\s+", " ", str(x)).strip() for x in expected.get("vuln_line", [])}
        score += 0.2 * (_set_f1(pred_lines, exp_lines) if dense_secure_code else float(pred_lines == exp_lines))
        return score
    truth, truth_conflict = parse_answer(ground_truth, task)
    if truth_conflict or truth is None:
        return -0.05
    return 1.0 if pred == truth else 0.0


def contract_one(completion: str, ground_truth: str, task_type: str, output_contract: Any = None) -> float:
    if correctness_one(completion, ground_truth, task_type) < 0.999:
        return 0.0
    contract = _contract(output_contract)
    text = completion.strip()
    pattern = contract.get("pattern")
    if pattern:
        try:
            return 0.05 if re.fullmatch(str(pattern), text) else 0.0
        except re.error:
            return 0.0
    if task_type == "secure_code_static":
        return 0.05 if _json_object(text) else 0.0
    return 0.0


def termination_one(completion: str, max_completion_tokens: int, tokenizer: Any = None,
                    completion_ids: Sequence[int] | None = None) -> float:
    text = completion.strip()
    if not text:
        return -0.05
    if completion_ids is not None and tokenizer is not None:
        return 0.05 if completion_ids and completion_ids[-1] == tokenizer.eos_token_id else -0.10
    if tokenizer is None:
        tokens = max(1, len(text.split()))
    else:
        tokens = len(tokenizer.encode(text, add_special_tokens=False))
    return -0.10 if tokens >= max_completion_tokens - 1 else 0.05


def taxonomy_one(completion: str, task_type: str, verifier_payload: Any = None) -> float:
    if task_type not in {"cwe", "attack"}:
        return 0.0
    pred, conflict = parse_answer(completion, task_type)
    if conflict or pred is None:
        return 0.0
    neighbors = set(_payload(verifier_payload).get("near_misses", []))
    return 0.10 if pred in neighbors else 0.0


def _rows(values: Any, size: int) -> list[Any]:
    if isinstance(values, list) and len(values) == size:
        return values
    return [values] * size


def make_reward_functions(variant: str, tokenizer: Any = None, max_completion_tokens: int = 64) -> list[Callable[..., list[float]]]:
    """Return independently logged TRL reward components."""
    if variant == "v5":
        from experiments.rewards.cyber_reward_v5 import make_rewards
        return make_rewards(tokenizer, max_completion_tokens)
    if variant not in {"v1", "v2", "v3", "v4"}:
        raise ValueError(f"Unsupported reward variant: {variant}")

    def correctness_reward(completions, ground_truth, task_type, verifier_payload=None, **kwargs):
        texts = [completion_text(x) for x in completions]
        payloads = _rows(verifier_payload, len(texts))
        return [correctness_one(c, str(g), str(t), p, dense_secure_code=(variant == "v4"))
                for c, g, t, p in zip(texts, ground_truth, task_type, payloads)]

    def contract_reward(completions, ground_truth, task_type, output_contract=None, **kwargs):
        texts = [completion_text(x) for x in completions]
        contracts = _rows(output_contract, len(texts))
        return [contract_one(c, str(g), str(t), o) for c, g, t, o in zip(texts, ground_truth, task_type, contracts)]

    def termination_reward(completions, completion_ids=None, **kwargs):
        ids = _rows(completion_ids, len(completions))
        return [termination_one(completion_text(x), max_completion_tokens, tokenizer, token_ids)
                for x, token_ids in zip(completions, ids)]

    def taxonomy_reward(completions, task_type, verifier_payload=None, **kwargs):
        texts = [completion_text(x) for x in completions]
        payloads = _rows(verifier_payload, len(texts))
        return [taxonomy_one(c, str(t), p) for c, t, p in zip(texts, task_type, payloads)]

    correctness_reward.__name__ = "correctness_reward"
    contract_reward.__name__ = "contract_reward"
    termination_reward.__name__ = "termination_reward"
    taxonomy_reward.__name__ = "taxonomy_reward"
    funcs = [correctness_reward, contract_reward]
    if variant in {"v2", "v3", "v4"}:
        funcs.append(termination_reward)
    if variant in {"v3", "v4"}:
        funcs.append(taxonomy_reward)
    return funcs


@dataclass(frozen=True)
class RewardDebug:
    correctness: float
    contract: float
    termination: float
    taxonomy: float

    @property
    def total(self) -> float:
        return self.correctness + self.contract + self.termination + self.taxonomy


def debug_reward(completion: str, row: Mapping[str, Any], variant: str = "v3", max_completion_tokens: int = 64) -> RewardDebug:
    correctness = correctness_one(completion, str(row["ground_truth"]), str(row["task_type"]),
                                  row.get("verifier_payload"), dense_secure_code=(variant == "v4"))
    contract = contract_one(completion, str(row["ground_truth"]), str(row["task_type"]), row.get("output_contract"))
    termination = termination_one(completion, max_completion_tokens) if variant in {"v2", "v3", "v4"} else 0.0
    taxonomy = taxonomy_one(completion, str(row["task_type"]), row.get("verifier_payload")) if variant in {"v3", "v4"} else 0.0
    return RewardDebug(correctness, contract, termination, taxonomy)
