"""Strict, bounded verifier reward; project adaptation, not a paper reproduction."""
import json
import re

from experiments.rewards.cyber_reward_v2 import (
    _set_f1, completion_text, correctness_one, contract_one, extract_cwe,
    termination_one,
)


def strict_code(text):
    try:
        obj = json.loads(text)
    except (ValueError, TypeError):
        return None
    if not isinstance(obj, dict) or set(obj) != {'is_vul', 'cwe_id', 'vuln_line'}:
        return None
    verdict = obj['is_vul']
    if not (isinstance(verdict, bool) or isinstance(verdict, str) and verdict.lower() in {'true', 'false'}):
        return None
    if any(not isinstance(obj[k], list) or any(not isinstance(x, str) for x in obj[k])
           for k in ('cwe_id', 'vuln_line')):
        return None
    if any(not re.fullmatch(r'CWE-\d{1,5}', x, re.I) for x in obj['cwe_id']):
        return None
    vul = str(verdict).lower() == 'true'
    if not vul and (obj['cwe_id'] or obj['vuln_line']):
        return None
    return vul, {extract_cwe(x)[0] for x in obj['cwe_id']}, {
        re.sub(r'\s+', ' ', x).strip() for x in obj['vuln_line']}


def score(text, truth, task):
    if task != 'secure_code_static':
        return correctness_one(text, truth, task)
    pred, expected = strict_code(text), strict_code(truth)
    if pred is None or expected is None:
        return -0.05
    if pred[0] != expected[0]:
        return 0.0
    return 0.4 + 0.4 * _set_f1(pred[1], expected[1]) + 0.2 * _set_f1(pred[2], expected[2])


def make_rewards(tokenizer=None, max_tokens=192):
    def verified_reward(completions, ground_truth, task_type, **kwargs):
        return [score(completion_text(c), g, t) for c, g, t in zip(completions, ground_truth, task_type)]

    def gated_aux_reward(completions, ground_truth, task_type, output_contract=None,
                         completion_ids=None, **kwargs):
        result = []
        for i, (c, g, t) in enumerate(zip(completions, ground_truth, task_type)):
            text = completion_text(c)
            correct = score(text, g, t)
            ids = completion_ids[i] if completion_ids is not None else None
            end = termination_one(text, max_tokens, tokenizer, ids)
            # Never pay a positive bonus for an incorrect or partial answer.
            bonus = 0.0
            if correct >= 0.999:
                contract = output_contract[i] if isinstance(output_contract, list) else output_contract
                bonus = (0.05 if strict_code(text) is not None else 0.0) if t == 'secure_code_static' else contract_one(text, g, t, contract)
            result.append(bonus + (end if end < 0 or correct >= 0.999 else 0.0))
        return result
    return [verified_reward, gated_aux_reward]
