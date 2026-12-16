import json
import pytest
from experiments.rewards.cyber_reward_v5 import score, strict_code, make_rewards

TRUTH = json.dumps(dict(is_vul='True', cwe_id=['CWE-79'], vuln_line=['bad_a', 'bad_b']))

@pytest.mark.parametrize('text', ['{}', '{"is_vul": "False"}', '{"is_vul": "maybe", "cwe_id": [], "vuln_line": []}', '{"is_vul":true,"cwe_id":"CWE-79","vuln_line":[]}'])
def test_malformed_rejected(text):
    assert strict_code(text) is None
    assert score(text, TRUTH, 'secure_code_static') == -0.05

def test_partial_and_exact():
    partial = json.dumps(dict(is_vul=True, cwe_id=['CWE-79'], vuln_line=['bad_a']))
    assert score(partial, TRUTH, 'secure_code_static') == pytest.approx(0.9333333333)
    assert score(TRUTH, TRUTH, 'secure_code_static') == 1

def test_wrong_answer_gets_no_eos_bonus():
    funcs = make_rewards()
    args = dict(completions=['B'], ground_truth=['A'], task_type=['mcq'])
    assert sum(f(**args)[0] for f in funcs) == 0

def test_wrong_verdict_cannot_collect_empty_set_credit():
    wrong = json.dumps(dict(is_vul=False, cwe_id=[], vuln_line=[]))
    assert score(wrong, TRUTH, 'secure_code_static') == 0

def test_irrelevant_json_cannot_pass_negative_case():
    from experiments.rewards.cyber_reward_v2 import correctness_one
    safe = json.dumps(dict(is_vul=False, cwe_id=[], vuln_line=[]))
    assert correctness_one('{"irrelevant":1}', safe, 'secure_code_static') == 1
    assert score('{"irrelevant":1}', safe, 'secure_code_static') == -0.05
