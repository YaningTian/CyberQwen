import json

from experiments.rewards.cyber_reward_v2 import (
    correctness_one,
    debug_reward,
    extract_attack,
    extract_cwe,
    extract_cvss,
    extract_severity,
)


def test_unique_identifier_and_conflict_detection():
    assert extract_cwe("CWE 079") == ("CWE-79", False)
    assert extract_cwe("CWE-79 or CWE-89") == (None, True)
    assert extract_attack("T1059.003") == ("T1059.003", False)
    assert extract_attack("T1059 and T1055") == (None, True)


def test_cvss_does_not_parse_unlabelled_version_numbers():
    assert extract_cvss("Affected versions 8.8 and 9.8") == (None, False)
    assert extract_cvss("CVSS score: 9.8") == (9.8, False)
    assert extract_cvss("9.8") == (9.8, False)


def test_severity_normalization_and_conflict():
    assert extract_severity("moderate") == ("medium", False)
    assert extract_severity("high or critical") == (None, True)


def test_correctness_and_contract_rewards():
    row = {
        "task_type": "cwe",
        "ground_truth": "CWE-79",
        "verifier_payload": json.dumps({"near_misses": ["CWE-80"]}),
        "output_contract": json.dumps({"pattern": r"CWE-\d{1,5}"}),
    }
    assert debug_reward("CWE-79", row).total == 1.10
    assert debug_reward("The answer is CWE-79", row).total == 1.05
    assert debug_reward("CWE-79 or CWE-89", row).correctness == -0.05


def test_secure_code_static_is_component_scored():
    expected = {"is_vul": "True", "cwe_id": ["CWE-79"], "vuln_line": ["return user;"]}
    payload = json.dumps({"expected": expected})
    assert correctness_one(json.dumps(expected), json.dumps(expected), "secure_code_static", payload) == 1.0
    wrong = {"is_vul": "False", "cwe_id": [], "vuln_line": []}
    assert correctness_one(json.dumps(wrong), json.dumps(expected), "secure_code_static", payload) < 1.0


def test_dense_secure_code_uses_auditable_set_f1():
    expected = {"is_vul": "True", "cwe_id": ["CWE-79"], "vuln_line": ["bad_a", "bad_b"]}
    predicted = {"is_vul": "True", "cwe_id": ["CWE-79"], "vuln_line": ["bad_a"]}
    payload = json.dumps({"expected": expected})
    # Verdict 0.4 + exact CWE F1 0.4 + line-set F1 (2/3) * 0.2.
    assert correctness_one(json.dumps(predicted), json.dumps(expected), "secure_code_static", payload,
                           dense_secure_code=True) == 0.9333333333333333


def test_termination_uses_original_eos_mask_when_available():
    from experiments.rewards.cyber_reward_v2 import termination_one

    class TinyTokenizer:
        eos_token_id = 2

        def encode(self, text, add_special_tokens=False):
            return list(range(len(text.split())))

    tokenizer = TinyTokenizer()
    assert termination_one("CWE-79", 64, tokenizer, [10, 2]) == 0.05
    assert termination_one("CWE-79", 64, tokenizer, [10, 11]) == -0.10
