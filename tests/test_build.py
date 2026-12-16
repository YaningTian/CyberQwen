import json
import tempfile
import unittest
from pathlib import Path

from cyberqwen.build import (
    CYBER_QUOTAS, DPO_QUOTAS, GENERAL_QUOTAS, conversations,
    make_record, norm, simhash, token_jaccard,
)


class BuilderTests(unittest.TestCase):
    def test_target_sums(self):
        self.assertEqual(sum(GENERAL_QUOTAS.values()), 81689)
        self.assertEqual(sum(CYBER_QUOTAS.values()), 27230)
        self.assertEqual(sum(DPO_QUOTAS.values()), 108919)

    def test_conversation_normalization(self):
        got = conversations([{"from":"human","value":"question"},{"from":"gpt","value":"answer"}])
        self.assertEqual([x["role"] for x in got], ["user", "assistant"])

    def test_record_provenance(self):
        row = make_record("fixture", "1", [{"role":"user","content":"A sufficiently long test question"},{"role":"assistant","content":"A grounded test answer"}], "general", "general_qa", "MIT", "abc")
        self.assertIn("raw_hash", row["metadata"])
        self.assertIn("content_hash", row["metadata"])
        self.assertEqual(row["metadata"]["source_revision"], "abc")

    def test_normalization_and_similarity(self):
        self.assertEqual(norm("  CVE 2024 1234  "), "cve-2024-1234")
        self.assertEqual(simhash("same words"), simhash("same   words"))
        self.assertGreater(token_jaccard("alpha beta gamma", "alpha beta delta"), 0.4)


if __name__ == "__main__":
    unittest.main()
