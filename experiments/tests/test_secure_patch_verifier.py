import json
from pathlib import Path

from experiments.secure_patch.build_dataset import py_command
from experiments.secure_patch.verifier import extract_code, verify


def write_fixture(root: Path, name: str, spec: dict) -> None:
    target = root / name
    target.mkdir(parents=True)
    (target / "spec.json").write_text(json.dumps(spec))


def test_extract_code_fence():
    assert extract_code("```python\nprint('x')\n```") == "print('x')\n"


def test_python_reference_passes_and_vulnerability_fails(tmp_path):
    spec = py_command(7)
    write_fixture(tmp_path, "case", spec)
    good = verify("case", spec["reference_fix"], tmp_path)
    bad = verify("case", spec["vulnerable_code"], tmp_path)
    assert good.total == 1.0
    assert bad.total < good.total
    assert bad.security == 0


def test_oversized_output_is_rejected(tmp_path):
    spec = py_command(8)
    write_fixture(tmp_path, "case", spec)
    result = verify("case", "x" * 70000, tmp_path)
    assert result.total < 0
    assert result.reason == "output_too_large"
