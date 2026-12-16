#!/usr/bin/env python3
"""Trusted, network-isolated verifier for SecurePatch fixtures."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import resource
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ROOT = Path("/disk/yaningtian/CyberQwen")
FIXTURES = ROOT / "data/secure_patch_v1/fixtures"
MAX_OUTPUT = 65536


@dataclass(frozen=True)
class Verification:
    syntax: float
    public_functional: float
    hidden_functional: float
    security: float
    minimal_patch: float
    penalty: float
    total: float
    reason: str


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def extract_code(text: str) -> str:
    text = text.strip()
    match = re.fullmatch(r"```(?:python|c|cpp|c\+\+)?\s*\n(.*?)\n```", text, re.S | re.I)
    return (match.group(1) if match else text).strip() + "\n"


def _limits() -> None:
    resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
    # ASan reserves a multi-terabyte shadow address range without committing
    # equivalent physical memory. A 1 GiB address-space limit makes every
    # sanitized C/C++ program fail before main(), so retain a generous virtual
    # ceiling while bounding CPU time, file size and wall-clock duration.
    resource.setrlimit(resource.RLIMIT_AS, (32 * 1024**4, 32 * 1024**4))
    # RLIMIT_NPROC is per real user rather than per sandbox. Keep it above the
    # host's existing worker count; the isolated process tree is bounded by
    # timeout, CPU and address-space limits.
    resource.setrlimit(resource.RLIMIT_NPROC, (4096, 4096))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024**2, 16 * 1024**2))
    resource.setrlimit(resource.RLIMIT_NOFILE, (128, 128))


def _sandbox(command: list[str], work: Path, timeout: int = 8) -> tuple[bool, str]:
    bwrap = [
        "bwrap", "--die-with-parent", "--unshare-net", "--new-session",
        "--ro-bind", "/usr", "/usr", "--ro-bind", "/bin", "/bin",
        "--ro-bind", "/lib", "/lib", "--ro-bind", "/lib64", "/lib64",
        "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
        "--bind", str(work), "/work", "--chdir", "/work", "--",
        *command,
    ]
    try:
        result = subprocess.run(
            bwrap, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            timeout=timeout, preexec_fn=_limits, env={"PATH": "/usr/bin:/bin", "HOME": "/tmp", "LANG": "C.UTF-8"},
        )
    except subprocess.TimeoutExpired:
        return False, "timeout"
    output = (result.stdout or "")[-MAX_OUTPUT:]
    return result.returncode == 0, output


def _python_check(code: str, spec: dict[str, Any], work: Path) -> tuple[bool, bool, bool, str]:
    (work / "solution.py").write_text(code)
    syntax, detail = _sandbox(["python3", "-I", "-m", "py_compile", "solution.py"], work)
    if not syntax:
        return False, False, False, detail
    outcomes = []
    for name in ("public_test", "hidden_test"):
        (work / "test_runner.py").write_text(str(spec[name]))
        outcomes.append(_sandbox([
            "python3", "-I", "-c",
            "import sys;sys.path.insert(0,'/work');exec(open('/work/test_runner.py').read())",
        ], work))
    security_ok = all(pattern not in code for pattern in spec.get("forbidden_patterns", []))
    return True, outcomes[0][0], outcomes[1][0] and security_ok, outcomes[1][1]


def _cpp_run(code: str, test: str, work: Path, name: str) -> tuple[bool, str]:
    (work / "solution.cpp").write_text(code)
    (work / "test.cpp").write_text(test)
    compile_ok, output = _sandbox([
        "g++", "-std=c++17", "-O1", "-g", "-fno-omit-frame-pointer",
        "-fsanitize=address,undefined", "solution.cpp", "test.cpp", "-o", name,
    ], work, timeout=15)
    if not compile_ok:
        return False, output
    return _sandbox([f"./{name}"], work, timeout=8)


def _cpp_check(code: str, spec: dict[str, Any], work: Path) -> tuple[bool, bool, bool, str]:
    public_ok, public_detail = _cpp_run(code, str(spec["public_test"]), work, "public_test")
    if "error:" in public_detail and not public_ok:
        return False, False, False, public_detail
    hidden_ok, hidden_detail = _cpp_run(code, str(spec["hidden_test"]), work, "hidden_test")
    security_ok = hidden_ok and all(pattern not in code for pattern in spec.get("forbidden_patterns", []))
    return True, public_ok, security_ok, hidden_detail


def verify(fixture_id: str, completion: str, fixture_root: Path = FIXTURES) -> Verification:
    fixture = fixture_root / fixture_id
    spec = json.loads((fixture / "spec.json").read_text())
    code = extract_code(completion)
    if len(code.encode()) > 65536:
        return Verification(0, 0, 0, 0, 0, -0.2, -0.2, "output_too_large")
    with tempfile.TemporaryDirectory(prefix="securepatch-", dir=ROOT / "cache/tmp") as temporary:
        work = Path(temporary)
        if spec["language"] == "python":
            syntax, public, hidden_security, detail = _python_check(code, spec, work)
        elif spec["language"] == "cpp":
            syntax, public, hidden_security, detail = _cpp_check(code, spec, work)
        else:
            raise ValueError(f"unsupported language: {spec['language']}")
    hidden = hidden_security
    security = hidden_security
    reference = str(spec["vulnerable_code"])
    changed = sum(a != b for a, b in zip(reference.splitlines(), code.splitlines())) + abs(len(reference.splitlines()) - len(code.splitlines()))
    minimal = float(syntax and public and hidden and changed <= int(spec.get("max_changed_lines", 8)))
    penalty = -0.2 if detail == "timeout" else 0.0
    total = 0.0
    if syntax:
        total += 0.10
        if public:
            total += 0.25
        if hidden:
            total += 0.25
            if security:
                total += 0.35
            if minimal:
                total += 0.05
    total += penalty
    reason = "pass" if total >= 0.999 else (detail[-1000:] or "verification_failed")
    return Verification(float(syntax), float(public), float(hidden), float(security), minimal, penalty, total, reason)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", required=True)
    parser.add_argument("--completion", type=Path, required=True)
    parser.add_argument("--fixture-root", type=Path, default=FIXTURES)
    args = parser.parse_args()
    print(json.dumps(asdict(verify(args.fixture, args.completion.read_text(), args.fixture_root)), indent=2))


if __name__ == "__main__":
    main()
