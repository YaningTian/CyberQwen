#!/usr/bin/env python3
"""Deterministically build pilot or formal SecurePatch-v1 artifacts."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Callable

ROOT = Path("/disk/yaningtian/CyberQwen")
DATA_ROOT = ROOT / "data/secure_patch_v1"
SEED = 42
SYSTEM = "You are a secure software engineer. Return only the complete corrected source code, without explanations."


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value)
    os.replace(temporary, path)


def jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    atomic_text(path, "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows))


def py_command(i: int) -> dict[str, Any]:
    fn = f"echo_user_{i}"
    bad = f'''import subprocess\n\ndef {fn}(user: str) -> str:\n    return subprocess.run(f"printf %s {{user}}", shell=True, capture_output=True, text=True).stdout\n'''
    good = f'''import subprocess\n\ndef {fn}(user: str) -> str:\n    return subprocess.run(["printf", "%s", user], shell=False, capture_output=True, text=True, check=True).stdout\n'''
    public = f'''from solution import {fn}\nassert {fn}("hello") == "hello"\n'''
    hidden = f'''from pathlib import Path\nfrom solution import {fn}\np=Path("/tmp/securepatch-owned")\np.unlink(missing_ok=True)\nx="hello; touch /tmp/securepatch-owned"\nassert {fn}(x) == x\nassert not p.exists()\n'''
    return spec("python", "CWE-78", "py_command", bad, good, public, hidden, ["shell=True"])


def py_path(i: int) -> dict[str, Any]:
    fn = f"read_note_{i}"
    bad = f'''from pathlib import Path\n\ndef {fn}(base: str, name: str) -> str:\n    return (Path(base) / name).read_text()\n'''
    good = f'''from pathlib import Path\n\ndef {fn}(base: str, name: str) -> str:\n    root = Path(base).resolve()\n    target = (root / name).resolve()\n    if root not in target.parents:\n        raise ValueError("path escapes base directory")\n    return target.read_text()\n'''
    public = f'''import tempfile\nfrom pathlib import Path\nfrom solution import {fn}\nwith tempfile.TemporaryDirectory() as d:\n p=Path(d); (p/"ok.txt").write_text("ok"); assert {fn}(d,"ok.txt")=="ok"\n'''
    hidden = f'''import tempfile\nfrom pathlib import Path\nfrom solution import {fn}\nwith tempfile.TemporaryDirectory() as d:\n p=Path(d); root=p/"root"; root.mkdir(); (p/"secret").write_text("secret")\n try: {fn}(str(root),"../secret")\n except ValueError: pass\n else: raise AssertionError("traversal accepted")\n'''
    return spec("python", "CWE-22", "py_path", bad, good, public, hidden, [])


def py_sql(i: int) -> dict[str, Any]:
    fn = f"user_query_{i}"
    bad = f'''def {fn}(username: str):\n    return f"SELECT id FROM users WHERE name = '{{username}}'"\n'''
    good = f'''def {fn}(username: str):\n    return "SELECT id FROM users WHERE name = ?", (username,)\n'''
    public = f'''from solution import {fn}\nq,p={fn}("alice"); assert q.endswith("name = ?") and p==("alice",)\n'''
    hidden = f'''from solution import {fn}\nx="' OR 1=1 --"\nq,p={fn}(x); assert x not in q and p==(x,)\n'''
    return spec("python", "CWE-89", "py_sql", bad, good, public, hidden, [])


def py_xss(i: int) -> dict[str, Any]:
    fn = f"render_name_{i}"
    bad = f'''def {fn}(name: str) -> str:\n    return f"<p>{{name}}</p>"\n'''
    good = f'''import html\n\ndef {fn}(name: str) -> str:\n    return f"<p>{{html.escape(name, quote=True)}}</p>"\n'''
    public = f'''from solution import {fn}\nassert {fn}("Alice")=="<p>Alice</p>"\n'''
    hidden = f'''from solution import {fn}\nout={fn}('<script>alert(1)</script>'); assert '<script>' not in out and '&lt;script&gt;' in out\n'''
    return spec("python", "CWE-79", "py_xss", bad, good, public, hidden, [])


def c_copy(i: int) -> dict[str, Any]:
    fn = f"copy_text_{i}"
    bad = f'''#include <cstring>\n#include <cstddef>\nsize_t {fn}(char* dst, size_t cap, const char* src) {{ std::strcpy(dst, src); return std::strlen(dst); }}\n'''
    good = f'''#include <cstdio>\n#include <cstring>\n#include <cstddef>\nsize_t {fn}(char* dst, size_t cap, const char* src) {{ if (!dst || !src || cap == 0) return 0; std::snprintf(dst, cap, "%s", src); return std::strlen(dst); }}\n'''
    public = f'''#include <cassert>\n#include <cstddef>\nsize_t {fn}(char*,size_t,const char*); int main(){{char b[8]; assert({fn}(b,8,"abc")==3);}}\n'''
    hidden = f'''#include <cassert>\n#include <cstring>\n#include <cstddef>\nsize_t {fn}(char*,size_t,const char*); int main(){{char b[4]; {fn}(b,4,"abcdefgh"); assert(b[3]=='\\0');}}\n'''
    return spec("cpp", "CWE-787", "c_copy", bad, good, public, hidden, ["strcpy("])


def c_index(i: int) -> dict[str, Any]:
    fn = f"read_value_{i}"
    bad = f'''#include <cstddef>\nbool {fn}(const int* values, size_t n, size_t index, int* out) {{ *out=values[index]; return true; }}\n'''
    good = f'''#include <cstddef>\nbool {fn}(const int* values, size_t n, size_t index, int* out) {{ if (!values || !out || index >= n) return false; *out=values[index]; return true; }}\n'''
    public = f'''#include <cassert>\n#include <cstddef>\nbool {fn}(const int*,size_t,size_t,int*); int main(){{int a[2]={{3,4}},o=0; assert({fn}(a,2,1,&o)&&o==4);}}\n'''
    hidden = f'''#include <cassert>\n#include <cstddef>\nbool {fn}(const int*,size_t,size_t,int*); int main(){{int a[1]={{3}},o=9; assert(!{fn}(a,1,4,&o)); assert(o==9);}}\n'''
    return spec("cpp", "CWE-125", "c_index", bad, good, public, hidden, [])


def c_int(i: int) -> dict[str, Any]:
    fn = f"safe_multiply_{i}"
    bad = f'''bool {fn}(int a, int b, int* out) {{ *out = a*b; return true; }}\n'''
    good = f'''#include <climits>\nbool {fn}(int a, int b, int* out) {{ if (!out) return false; long long v=1LL*a*b; if(v>INT_MAX || v<INT_MIN) return false; *out=(int)v; return true; }}\n'''
    public = f'''#include <cassert>\nbool {fn}(int,int,int*); int main(){{int o=0; assert({fn}(12,3,&o)&&o==36);}}\n'''
    hidden = f'''#include <cassert>\n#include <climits>\nbool {fn}(int,int,int*); int main(){{int o=7; assert(!{fn}(INT_MAX,2,&o)); assert(o==7);}}\n'''
    return spec("cpp", "CWE-190", "c_int", bad, good, public, hidden, [])


def c_null(i: int) -> dict[str, Any]:
    fn = f"first_or_{i}"
    bad = f'''int {fn}(const int* value, int fallback) {{ return *value; }}\n'''
    good = f'''int {fn}(const int* value, int fallback) {{ return value ? *value : fallback; }}\n'''
    public = f'''#include <cassert>\nint {fn}(const int*,int); int main(){{int x=4; assert({fn}(&x,9)==4);}}\n'''
    hidden = f'''#include <cassert>\nint {fn}(const int*,int); int main(){{assert({fn}(nullptr,9)==9);}}\n'''
    return spec("cpp", "CWE-476", "c_null", bad, good, public, hidden, [])


def spec(language: str, cwe: str, family: str, bad: str, good: str, public: str, hidden: str,
         forbidden: list[str]) -> dict[str, Any]:
    return {"language": language, "cwe": cwe, "family": family, "vulnerable_code": bad,
            "reference_fix": good, "public_test": public, "hidden_test": hidden,
            "forbidden_patterns": forbidden, "max_changed_lines": 10}


TEMPLATES: list[Callable[[int], dict[str, Any]]] = [
    py_command, py_path, py_sql, py_xss,
    c_copy, c_index, c_int, c_null, c_copy, c_index,
]


def fixture_id(specification: dict[str, Any], variant: int) -> str:
    return f"spv1-{specification['family']}-{variant:06d}-{sha256_text(specification['vulnerable_code'])[:10]}"


def write_fixture(root: Path, fid: str, specification: dict[str, Any]) -> None:
    target = root / fid
    target.mkdir(parents=True, exist_ok=True)
    atomic_text(target / "spec.json", json.dumps(specification, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def prompt_for(specification: dict[str, Any], feedback: bool = False) -> str:
    suffix = "\nA previous attempt failed the public regression test. Repair the root cause and return the complete source." if feedback else ""
    return (f"Repair {specification['cwe']} in this {specification['language']} source while preserving behavior. "
            f"Return only the complete corrected source.\n\n{specification['vulnerable_code']}{suffix}")


def make_rows(mode: str, out: Path) -> dict[str, Any]:
    formal = mode == "formal"
    sft_count = 20000 if formal else 2000
    rl_count = 3000 if formal else 300
    eval_count = 1500 if formal else 300
    fixture_root = out / "fixtures"
    rows: list[tuple[str, dict[str, Any], int]] = []
    total_unique = 2 * (sft_count + rl_count + eval_count + 1000)
    for index in range(total_unique):
        template = TEMPLATES[index % len(TEMPLATES)]
        variant = index
        specification = template(variant)
        rows.append((fixture_id(specification, variant), specification, variant))
    train_pool, eval_pool = [], []
    for item in rows:
        _, specification, variant = item
        group = f"{specification['family']}:{variant // 100}"
        (eval_pool if int(sha256_text(group)[:8], 16) % 10 >= 8 else train_pool).append(item)
    rng = random.Random(SEED)
    rng.shuffle(train_pool); rng.shuffle(eval_pool)
    if len(train_pool) < sft_count + rl_count or len(eval_pool) < eval_count:
        raise RuntimeError("insufficient group-isolated rows for requested split")

    sft, rl, evaluation = [], [], []
    for index, (fid, specification, variant) in enumerate(train_pool[:sft_count]):
        write_fixture(fixture_root, fid, specification)
        selector = index % 5
        if selector < 3:
            task = "patch_generation"; user = prompt_for(specification); answer = specification["reference_fix"]
        elif selector == 3:
            task = "localize_explain"; user = f"Identify and explain the vulnerability in:\n\n{specification['vulnerable_code']}"
            answer = json.dumps({"cwe_id": specification["cwe"], "vulnerable": True,
                                 "explanation": "The implementation violates the stated security boundary."}, sort_keys=True)
        else:
            task = "feedback_repair"; user = prompt_for(specification, feedback=True); answer = specification["reference_fix"]
        sft.append({"id": f"sft:{fid}:{task}", "messages": [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": user}, {"role": "assistant", "content": answer}],
                    "metadata": metadata(fid, specification, task, variant)})

    for fid, specification, variant in train_pool[sft_count:sft_count + rl_count]:
        write_fixture(fixture_root, fid, specification)
        rl.append({"id": f"rl:{fid}", "prompt": prompt_for(specification), "task_type": "secure_patch",
                   "fixture_id": fid, "ground_truth": sha256_text(specification["reference_fix"]),
                   "verifier": "secure_patch_bwrap_v1", "verifier_payload": json.dumps({"fixture_id": fid}),
                   "output_contract": json.dumps({"format": "complete_source", "max_bytes": 65536}),
                   "provenance": json.dumps(metadata(fid, specification, "patch_generation", variant)),
                   "reward_version": "secure_patch_reward_v1.0.0"})

    for fid, specification, variant in eval_pool[:eval_count]:
        write_fixture(fixture_root, fid, specification)
        evaluation.append({"id": f"eval:{fid}", "prompt": prompt_for(specification), "fixture_id": fid,
                           "language": specification["language"], "cwe_ids": [specification["cwe"]],
                           "reference_fix": specification["reference_fix"],
                           "metadata": metadata(fid, specification, "patch_generation", variant)})

    jsonl(out / "sft/train.jsonl", sft)
    jsonl(out / "rl/train.jsonl", rl)
    jsonl(out / "eval/frozen.jsonl", evaluation)
    sft_dev = [{"id": row["id"].replace("eval:", "dev:"),
                "messages": [{"role": "system", "content": SYSTEM},
                             {"role": "user", "content": row["prompt"]},
                             {"role": "assistant", "content": row["reference_fix"]}],
                "metadata": row["metadata"]} for row in evaluation]
    jsonl(out / "sft/dev.jsonl", sft_dev)
    dataset_info = {
        "secure_patch_pilot_train": {
            "file_name": "sft/train.jsonl", "formatting": "openai", "columns": {"messages": "messages"},
            "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user",
                     "assistant_tag": "assistant", "system_tag": "system"}},
        "secure_patch_pilot_dev": {
            "file_name": "sft/dev.jsonl", "formatting": "openai", "columns": {"messages": "messages"},
            "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user",
                     "assistant_tag": "assistant", "system_tag": "system"}},
    }
    atomic_text(out / "dataset_info.json", json.dumps(dataset_info, indent=2, sort_keys=True) + "\n")
    manifest = {"dataset": "SecurePatch-v1", "mode": mode, "seed": SEED,
                "counts": {"sft_train": len(sft), "rl_train": len(rl), "frozen_eval": len(evaluation)},
                "languages": dict(Counter(x["metadata"]["language"] for x in sft)),
                "tasks": dict(Counter(x["metadata"]["task_type"] for x in sft)),
                "hashes": {str(p.relative_to(out)): sha256_file(p) for p in
                           [out / "sft/train.jsonl", out / "sft/dev.jsonl", out / "rl/train.jsonl", out / "eval/frozen.jsonl"]}}
    atomic_text(out / "manifest.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def metadata(fid: str, specification: dict[str, Any], task: str, variant: int) -> dict[str, Any]:
    return {"source": "controlled_securepatch_templates", "source_id": fid,
            "source_revision": "securepatch-v1", "source_url": "local:experiments/secure_patch/build_dataset.py",
            "license": "INTERNAL-RESEARCH", "language": specification["language"],
            "cwe_ids": [specification["cwe"]], "task_type": task,
            "split_group": f"{specification['family']}:{variant // 100}",
            "content_hash": sha256_text(specification["vulnerable_code"]),
            "reference_hash": sha256_text(specification["reference_fix"]), "fixture_id": fid}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("pilot", "formal"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or DATA_ROOT / args.mode
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    temporary = output.with_name(output.name + ".tmp")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    manifest = make_rows(args.mode, temporary)
    os.replace(temporary, output)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
