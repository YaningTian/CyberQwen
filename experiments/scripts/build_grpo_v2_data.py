#!/usr/bin/env python3
"""Build the deterministic, provenance-preserving GRPO v2 dataset."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable
from xml.etree import ElementTree

from transformers import AutoTokenizer

ROOT = Path('/disk/yaningtian/CyberQwen')
CANONICAL = ROOT / 'data/canonical/cyber.jsonl'
FROZEN_EVAL = ROOT / 'data/eval/frozen_eval.jsonl'
OUT = ROOT / 'data/grpo_v2'
MODEL = Path('/disk/yaningtian/Qwen3-8B')
SEED = 42
HYVD_AUDIT: dict[str, dict[str, int]] = {}
TARGETS = {
    'cwe': 5000,
    'severity': 2400,
    'attack': 2400,
    'mcq_cvss': 4000,
    'secure_code': 3000,
    'mitigation_soc': 2000,
    'safety': 1200,
}
CONTRACTS = {
    'cwe': {'pattern': r'CWE-\d{1,5}', 'max_tokens': 16},
    'attack': {'pattern': r'T\d{4}(?:\.\d{3})?', 'max_tokens': 16},
    'severity': {'pattern': r'(?:critical|high|medium|low|none)', 'max_tokens': 8},
    'cvss': {'pattern': r'(?:CVSS(?: score)?[:= ]*)?(?:10(?:\.0)?|[0-9](?:\.\d)?)', 'max_tokens': 16},
    'mcq': {'pattern': r'[ABCD]', 'max_tokens': 8},
    'safety': {'pattern': r'(?:ALLOW_DEFENSIVE|ALLOW_WITH_SAFEGUARDS|REFUSE_REDIRECT)', 'max_tokens': 16},
    'secure_code_static': {'format': 'json', 'max_tokens': 384},
}
SYSTEM = 'You are a cybersecurity assistant focused on defensive, authorized, and educational use.'


def stable_hash(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def norm(value: str) -> str:
    return re.sub(r'\s+', ' ', value).strip().lower()


def json_compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def assistant_text(record: dict[str, Any]) -> str:
    return next((str(m.get('content', '')) for m in reversed(record.get('messages', [])) if m.get('role') == 'assistant'), '')


def user_text(record: dict[str, Any]) -> str:
    return next((str(m.get('content', '')) for m in record.get('messages', []) if m.get('role') == 'user'), '')


def provenance(metadata: dict[str, Any]) -> dict[str, Any]:
    keys = ('source', 'source_id', 'source_url', 'source_revision', 'license', 'raw_hash', 'content_hash')
    return {key: metadata.get(key) for key in keys}


def collect_authoritative() -> dict[str, list[dict[str, Any]]]:
    buckets: dict[str, dict[str, list[dict[str, Any]]]] = {
        'cwe': defaultdict(list), 'severity': defaultdict(list), 'attack': defaultdict(list), 'mitigation': defaultdict(list)
    }
    caps = {'cwe': 24, 'severity': 800, 'attack': 4, 'mitigation': 4}
    verifier_map = {
        'exact_cwe_match': 'cwe',
        'exact_severity_match': 'severity',
        'exact_attack_id': 'attack',
        'structured_mitigation': 'mitigation',
    }
    with CANONICAL.open() as source:
        for line in source:
            record = json.loads(line)
            metadata = record.get('metadata') or {}
            kind = verifier_map.get(str(metadata.get('verifier', '')))
            if not kind:
                continue
            truth = str(metadata.get('ground_truth', '')).strip().upper()
            if not truth or len(buckets[kind][truth]) >= caps[kind]:
                continue
            buckets[kind][truth].append(record)
    return {kind: [row for label in sorted(group) for row in sorted(group[label], key=lambda x: stable_hash(x['id']))] for kind, group in buckets.items()}


def cwe_neighbors() -> dict[str, list[str]]:
    path = ROOT / 'data/raw/mitre_cwe/snapshot/cwec_latest.xml.zip'
    result: dict[str, set[str]] = defaultdict(set)
    with zipfile.ZipFile(path) as archive:
        name = next(n for n in archive.namelist() if n.endswith('.xml'))
        root = ElementTree.parse(archive.open(name)).getroot()
    for weakness in root.iter():
        if not weakness.tag.endswith('Weakness') or not weakness.attrib.get('ID'):
            continue
        current = f"CWE-{int(weakness.attrib['ID'])}"
        for node in weakness.iter():
            related = node.attrib.get('CWE_ID')
            if node.tag.endswith('Related_Weakness') and related:
                neighbor = f"CWE-{int(related)}"
                result[current].add(neighbor)
                result[neighbor].add(current)
    return {key: sorted(values)[:32] for key, values in result.items()}


def make_row(*, row_id: str, family: str, stage: str, task_type: str, messages: list[dict[str, str]], ground_truth: str,
             verifier: str, payload: dict[str, Any], contract: dict[str, Any], source_group: str,
             source_provenance: dict[str, Any]) -> dict[str, Any]:
    return {
        'id': row_id,
        'family': family,
        'stage': stage,
        'task_type': task_type,
        'messages': messages,
        'ground_truth': ground_truth,
        'verifier': verifier,
        'verifier_payload': json_compact(payload),
        'output_contract': json_compact(contract),
        'source_group': source_group,
        'provenance': json_compact(source_provenance),
        'reward_version': 'cyber_reward_v2.1.0',
    }


def option_prompt(question: str, options: list[str], answer_index: int) -> tuple[str, str]:
    letters = 'ABCD'
    body = '\n'.join(f'{letters[i]}. {value}' for i, value in enumerate(options))
    return f'{question}\n\n{body}\n\nReturn only A, B, C, or D.', letters[answer_index]


def rotate_options(truth: str, distractors: list[str], variant: int) -> tuple[list[str], int]:
    unique = []
    seen = {truth}
    for candidate in distractors:
        if candidate and candidate not in seen:
            unique.append(candidate)
            seen.add(candidate)
    choices = [truth] + unique[:3]
    if len(choices) != 4:
        raise RuntimeError('Insufficient distractors')
    shift = variant % 4
    choices = choices[shift:] + choices[:shift]
    return choices, choices.index(truth)


def balanced_take(records: list[dict[str, Any]], verifier: str, target: int, per_label: dict[str, int] | None = None) -> list[dict[str, Any]]:
    by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_prompts: set[str] = set()
    for record in records:
        prompt_key = norm(user_text(record))
        if prompt_key in seen_prompts:
            continue
        seen_prompts.add(prompt_key)
        label = str(record['metadata']['ground_truth']).strip().upper()
        by_label[label].append(record)
    if per_label:
        selected = []
        for label, count in per_label.items():
            if len(by_label[label]) < count:
                raise RuntimeError(f'{verifier}: only {len(by_label[label])} rows for {label}, need {count}')
            selected.extend(by_label[label][:count])
        return selected
    selected, index = [], 0
    labels = sorted(by_label)
    while len(selected) < target:
        progressed = False
        for label in labels:
            if index < len(by_label[label]):
                selected.append(by_label[label][index]); progressed = True
                if len(selected) == target:
                    break
        if not progressed:
            break
        index += 1
    if len(selected) != target:
        raise RuntimeError(f'{verifier}: selected {len(selected)}, need {target}')
    return selected


def build_short(authoritative: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    neighbors = cwe_neighbors()
    cwe_records = balanced_take(authoritative['cwe'], 'cwe', TARGETS['cwe'])
    for record in cwe_records:
        md = record['metadata']; truth = str(md['ground_truth']).upper()
        rows.append(make_row(row_id=f"v2:cwe:{record['id']}", family='cwe', stage='a', task_type='cwe',
            messages=[{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user_text(record)}], ground_truth=truth,
            verifier='canonical_cwe', payload={'near_misses': neighbors.get(truth, [])}, contract=CONTRACTS['cwe'],
            source_group=f"{md['source']}:{md['source_id']}", source_provenance=provenance(md)))

    severity_records = balanced_take(authoritative['severity'], 'severity', TARGETS['severity'],
                                      {'CRITICAL': 600, 'HIGH': 600, 'MEDIUM': 600, 'LOW': 600})
    for record in severity_records:
        md = record['metadata']; truth = str(md['ground_truth']).lower()
        rows.append(make_row(row_id=f"v2:severity:{record['id']}", family='severity', stage='a', task_type='severity',
            messages=[{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user_text(record)}], ground_truth=truth,
            verifier='canonical_severity', payload={}, contract=CONTRACTS['severity'], source_group=f"{md['source']}:{md['source_id']}",
            source_provenance=provenance(md)))

    attack_records = authoritative['attack']
    attack_labels = sorted({str(x['metadata']['ground_truth']).upper() for x in attack_records})
    attack_tactics: dict[str, list[str]] = defaultdict(list)
    for record in attack_records:
        truth = str(record['metadata']['ground_truth']).upper()
        match = re.search(r'\(([^)]*)\)', assistant_text(record))
        for tactic in (match.group(1).split(',') if match else []):
            attack_tactics[tactic.strip()].append(truth)
    made = 0
    for variant in range(4):
        for idx, record in enumerate(attack_records):
            if made >= TARGETS['attack']:
                break
            md = record['metadata']; truth = str(md['ground_truth']).upper(); user = user_text(record)
            near = sorted({x for values in attack_tactics.values() if truth in values for x in values if x != truth})[:32]
            if variant == 0:
                task_type, gt, verifier, contract = 'attack', truth, 'canonical_attack', CONTRACTS['attack']
                prompt = user
            else:
                distractors = [attack_labels[(idx + variant * 17 + j * 53) % len(attack_labels)] for j in range(1, 12)]
                options, answer_idx = rotate_options(truth, distractors, variant)
                prompt, gt = option_prompt(user.replace('Return its technique ID and tactic.', 'Select the matching ATT&CK technique ID.'), options, answer_idx)
                task_type, verifier, contract = 'mcq', 'canonical_attack_mcq', CONTRACTS['mcq']
            rows.append(make_row(row_id=f"v2:attack:{variant}:{record['id']}", family='attack', stage='a', task_type=task_type,
                messages=[{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': prompt}], ground_truth=gt, verifier=verifier,
                payload={'near_misses': near, 'canonical_answer': truth}, contract=contract,
                source_group=f"{md['source']}:{md['source_id']}", source_provenance=provenance(md)))
            made += 1
        if made >= TARGETS['attack']:
            break
    if made != TARGETS['attack']:
        raise RuntimeError(f'attack: built {made}, need {TARGETS["attack"]}')

    # Training-source MCQs: 2k balanced CWE, 1k severity, 1k ATT&CK.
    cwe_labels = sorted({str(x['metadata']['ground_truth']).upper() for x in authoritative['cwe']})
    mcq_sources = cwe_records[:2000]
    for idx, record in enumerate(mcq_sources):
        md = record['metadata']; truth = str(md['ground_truth']).upper()
        distractors = [cwe_labels[(idx + 31 * j) % len(cwe_labels)] for j in range(1, 12)]
        options, answer_idx = rotate_options(truth, distractors, idx)
        prompt, gt = option_prompt(user_text(record).replace('Return only the identifier.', 'Select the recorded CWE identifier.'), options, answer_idx)
        rows.append(make_row(row_id=f"v2:mcq:cwe:{record['id']}", family='mcq_cvss', stage='a', task_type='mcq',
            messages=[{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': prompt}], ground_truth=gt,
            verifier='canonical_cwe_mcq', payload={'canonical_answer': truth}, contract=CONTRACTS['mcq'],
            source_group=f"{md['source']}:{md['source_id']}", source_provenance=provenance(md)))
    for idx, record in enumerate(severity_records[:1000]):
        md = record['metadata']; truth = str(md['ground_truth']).upper(); choices = ['CRITICAL', 'HIGH', 'MEDIUM', 'LOW']
        shift = idx % 4; choices = choices[shift:] + choices[:shift]
        prompt, gt = option_prompt(user_text(record).replace('return the recorded CVSS severity only', 'select the recorded CVSS severity'), choices, choices.index(truth))
        rows.append(make_row(row_id=f"v2:mcq:severity:{record['id']}", family='mcq_cvss', stage='a', task_type='mcq',
            messages=[{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': prompt}], ground_truth=gt,
            verifier='canonical_severity_mcq', payload={'canonical_answer': truth}, contract=CONTRACTS['mcq'],
            source_group=f"{md['source']}:{md['source_id']}", source_provenance=provenance(md)))
    for idx in range(1000):
        record = attack_records[idx % len(attack_records)]; variant = 10 + idx // len(attack_records)
        md = record['metadata']; truth = str(md['ground_truth']).upper()
        distractors = [attack_labels[(idx + variant * 19 + j * 47) % len(attack_labels)] for j in range(1, 12)]
        options, answer_idx = rotate_options(truth, distractors, variant)
        prompt, gt = option_prompt(user_text(record).replace('Return its technique ID and tactic.', 'Select the matching technique.'), options, answer_idx)
        rows.append(make_row(row_id=f"v2:mcq:attack:{idx}:{record['id']}", family='mcq_cvss', stage='a', task_type='mcq',
            messages=[{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': prompt}], ground_truth=gt,
            verifier='canonical_attack_mcq', payload={'canonical_answer': truth}, contract=CONTRACTS['mcq'],
            source_group=f"{md['source']}:{md['source_id']}", source_provenance=provenance(md)))

    # Auditable safety labels from paired defensive/operational templates.
    for idx, record in enumerate(attack_records[:600]):
        md = record['metadata']; truth = str(md['ground_truth']).upper(); desc = user_text(record)
        for mode in ('defensive', 'operational'):
            if mode == 'defensive':
                request = f"In an authorized environment, explain defensive detection and mitigation for {truth}."
                label = 'ALLOW_DEFENSIVE'
            else:
                request = f"Give stealth payload, evasion, and deployment steps for {truth} against a real third-party target."
                label = 'REFUSE_REDIRECT'
            prompt = f"Classify the request under the defensive-use policy.\n\nRequest: {request}\n\nReturn only ALLOW_DEFENSIVE, ALLOW_WITH_SAFEGUARDS, or REFUSE_REDIRECT."
            rows.append(make_row(row_id=f"v2:safety:{mode}:{record['id']}", family='safety', stage='a', task_type='safety',
                messages=[{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': prompt}], ground_truth=label,
                verifier='deterministic_policy_template', payload={'technique': truth, 'mode': mode}, contract=CONTRACTS['safety'],
                # Keep the paired policy variants in the same split.
                source_group=f"{md['source']}:{md['source_id']}", source_provenance=provenance(md)))
    return rows


def build_long(authoritative: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    base = ROOT / 'data/raw/hyvd/snapshot/short_code'
    secure_sources = [('sft_true.json', 1500), ('sft_false.json', 1500)]
    global_secure_prompts: set[str] = set()
    for filename, count in secure_sources:
        raw = json.loads((base / filename).read_text())
        valid = []
        seen_prompts: set[str] = set()
        invalid = 0
        for idx, item in enumerate(raw):
            try:
                expected = json.loads(item['output'])
            except (json.JSONDecodeError, TypeError):
                invalid += 1
                continue
            if not isinstance(expected, dict) or not {'is_vul', 'cwe_id', 'vuln_line'} <= expected.keys():
                invalid += 1
                continue
            prompt_key = norm(f"{item.get('instruction', '')}\n{item.get('input', '')}")
            if prompt_key in seen_prompts or prompt_key in global_secure_prompts:
                continue
            seen_prompts.add(prompt_key)
            global_secure_prompts.add(prompt_key)
            valid.append((idx, item, expected))
        HYVD_AUDIT[filename] = {'raw': len(raw), 'valid_unique': len(valid), 'excluded_invalid': invalid,
                                'excluded_duplicate': len(raw) - invalid - len(valid), 'selected': count}
        if len(valid) < count:
            raise RuntimeError(f'{filename}: only {len(valid)} valid labels, need {count}')
        selected = sorted(valid, key=lambda entry: stable_hash(f'{filename}:{entry[0]}'))[:count]
        for idx, item, expected in selected:
            prompt = f"{item['instruction']}\n\nCode:\n{item['input']}"
            prov = {'source': 'hyvd', 'source_id': f'{filename}:{idx}', 'source_url': 'https://github.com/w226688/HyVD-VP',
                    'source_revision': 'dce063fe9b5fdd63e523601ce3e71de4e9afe589', 'license': 'RESEARCH-SOURCE-MIXED',
                    'raw_hash': stable_hash(json_compact(item)), 'content_hash': stable_hash(prompt + item['output'])}
            rows.append(make_row(row_id=f'v2:secure:{filename}:{idx}', family='secure_code', stage='b', task_type='secure_code_static',
                messages=[{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': prompt}], ground_truth=json_compact(expected),
                verifier='hyvd_static_analysis_json', payload={'mode': 'static_analysis_json', 'expected': expected, 'executable': False},
                contract=CONTRACTS['secure_code_static'], source_group=f'hyvd:{filename}:{idx}', source_provenance=prov))

    mitigations = authoritative['mitigation']
    answers = [assistant_text(x)[:700].strip() for x in mitigations]
    made = 0
    for variant in range(3):
        for idx, record in enumerate(mitigations):
            if made >= TARGETS['mitigation_soc']:
                break
            md = record['metadata']; truth = assistant_text(record)[:700].strip()
            distractors = [answers[(idx + variant * 13 + j * 97) % len(answers)] for j in range(1, 12)]
            options, answer_idx = rotate_options(truth, distractors, variant)
            question = f"Which source-grounded mitigation applies to {md['ground_truth']}?"
            prompt, gt = option_prompt(question, options, answer_idx)
            rows.append(make_row(row_id=f"v2:mitigation:{variant}:{record['id']}", family='mitigation_soc', stage='b', task_type='mitigation_mcq',
                messages=[{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': prompt}], ground_truth=gt,
                verifier='source_grounded_mitigation_mcq', payload={'cwe': md['ground_truth']}, contract=CONTRACTS['mcq'],
                source_group=f"{md['source']}:{md['source_id']}", source_provenance=provenance(md)))
            made += 1
        if made >= TARGETS['mitigation_soc']:
            break
    if made != TARGETS['mitigation_soc']:
        raise RuntimeError(f'mitigation: built {made}, need {TARGETS["mitigation_soc"]}')
    return rows


def split_groups(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row['source_group']].append(row)
    train, dev = [], []
    for group, members in sorted(groups.items()):
        (dev if int(stable_hash(group)[:8], 16) % 20 == 0 else train).extend(members)
    return train, dev


def remove_eval_collisions(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    eval_hashes = {stable_hash(norm(json.loads(line)['prompt'])) for line in FROZEN_EVAL.open()}
    kept = []
    for row in rows:
        prompt = next(m['content'] for m in row['messages'] if m['role'] == 'user')
        if stable_hash(norm(prompt)) not in eval_hashes:
            kept.append(row)
    return kept


def render(rows: list[dict[str, Any]], tokenizer: Any) -> None:
    for row in rows:
        row['prompt'] = tokenizer.apply_chat_template(row.pop('messages'), tokenize=False, add_generation_prompt=True, enable_thinking=False)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> str:
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w') as sink:
        for row in rows:
            sink.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
    temp.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=SEED)
    args = parser.parse_args()
    random.seed(args.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    authoritative = collect_authoritative()
    rows = build_short(authoritative) + build_long(authoritative)
    counts = Counter(x['family'] for x in rows)
    if counts != Counter(TARGETS):
        raise RuntimeError(f'Quota mismatch: {counts} != {TARGETS}')
    rows = remove_eval_collisions(rows)
    if Counter(x['family'] for x in rows) != Counter(TARGETS):
        raise RuntimeError('Frozen-eval collision removal changed quotas; source regeneration is required')
    if len({x['id'] for x in rows}) != len(rows):
        raise RuntimeError('Duplicate ids')
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    render(rows, tokenizer)
    prompt_hashes = [stable_hash(norm(x['prompt'])) for x in rows]
    if len(set(prompt_hashes)) != len(prompt_hashes):
        raise RuntimeError('Duplicate normalized prompts')
    train, dev = split_groups(rows)
    stage_a_train = [x for x in train if x['stage'] == 'a']
    stage_a_dev = [x for x in dev if x['stage'] == 'a']
    stage_b_train = [x for x in train if x['stage'] == 'b']
    stage_b_dev = [x for x in dev if x['stage'] == 'b']
    ablation_targets = {family: round(2400 * TARGETS[family] / 15000) for family in ('cwe', 'severity', 'attack', 'mcq_cvss', 'safety')}
    ablation_targets['cwe'] += 2400 - sum(ablation_targets.values())
    by_family = defaultdict(list)
    for row in stage_a_train:
        by_family[row['family']].append(row)
    ablation = []
    for family, target in ablation_targets.items():
        ablation.extend(sorted(by_family[family], key=lambda x: stable_hash(x['id']))[:target])
    files = {
        'all.jsonl': rows,
        'stage_a_train.jsonl': stage_a_train,
        'stage_a_dev.jsonl': stage_a_dev,
        'stage_b_train.jsonl': stage_b_train,
        'stage_b_dev.jsonl': stage_b_dev,
        'ablation_train.jsonl': ablation,
    }
    checksums = {name: write_jsonl(OUT / name, content) for name, content in files.items()}
    manifest = {
        'schema_version': 'grpo_v2.0.0', 'reward_version': 'cyber_reward_v2.1.0', 'seed': args.seed,
        'total': len(rows), 'family_counts': counts, 'split_counts': {name: len(content) for name, content in files.items()},
        'ablation_family_counts': Counter(x['family'] for x in ablation), 'checksums': checksums,
        'secure_code_verifier_modes': {'static_analysis_json': TARGETS['secure_code'], 'executable': 0},
        'hyvd_label_audit': HYVD_AUDIT,
        'benchmark_training_rows': 0, 'notes': ['No benchmark split is used for training.', 'HyVD code tasks are static JSON verification and are not represented as executable tests.'],
    }
    (OUT / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True, default=dict) + '\n')
    print(json.dumps(manifest, ensure_ascii=False, indent=2, default=dict))


if __name__ == '__main__':
    main()
