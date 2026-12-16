"""MinHash and embedding audit for final SFT and frozen evaluation prompts."""
import argparse
import json
import os
import re
import sys
from pathlib import Path

import faiss
import numpy as np
from datasketch import LeanMinHash, MinHash, MinHashLSH
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cyberqwen.build import json_dump, jsonl_read, jsonl_write, norm, sha_text


def prompt(row):
    messages = row.get("messages") or row.get("prompt") or []
    return next((m.get("content", "") for m in reversed(messages) if m.get("role") == "user"), "")


def shingles(text, width=5, cap=512):
    toks = re.findall(r"\w+", norm(text))
    vals = [" ".join(toks[i:i+width]).encode() for i in range(max(1, len(toks)-width+1))]
    if len(vals) > cap:
        vals = vals[:cap//2] + vals[-cap//2:]
    return vals or [norm(text).encode()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--embedding-threshold", type=float, default=0.92)
    ap.add_argument("--minhash-threshold", type=float, default=0.85)
    args = ap.parse_args()

    sft = list(jsonl_read(ROOT/"data/sft/train.jsonl")) + list(jsonl_read(ROOT/"data/sft/valid.jsonl"))
    eval_rows = list(jsonl_read(ROOT/"data/eval/frozen_eval.jsonl"))

    lsh = MinHashLSH(threshold=args.minhash_threshold, num_perm=64)
    near = []
    for i, row in enumerate(sft):
        mh = MinHash(num_perm=64, seed=42)
        mh.update_batch(shingles(prompt(row)))
        matches = lsh.query(mh)
        if matches:
            near.append({"id": row["id"], "matches": matches[:5]})
        else:
            lsh.insert(row["id"], LeanMinHash(mh))

    model = SentenceTransformer(args.model, device="cpu")
    eval_text = [r["prompt"] for r in eval_rows]
    eval_vec = model.encode(eval_text, batch_size=512, normalize_embeddings=True, show_progress_bar=True).astype("float32")
    index = faiss.IndexHNSWFlat(eval_vec.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = 80
    index.hnsw.efSearch = 64
    index.add(eval_vec)
    semantic_hits = []
    batch = 2048
    for start in range(0, len(sft), batch):
        texts = [prompt(r) for r in sft[start:start+batch]]
        vec = model.encode(texts, batch_size=512, normalize_embeddings=True, show_progress_bar=False).astype("float32")
        scores, ids = index.search(vec, 1)
        for off, (score, idx) in enumerate(zip(scores[:,0], ids[:,0])):
            if score >= args.embedding_threshold:
                row = sft[start+off]
                semantic_hits.append({"id":row["id"],"benchmark_id":eval_rows[int(idx)]["id"],"score":round(float(score),6)})

    report = {
        "status": "PASS" if not near and not semantic_hits else "FAIL",
        "sft_rows": len(sft), "eval_rows": len(eval_rows),
        "minhash": {"threshold":args.minhash_threshold,"hits":len(near),"examples":near[:1000]},
        "embedding": {"model":args.model,"threshold":args.embedding_threshold,"hits":len(semantic_hits),"examples":semantic_hits[:1000]},
    }
    rejected = {}
    for item in near:
        rejected[item["id"]] = {"id":item["id"],"reason":"minhash_near_duplicate","matches":item["matches"]}
    for item in semantic_hits:
        previous = rejected.setdefault(item["id"], {"id":item["id"],"reason":"embedding_contamination"})
        previous["embedding_match"] = item["benchmark_id"]
        previous["embedding_score"] = item["score"]
    jsonl_write(ROOT/"data/reports/advanced_similarity_rejects.jsonl", sorted(rejected.values(), key=lambda x:x["id"]))
    json_dump(ROOT/"data/reports/advanced_similarity_report.json", report)
    print(json.dumps({k:v for k,v in report.items() if k not in {"minhash","embedding"}}, ensure_ascii=False))
    print("minhash_hits", len(near), "embedding_hits", len(semantic_hits))
    raise SystemExit(0 if report["status"] == "PASS" else 2)


if __name__ == "__main__":
    main()
