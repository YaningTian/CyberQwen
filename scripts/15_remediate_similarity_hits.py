"""Replace advanced-audit rejects with clean, same-task source records."""
import json, os, re, sys
from collections import Counter, defaultdict
from pathlib import Path

import faiss
import numpy as np
from datasketch import LeanMinHash, MinHash, MinHashLSH
from sentence_transformers import SentenceTransformer

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from cyberqwen.build import (CYBER_KEYWORDS,CYBER_QUOTAS,GENERAL_QUOTAS,KEYWORDS,
    SECRET_RE,EMAIL_RE,SOURCE_PRIORITY,content_text,json_dump,jsonl_read,jsonl_write,
    norm,score,sha_text)

TARGETS={**GENERAL_QUOTAS,**CYBER_QUOTAS}
MODEL="sentence-transformers/all-MiniLM-L6-v2"

def user_prompt(row):return next((m.get("content","") for m in reversed(row.get("messages",[])) if m.get("role")=="user"),"")
def shingles(text,width=5,cap=512):
    toks=re.findall(r"\w+",norm(text));vals=[" ".join(toks[i:i+width]).encode() for i in range(max(1,len(toks)-width+1))]
    if len(vals)>cap:vals=vals[:cap//2]+vals[-cap//2:]
    return vals or [norm(text).encode()]
def minhash(text):
    m=MinHash(num_perm=64,seed=42);m.update_batch(shingles(text));return m
def quality(row):
    users=[m["content"] for m in row["messages"] if m["role"]=="user"]
    if not users:return False
    ans=row["messages"][-1]["content"];minimum=4 if str(row["metadata"].get("verifier","")).startswith("exact_") else 10
    text=content_text(row)
    return 20<=len(users[-1])<=12000 and minimum<=len(ans)<=24000 and not SECRET_RE.search(text) and not (EMAIL_RE.search(text) and row["metadata"]["source"] not in {"nvd","mitre_attack","capec"})

def main():
    final=list(jsonl_read(ROOT/"data/sft/final.jsonl"));reject={r["id"] for r in jsonl_read(ROOT/"data/reports/advanced_similarity_rejects.jsonl")}
    retained=[r for r in final if r["id"] not in reject];selected_ids={r["id"] for r in final};content_hashes={r["metadata"]["content_hash"] for r in retained}
    counts=Counter(r["metadata"]["task"] for r in retained);need={t:n-counts[t] for t,n in TARGETS.items() if counts[t]<n}

    eval_rows=list(jsonl_read(ROOT/"data/eval/frozen_eval.jsonl"));grams=set()
    for r in eval_rows:
        tok=norm(r["prompt"]).split();grams.update(" ".join(tok[i:i+8]) for i in range(max(0,len(tok)-7)))
    def contaminated(text):
        tok=norm(text).split();return any(" ".join(tok[i:i+8]) in grams for i in range(max(0,len(tok)-7)))

    lsh=MinHashLSH(threshold=.85,num_perm=64)
    for r in retained:lsh.insert(r["id"],LeanMinHash(minhash(user_prompt(r))))

    pools=defaultdict(list);seen=set(selected_ids)
    for r in jsonl_read(ROOT/"data/candidates/clean.jsonl"):
        task=r["metadata"]["task"]
        if task in need and r["id"] not in seen and quality(r) and r["metadata"]["content_hash"] not in content_hashes and not contaminated(user_prompt(r)):
            pools[task].append(r);seen.add(r["id"])

    # Add unused canonical records only where clean reserve is too small.
    domains=[("general",ROOT/"data/canonical/general.jsonl",KEYWORDS),("cybersecurity",ROOT/"data/canonical/cyber.jsonl",CYBER_KEYWORDS)]
    for domain,path,mapping in domains:
        needed_tasks=[t for t in need if (t in GENERAL_QUOTAS)==(domain=="general")]
        if not needed_tasks:continue
        for r in jsonl_read(path):
            active=[t for t in needed_tasks if len(pools[t])<max(need[t]*4,2000)]
            if not active:break
            if r["id"] in seen or not quality(r):continue
            current=r["metadata"].get("task","unassigned");text=content_text(r)
            ranked=sorted(active,key=lambda t:(current==t,score(text,t,mapping)),reverse=True)
            if not ranked:continue
            task=ranked[0];strength=(100 if current==task else 0)+score(text,task,mapping)
            if strength<6:continue
            r["metadata"]["task"]=task;r["metadata"]["content_hash"]=sha_text(norm(content_text(r)))
            if r["metadata"]["content_hash"] in content_hashes or contaminated(user_prompt(r)):continue
            pools[task].append(r);seen.add(r["id"])

    candidates=[]
    for task,n in need.items():
        ranked=sorted(pools[task],key=lambda r:(-SOURCE_PRIORITY.get(r["metadata"]["source"],0),-score(content_text(r),task,KEYWORDS if task in GENERAL_QUOTAS else CYBER_KEYWORDS),r["id"]))
        candidates.extend((task,r) for r in ranked[:max(n*4,n+1000)])

    model=SentenceTransformer(MODEL,device="cpu")
    ev=model.encode([r["prompt"] for r in eval_rows],batch_size=512,normalize_embeddings=True,show_progress_bar=True).astype("float32")
    index=faiss.IndexHNSWFlat(ev.shape[1],32,faiss.METRIC_INNER_PRODUCT);index.hnsw.efConstruction=80;index.hnsw.efSearch=64;index.add(ev)
    safe=[]
    for start in range(0,len(candidates),2048):
        batch=candidates[start:start+2048];vec=model.encode([user_prompt(r) for _,r in batch],batch_size=512,normalize_embeddings=True,show_progress_bar=False).astype("float32");scores,_=index.search(vec,1)
        safe.extend((task,r) for (task,r),s in zip(batch,scores[:,0]) if s<.92)

    replacements=[];filled=Counter()
    for task,r in safe:
        if filled[task]>=need[task]:continue
        mh=minhash(user_prompt(r))
        if lsh.query(mh):continue
        lsh.insert(r["id"],LeanMinHash(mh));content_hashes.add(r["metadata"]["content_hash"]);replacements.append(r);filled[task]+=1
    missing={t:n-filled[t] for t,n in need.items() if filled[t]<n}
    if missing:raise SystemExit(f"insufficient clean replacements: {missing}")

    rows=retained+replacements
    import random
    random.Random(42).shuffle(rows);jsonl_write(ROOT/"data/sft/final.jsonl",rows)
    json_dump(ROOT/"data/reports/similarity_remediation_report.json",{"status":"PASS","removed":len(reject),"replacements":len(replacements),"by_task":dict(filled),"thresholds":{"minhash":.85,"embedding":.92}})
    print("removed",len(reject),"replaced",len(replacements),"by_task",dict(filled))

if __name__=="__main__":main()
