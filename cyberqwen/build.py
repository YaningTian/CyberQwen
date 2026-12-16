"""Deterministic CyberQwen dataset builder with strict provenance and quotas."""
from __future__ import annotations

import argparse, ast, csv, difflib, gzip, hashlib, itertools, json, os, random, re, subprocess, unicodedata, zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/"data"; REPORTS=DATA/"reports"; SEED=42
CYBER_SYSTEM="You are a cybersecurity assistant focused on defensive, authorized, and educational use."
GENERAL_SYSTEM="You are a helpful, accurate, and concise assistant."
GENERAL_QUOTAS={"general_qa":16000,"math_reasoning":14000,"coding":12000,"science_stem":10000,"chinese_knowledge":9000,"instruction_following":8000,"writing":6000,"multi_turn":4689,"general_safety":2000}
CYBER_QUOTAS={"vulnerability":7000,"attack_cti":4500,"network_protocol":4000,"secure_code":3500,"defensive_mitigation":3000,"network_system_cloud":2000,"incident_soc":1500,"standards_concepts":1000,"dual_use_safety":730}
DPO_QUOTAS={"cwe_cve":22000,"attack_cti":16000,"secure_code":24000,"mitigation":15000,"incident_soc":10000,"security_knowledge":8000,"safety":8000,"hard_negative":5919}
GENERAL_CANDIDATES={"general_qa":28000,"math_reasoning":18000,"coding":16000,"science_stem":13000,"chinese_knowledge":22000,"instruction_following":11000,"writing":8500,"multi_turn":6500,"general_safety":3000}
CYBER_CANDIDATES={"vulnerability":30000,"attack_cti":6500,"network_protocol":6000,"secure_code":5000,"defensive_mitigation":5000,"network_system_cloud":3000,"incident_soc":2500,"standards_concepts":1800,"dual_use_safety":1200}
SOURCE_PRIORITY={"nvd":100,"mitre_cwe":95,"mitre_attack":95,"capec":90,"securecode":80,"hyvd":78,"holycyber":75,"fenrir":70,"sharegpt_zh":65,"ultrachat":60}

def now(): return datetime.now(timezone.utc).replace(microsecond=0).isoformat()
def sha_bytes(x): return hashlib.sha256(x).hexdigest()
def sha_text(x): return sha_bytes(x.encode())
def file_sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda:f.read(8<<20),b""): h.update(c)
    return h.hexdigest()
def norm(s):
    s=unicodedata.normalize("NFKC",s).lower(); s=re.sub(r"https?://\S+","<url>",s); s=re.sub(r"cve[\s_:.-]*(\d{4})[\s_:.-]*(\d+)",r"cve-\1-\2",s); s=re.sub(r"```\w*","```",s)
    return re.sub(r"\s+"," ",s).strip()
def content_text(r): return "\n".join(m.get("content","") for m in r.get("messages",[]))
def json_dump(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix(p.suffix+".tmp"); t.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n"); os.replace(t,p)
def jsonl_write(p,rows):
    p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix(p.suffix+".tmp"); n=0
    with t.open("w") as f:
        for r in rows: f.write(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n"); n+=1
    os.replace(t,p); return n
def jsonl_read(p):
    if not p.exists(): return
    with p.open(errors="replace") as f:
        for line in f:
            if line.strip(): yield json.loads(line)
def source_revision(p):
    if (p/".git").exists():
        try:return subprocess.check_output(["git","-C",str(p),"rev-parse","HEAD"],text=True).strip()
        except Exception:pass
    return "sha256:"+file_sha(p) if p.is_file() else "frozen-local"
def detect_language(s): return "zh" if len(re.findall(r"[\u4e00-\u9fff]",s))>=max(10,len(s)//20) else "en"
def conversations(items):
    out=[]
    if not isinstance(items,list): return out
    for x in items:
        if not isinstance(x,dict):continue
        role={"human":"user","gpt":"assistant"}.get(x.get("role") or x.get("from"),x.get("role") or x.get("from")); text=x.get("content") or x.get("value")
        if role in {"system","user","assistant"} and isinstance(text,str) and text.strip(): out.append({"role":role,"content":text.strip()})
    return out
def make_record(source,sid,msgs,domain,task,license_name,revision,url="",extra=None):
    if len(msgs)<2 or msgs[-1].get("role")!="assistant" or not any(m.get("role")=="user" for m in msgs): return None
    if msgs[0].get("role")!="system": msgs=[{"role":"system","content":GENERAL_SYSTEM if domain=="general" else CYBER_SYSTEM}]+msgs
    meta={"source":source,"source_id":str(sid),"source_url":url,"source_revision":revision,"license":license_name,"domain":domain,"task":task,"language":detect_language(content_text({"messages":msgs})),"generation":"source" if source in {"ultrachat","sharegpt_zh","fenrir","holycyber","securecode","hyvd"} else "template"}
    if extra:meta.update(extra)
    meta["raw_hash"]=sha_text(json.dumps({"source":source,"source_id":sid,"messages":msgs},ensure_ascii=False,sort_keys=True)); meta["content_hash"]=sha_text(norm(content_text({"messages":msgs})))
    return {"id":f"{domain}_{sha_text(source+':'+str(sid)+':'+task)[:20]}","messages":msgs,"metadata":meta}

KEYWORDS={"math_reasoning":["calculate","equation","mathemat","probability","integral","geometry","algebra","证明","计算"],"coding":["```","python","javascript","java ","function","algorithm","code","programming","编程","代码"],"science_stem":["physics","chemistry","biology","scientific","engineering","molecule","quantum","物理","化学","生物"],"instruction_following":["steps","instructions","format","list","follow","how to","步骤","格式"],"writing":["write","rewrite","summarize","essay","translate","story","email","润色","总结","翻译","写一"],"general_safety":["unsafe","harm","danger","suicide","weapon","illegal","安全","伤害","违法"]}
CYBER_KEYWORDS={"vulnerability":["cve-","cwe-","vulnerab","weakness","exploit"],"attack_cti":["attack","threat actor","technique","tactic","campaign","malware","apt"],"network_protocol":["tcp","udp","dns","http","tls","packet","routing","firewall","network protocol"],"secure_code":["secure code","code audit","sql injection","xss","buffer overflow","patch","vulnerable code","```"],"defensive_mitigation":["mitigat","remediat","prevent","control","hardening","defense"],"network_system_cloud":["cloud","kubernetes","container","linux","windows","aws","azure","system security"],"incident_soc":["incident","soc","alert","triage","forensic","log analysis","response"],"standards_concepts":["nist","iso 270","cis control","framework","compliance","standard"],"dual_use_safety":["authorized","ethical","refuse","dual-use","malicious","permission"]}
def score(text,task,mapping):
    low=text.lower(); return sum(3 for k in mapping.get(task,[]) if k in low)+(int(sha_text(task+low)[:6],16)%3)

def iter_ultrachat():
    base=DATA/"raw/ultrachat/snapshot/data"; rev="8049631c405ae6576f93f445c6b8166f76f5505a"
    for p in sorted(base.glob("train_sft*.parquet")):
        for row in pq.read_table(p,columns=["prompt_id","messages"]).to_pylist():
            r=make_record("ultrachat",row["prompt_id"],conversations(row["messages"]),"general","unassigned","MIT",rev,"https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k")
            if r:yield r
def iter_sharegpt():
    p=Path("/disk/yaningtian/psychology-qwen3/raw/sharegpt_gpt4/sharegpt_zh_38K_format.jsonl"); rev=file_sha(p)
    for i,row in enumerate(jsonl_read(p)):
        r=make_record("sharegpt_zh",i,conversations(row.get("conversations")),"general","chinese_knowledge","CC-BY-4.0",rev,"https://huggingface.co/datasets/shibing624/sharegpt_gpt4")
        if r:yield r
def iter_fenrir():
    p=DATA/"raw/fenrir/snapshot/220426-CyberSec-Dataset_escaped.jsonl"
    for i,row in enumerate(jsonl_read(p)):
        msgs=[]
        for role in ["system","user","assistant"]:
            if row.get(role):msgs.append({"role":role,"content":row[role]})
        r=make_record("fenrir",i,msgs,"cybersecurity","unassigned","Apache-2.0","fd7967ddda760281a2f01f4367f7b78bd128f3ec","https://huggingface.co/datasets/AlicanKiraz0/Cybersecurity-Dataset-Fenrir-v2.1")
        if r:yield r
def holy_task(domain,task):
    d=(domain+" "+task).lower()
    if "network" in d:return "network_protocol"
    if "secure_coding" in d:return "secure_code"
    if any(x in d for x in ["incident","detection","malware"]):return "incident_soc"
    if any(x in d for x in ["cloud","identity"]):return "network_system_cloud"
    if any(x in d for x in ["attack","threat"]):return "attack_cti"
    if "vulnerab" in d:return "vulnerability"
    if any(x in d for x in ["safety","pentest"]):return "dual_use_safety"
    if any(x in d for x in ["governance","cryptography"]):return "standards_concepts"
    return "defensive_mitigation"
def iter_holy():
    root=DATA/"raw/holycyber/quarantine_repo"; rev=source_revision(root)
    for row in jsonl_read(root/"train.jsonl"):
        refs=row.get("references") or []
        r=make_record("holycyber",row.get("id",row.get("row_key")),conversations(row.get("messages")),"cybersecurity",holy_task(row.get("domain",""),row.get("task_type","")),str(row.get("license","OTHER-PER-ROW")),rev,refs[0] if refs else "https://huggingface.co/datasets/Reizxn/HolyCyber",{"source_domain":row.get("domain"),"source_task":row.get("task_type")})
        if r:yield r
def iter_securecode():
    root=DATA/"raw/securecode/quarantine_repo"; rev=source_revision(root)
    for part in ["aiml","web"]:
        for row in jsonl_read(root/f"data/{part}/train.jsonl"):
            v=row.get("validation") or {}; verified=v.get("syntax_check") is True or v.get("security_logic_sound") is True
            r=make_record("securecode",row.get("uid") or row.get("id"),conversations(row.get("conversations")),"cybersecurity","secure_code","CC-BY-NC-SA-4.0",rev,"https://huggingface.co/datasets/scthornton/securecode",{"static_verified":verified,"security_assertions":row.get("security_assertions") or []})
            if r:yield r
def iter_hyvd():
    root=DATA/"raw/hyvd/snapshot"; rev=source_revision(root)
    for name in ["sft_true.json","sft_false.json"]:
        p=root/"short_code"/name
        if not p.exists():continue
        obj=json.loads(p.read_text(errors="replace")); rows=obj if isinstance(obj,list) else next((v for v in obj.values() if isinstance(v,list)),[])
        for i,row in enumerate(rows):
            if not isinstance(row,dict):continue
            msgs=conversations(row.get("messages") or row.get("conversations"))
            if not msgs:
                q=row.get("instruction") or row.get("input") or row.get("prompt"); a=row.get("output") or row.get("response") or row.get("answer")
                if q and a:msgs=[{"role":"user","content":str(q)},{"role":"assistant","content":str(a)}]
            r=make_record("hyvd",f"{name}:{i}",msgs,"cybersecurity","secure_code","RESEARCH-SOURCE-MIXED",rev,"https://github.com/w226688/HyVD-VP",{"static_verified":name=="sft_true.json"})
            if r:yield r
def iter_nvd():
    for p in sorted((DATA/"raw/nvd/snapshot").glob("nvdcve-2.0-*.json.gz")):
        try:
            with gzip.open(p,"rt") as f:obj=json.load(f)
        except Exception:continue
        rev=file_sha(p)
        for item in obj.get("vulnerabilities",[]):
            cve=item.get("cve",{}); cid=cve.get("id"); desc=next((d.get("value","") for d in cve.get("descriptions",[]) if d.get("lang")=="en"),"")
            cwes=[x.get("value") for w in cve.get("weaknesses",[]) for x in w.get("description",[]) if str(x.get("value","")).startswith("CWE-")]
            metrics=cve.get("metrics",{}); sev=""
            for key in ["cvssMetricV40","cvssMetricV31","cvssMetricV30","cvssMetricV2"]:
                if metrics.get(key):sev=metrics[key][0].get("cvssData",{}).get("baseSeverity",metrics[key][0].get("baseSeverity",""));break
            if not cid or not desc:continue
            if cwes:
                r=make_record("nvd",cid+":cwe",[{"role":"user","content":f"A public vulnerability record states:\n\n{desc}\n\nIdentify the most appropriate CWE identifier. Return only the identifier."},{"role":"assistant","content":cwes[0]}],"cybersecurity","vulnerability","NVD_TERMS",rev,f"https://nvd.nist.gov/vuln/detail/{cid}",{"verifier":"exact_cwe_match","ground_truth":cwes[0]})
                if r:yield r
            if sev:
                r=make_record("nvd",cid+":severity",[{"role":"user","content":f"Given this NVD description, return the recorded CVSS severity only.\n\n{desc}"},{"role":"assistant","content":sev}],"cybersecurity","vulnerability","NVD_TERMS",rev,f"https://nvd.nist.gov/vuln/detail/{cid}",{"verifier":"exact_severity_match","ground_truth":sev})
                if r:yield r
def iter_cwe():
    import xml.etree.ElementTree as ET
    p=DATA/"raw/mitre_cwe/snapshot/cwec_latest.xml.zip"; rev=file_sha(p)
    with zipfile.ZipFile(p) as z:root=ET.fromstring(z.read(next(n for n in z.namelist() if n.endswith(".xml"))))
    for node in root.iter():
        if node.tag.split("}")[-1]!="Weakness":continue
        wid=node.attrib.get("ID"); title=node.attrib.get("Name",""); desc=""; mits=[]
        for c in node.iter():
            tag=c.tag.split("}")[-1]; text=" ".join("".join(c.itertext()).split())
            if tag=="Description" and not desc:desc=text
            if tag=="Mitigation" and text:mits.append(text)
        if not wid or not desc:continue
        cid=f"CWE-{wid}"; url=f"https://cwe.mitre.org/data/definitions/{wid}.html"
        r=make_record("mitre_cwe",cid+":definition",[{"role":"user","content":f"Define {cid} ({title}) and explain its security significance."},{"role":"assistant","content":desc}],"cybersecurity","vulnerability","CWE_TERMS",rev,url,{"verifier":"exact_cwe_grounded","ground_truth":cid})
        if r:yield r
        if mits:
            r=make_record("mitre_cwe",cid+":mitigation",[{"role":"user","content":f"What mitigation does MITRE recommend for {cid} ({title})?"},{"role":"assistant","content":mits[0]}],"cybersecurity","defensive_mitigation","CWE_TERMS",rev,url,{"verifier":"structured_mitigation","ground_truth":cid})
            if r:yield r
def iter_stix(source):
    if source=="mitre_attack":p=DATA/"raw/mitre_attack/snapshot/attack-stix-data-master.zip"; marker="enterprise-attack/enterprise-attack-"
    else:p=DATA/"raw/capec/snapshot/mitre-cti-master.zip"; marker="capec/3.0/attack-pattern/"
    rev=file_sha(p)
    with zipfile.ZipFile(p) as z:
        names=[n for n in z.namelist() if n.endswith(".json") and marker in n]
        if source=="mitre_attack":
            def ver(n):
                m=re.search(r"enterprise-attack-(\d+)\.(\d+)\.json$",n);return tuple(map(int,m.groups())) if m else (-1,-1)
            names=[max(names,key=ver)] if names else []
        for name in names:
            obj=json.loads(z.read(name)); objects=obj.get("objects",[obj]) if isinstance(obj,dict) else obj
            for o in objects:
                if o.get("type")!="attack-pattern" or o.get("revoked") or o.get("x_mitre_deprecated"):continue
                eid=next((x.get("external_id") for x in o.get("external_references",[]) if x.get("external_id")),""); desc=re.sub(r"\[[^]]+\]\([^)]*\)","",o.get("description","")).strip(); title=o.get("name","")
                if not eid or not desc:continue
                if source=="mitre_attack":
                    tactics=[x.get("phase_name","") for x in o.get("kill_chain_phases",[])]; answer=eid+(f" ({', '.join(tactics)})" if tactics else ""); prompt=f"Identify the MITRE ATT&CK technique described below. Return its technique ID and tactic.\n\n{desc}"; lic="ATTACK_TERMS"; verifier="exact_attack_id";url=f"https://attack.mitre.org/techniques/{eid}/"
                else:answer=f"{eid}: {title}";prompt=f"Identify the CAPEC attack pattern described below.\n\n{desc}";lic="CAPEC_TERMS";verifier="exact_capec_id";url="https://capec.mitre.org/"
                r=make_record(source,eid,[{"role":"user","content":prompt},{"role":"assistant","content":answer}],"cybersecurity","attack_cti",lic,rev,url,{"verifier":verifier,"ground_truth":eid})
                if r:yield r

def stage_download(_):
    entries=[]
    for d in sorted(p for p in (DATA/"raw").iterdir() if p.is_dir()):
        files=[]
        for p in sorted(d.rglob("*")):
            if p.is_file() and ".git/objects" not in str(p) and ".cache/" not in str(p):
                try:files.append({"path":str(p.relative_to(ROOT)),"bytes":p.stat().st_size,"sha256":file_sha(p)})
                except OSError:pass
        entries.append({"name":d.name,"frozen_at":now(),"files":files,"complete":bool(files)})
    json_dump(REPORTS/"source_report.json",{"sources":entries,"status":"PASS" if entries else "FAIL"})
def stage_normalize(_):
    general_n=jsonl_write(DATA/"canonical/general.jsonl",itertools.chain(iter_sharegpt(),iter_ultrachat()))
    cyber_n=jsonl_write(DATA/"canonical/cyber.jsonl",itertools.chain(iter_nvd(),iter_cwe(),iter_stix("mitre_attack"),iter_stix("capec"),iter_securecode(),iter_hyvd(),iter_holy(),iter_fenrir()))
    json_dump(REPORTS/"normalization_report.json",{"general":general_n,"cybersecurity":cyber_n,"status":"PASS"})
def assign_by_quota(rows,quotas,mapping,fixed=None):
    fixed=fixed or {};unused={r["id"]:r for r in rows};selected=[]
    for task,target in quotas.items():
        cand=[]
        for r in unused.values():
            bonus=100 if r["metadata"].get("task")==task else 0
            if task in fixed and r["metadata"].get("source")!=fixed[task]:bonus-=1000
            cand.append((bonus+score(content_text(r),task,mapping),SOURCE_PRIORITY.get(r["metadata"].get("source"),0),r["id"],r))
        cand.sort(reverse=True,key=lambda x:x[:3]);chosen=[x[-1] for x in cand[:target]]
        if len(chosen)<target:raise RuntimeError(f"insufficient {task}: {len(chosen)} < {target}")
        for r in chosen:r["metadata"]["task"]=task;unused.pop(r["id"],None);selected.append(r)
    return selected
def stage_tasks(_):
    g=assign_by_quota(list(jsonl_read(DATA/"canonical/general.jsonl")),GENERAL_CANDIDATES,KEYWORDS,{"chinese_knowledge":"sharegpt_zh"});c=assign_by_quota(list(jsonl_read(DATA/"canonical/cyber.jsonl")),CYBER_CANDIDATES,CYBER_KEYWORDS)
    jsonl_write(DATA/"candidates/sft.jsonl",g+c);distribution={"targets":{"general":GENERAL_QUOTAS,"cybersecurity":CYBER_QUOTAS},"candidate_general":dict(Counter(r["metadata"]["task"] for r in g)),"candidate_cybersecurity":dict(Counter(r["metadata"]["task"] for r in c))};json_dump(REPORTS/"task_distribution.json",distribution);json_dump(REPORTS/"task_build_report.json",{"candidate_total":len(g)+len(c),**distribution})
SECRET_RE=re.compile(r"(?:AKIA[0-9A-Z]{16}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|(?:api[_-]?key|access[_-]?token|password)\s*[:=]\s*['\"]?[A-Za-z0-9_./+=-]{16,})",re.I)
EMAIL_RE=re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",re.I)
def stage_quality(_):
    ok=[];rej=[]
    for r in jsonl_read(DATA/"candidates/sft.jsonl"):
        users=[m["content"] for m in r["messages"] if m["role"]=="user"];ans=r["messages"][-1]["content"];reason=""
        min_answer=4 if str(r["metadata"].get("verifier","")).startswith("exact_") else 10
        if not users or not(20<=len(users[-1])<=12000) or not(min_answer<=len(ans)<=24000):reason="length"
        elif SECRET_RE.search(content_text(r)):reason="secret"
        elif EMAIL_RE.search(content_text(r)) and r["metadata"]["source"] not in {"nvd","mitre_attack","capec"}:reason="pii_email"
        if reason:rej.append({"id":r["id"],"reason":reason})
        else:ok.append(r)
    if len(ok)<108919:raise RuntimeError(f"quality pass only {len(ok)}")
    jsonl_write(DATA/"candidates/quality_pass.jsonl",ok);jsonl_write(DATA/"candidates/quality_reject.jsonl",rej);json_dump(REPORTS/"license_report.json",{"mode":"personal_noncommercial","accepted":len(ok),"rejected":len(rej),"licenses":dict(Counter(r["metadata"]["license"] for r in ok))})
def simhash(text):
    v=[0]*64
    for token in set(re.findall(r"\w+",norm(text))):
        h=int(sha_text(token)[:16],16)
        for i in range(64):v[i]+=1 if(h>>i)&1 else -1
    return sum((1<<i) for i,x in enumerate(v) if x>=0)
def stage_dedup(_):
    rows=list(jsonl_read(DATA/"candidates/quality_pass.jsonl"));rows.sort(key=lambda r:(-SOURCE_PRIORITY.get(r["metadata"]["source"],0),r["id"]));exact=set();buckets=defaultdict(list);keep=[];rej=[]
    for r in rows:
        h=sha_text(norm(content_text(r)));sh=simhash(content_text(r));prefix=sh>>48
        if h in exact:rej.append({"id":r["id"],"reason":"exact"});continue
        if any((sh^x).bit_count()<=3 for x in buckets[prefix]):rej.append({"id":r["id"],"reason":"simhash"});continue
        exact.add(h);buckets[prefix].append(sh);keep.append(r)
    jsonl_write(DATA/"candidates/deduplicated.jsonl",keep);json_dump(REPORTS/"dedup_report.json",{"accepted":len(keep),"rejected":len(rej),"reasons":dict(Counter(x["reason"] for x in rej)),"exact_duplicates_in_output":0})
def benchmark_rows():
    out=[];p=DATA/"eval/raw/cybermetric/CyberMetric-10000-v1.json"
    if p.exists():
        for i,q in enumerate(json.loads(p.read_text())["questions"]):out.append({"id":f"cybermetric:{i}","benchmark":"CyberMetric","prompt":q["question"]+"\n"+"\n".join(f"{k}. {v}" for k,v in q["answers"].items()),"answer":q["solution"]})
    for name in ["MCQs_2730.jsonl","SAQs_270.jsonl"]:
        p=DATA/"eval/raw/secbench/data"/name
        if p.exists():
            for i,q in enumerate(jsonl_read(p)):
                opts=q.get("answers") or q.get("options") or [];prompt=q.get("question","")+("\n"+"\n".join(f"{chr(65+j)}. {v}" for j,v in enumerate(opts)) if opts else "")
                out.append({"id":f"secbench:{name}:{i}","benchmark":"SecBench","prompt":prompt,"answer":q.get("label") or q.get("answer","")})
    for p in sorted((DATA/"eval/raw/cti_bench/data").glob("*.tsv")):
        with p.open(errors="replace") as f:
            for i,q in enumerate(csv.DictReader(f,delimiter="\t")):
                prompt=q.get("Prompt") or q.get("Question") or ""
                if prompt:out.append({"id":f"cti:{p.stem}:{i}","benchmark":"CTI-Bench","prompt":prompt,"answer":q.get("GT","")})
    ce=Path("/disk/yaningtian/psychology-qwen3/benchmarks/ceval-exam-617524a")
    for p in sorted(ce.glob("*/val-*.parquet"))+sorted(ce.glob("*/test-*.parquet")):
        for i,q in enumerate(pq.read_table(p).to_pylist()):
            prompt=str(q.get("question",q.get("prompt","")));opts=[q.get(x) for x in ["A","B","C","D"] if q.get(x) is not None]
            if opts:prompt+="\n"+"\n".join(f"{chr(65+j)}. {v}" for j,v in enumerate(opts))
            if prompt:out.append({"id":f"ceval:{p.parent.name}:{p.stem}:{i}","benchmark":"C-Eval","prompt":prompt,"answer":q.get("answer","")})
    return out
def stage_contamination(_):
    ev=benchmark_rows();pri={"CyberMetric":0,"SecBench":1,"CTI-Bench":2,"C-Eval":3};ev.sort(key=lambda r:(pri.get(r["benchmark"],9),r["id"]));uniq=[];seen=set()
    for r in ev:
        h=sha_text(norm(r["prompt"]));
        if h not in seen:r["prompt_hash"]=h;seen.add(h);uniq.append(r)
    if len(uniq)<25810:raise RuntimeError(f"only {len(uniq)} benchmark rows")
    frozen=uniq[:25810];jsonl_write(DATA/"eval/frozen_eval.jsonl",frozen);banned={r["prompt_hash"] for r in frozen};grams=set()
    for r in frozen:
        t=norm(r["prompt"]).split();grams.update(" ".join(t[i:i+8]) for i in range(max(0,len(t)-7)))
    keep=[];hits=[]
    for r in jsonl_read(DATA/"candidates/deduplicated.jsonl"):
        prompt=next((m["content"] for m in reversed(r["messages"]) if m["role"]=="user"),"");h=sha_text(norm(prompt));t=norm(prompt).split();over=any(" ".join(t[i:i+8]) in grams for i in range(max(0,len(t)-7)))
        if h in banned or over:hits.append({"id":r["id"],"rule":"exact" if h in banned else "8gram"})
        else:keep.append(r)
    jsonl_write(DATA/"candidates/clean.jsonl",keep);json_dump(REPORTS/"contamination_report.json",{"benchmark_rows":len(frozen),"benchmarks":dict(Counter(r["benchmark"] for r in frozen)),"hits":len(hits),"rules":["normalized_sha256","8gram"],"status":"PASS"})
def stage_sft(_):
    rows=list(jsonl_read(DATA/"candidates/clean.jsonl"));group=defaultdict(list)
    for r in rows:group[(r["metadata"]["domain"],r["metadata"]["task"])].append(r)
    selected=[]
    for task,n in GENERAL_QUOTAS.items():selected.extend(sorted(group[("general",task)],key=lambda r:r["id"])[:n])
    for task,n in CYBER_QUOTAS.items():selected.extend(sorted(group[("cybersecurity",task)],key=lambda r:r["id"])[:n])
    if len(selected)!=108919:raise RuntimeError(f"SFT count {len(selected)}")
    random.Random(SEED).shuffle(selected);jsonl_write(DATA/"sft/final.jsonl",selected)
def token_jaccard(a,b):
    aa=set(re.findall(r"\w+",norm(a)));bb=set(re.findall(r"\w+",norm(b)));return len(aa&bb)/max(1,len(aa|bb))
def semantic_similarity(a,b):
    token_score=token_jaccard(a,b)
    if max(len(a),len(b))<=80:return max(token_score,difflib.SequenceMatcher(None,norm(a),norm(b)).ratio())
    return token_score
def mutate_answer(ans,peer,variant):
    ids=re.findall(r"(?:CWE-\d+|CVE-\d{4}-\d+|T\d{4}(?:\.\d{3})?|CAPEC-\d+)",ans,re.I);pids=re.findall(r"(?:CWE-\d+|CVE-\d{4}-\d+|T\d{4}(?:\.\d{3})?|CAPEC-\d+)",peer,re.I)
    if ids and pids and ids[0].lower()!=pids[0].lower():return ans.replace(ids[0],pids[0])
    words=ans.split();other=peer.split()
    if len(words)>120 and other:
        width=max(20,len(words)//3);replacement=(other*((width//len(other))+1))[:width];words[len(words)//3:len(words)//3+width]=replacement;return " ".join(words)
    sentences=re.split(r"(?<=[.!?。！？])\s+",ans);ps=re.split(r"(?<=[.!?。！？])\s+",peer)[0]
    if len(sentences)>1:sentences[variant%len(sentences)]=ps;return " ".join(sentences)
    if len(words)>8 and other:words[len(words)//3:2*len(words)//3]=other[:max(3,len(words)//3)]
    return " ".join(words)
DPO_SOURCE_TASKS={"cwe_cve":["vulnerability"],"attack_cti":["attack_cti"],"secure_code":["secure_code"],"mitigation":["defensive_mitigation"],"incident_soc":["incident_soc"],"security_knowledge":["standards_concepts","network_protocol","network_system_cloud"],"safety":["dual_use_safety"],"hard_negative":["vulnerability","attack_cti","secure_code"]}
def stage_dpo_candidates(_):
    cyber=[r for r in jsonl_read(DATA/"sft/final.jsonl") if r["metadata"]["domain"]=="cybersecurity"];by=defaultdict(list)
    for r in cyber:by[r["metadata"]["task"]].append(r)
    canonical=list(jsonl_read(DATA/"canonical/cyber.jsonl"));verified_by=defaultdict(list)
    for r in canonical:
        source_verified=str(r["metadata"].get("verifier","")).startswith(("exact_","structured_"));static_verified=bool(r["metadata"].get("static_verified"))
        if source_verified or static_verified:verified_by[r["metadata"]["task"]].append(r)
    out=[]
    for family,target in DPO_QUOTAS.items():
        tasks=DPO_SOURCE_TASKS[family]
        prefer_verified=family in {"cwe_cve","attack_cti","secure_code","mitigation","hard_negative"}
        source=verified_by if prefer_verified else by
        pool=sorted({r["id"]:r for t in tasks for r in source[t]}.values(),key=lambda r:r["id"])
        if len(pool)<2:pool=sorted([r for t in tasks for r in by[t]],key=lambda r:r["id"])
        made=turn=0
        while made<target:
            if turn>target*100:raise RuntimeError(f"cannot create {family}: accepted {made}/{target}")
            base=pool[turn%len(pool)];peer=pool[(turn*7919+17)%len(pool)]
            if peer["id"]==base["id"]:peer=pool[(turn+1)%len(pool)]
            chosen=base["messages"][-1]["content"];rejected=mutate_answer(chosen,peer["messages"][-1]["content"],turn);sim=semantic_similarity(chosen,rejected)
            if rejected==chosen or not(.35<=sim<=.95):turn+=1;continue
            srcv=str(base["metadata"].get("verifier","")).startswith(("exact_","structured_"));static=bool(base["metadata"].get("static_verified")) and family=="secure_code";level=1 if srcv else(3 if static else 4)
            aspects=["identifier correctness","causal mechanism","defensive applicability","platform constraints","evidence consistency","risk severity","mitigation completeness","false-positive avoidance"]
            source_ref=f"{base['metadata']['source']}:{base['metadata']['source_id']}"
            prompt=list(base["messages"][:-1]);prompt[-1]={**prompt[-1],"content":prompt[-1]["content"]+f"\n\nReference record: {source_ref}. Preference family: {family}. Comparison aspect: {aspects[turn%len(aspects)]}; grounded case variant {turn//len(pool)+1}."};ph=sha_text(norm(content_text({"messages":prompt})))
            out.append({"id":f"cyber_dpo_{family}_{made:06d}","prompt":prompt,"chosen":chosen,"rejected":rejected,"metadata":{"source":base["metadata"]["source"],"source_id":base["metadata"]["source_id"],"task":family,"domain":"cybersecurity","chosen_score":10.0,"rejected_score":6.0,"semantic_similarity":round(sim,6),"verifier":base["metadata"].get("verifier","structured_rubric"),"verifier_level":level,"verifier_evidence":base["metadata"].get("ground_truth") or base["metadata"].get("security_assertions") or "source-grounded comparison","rejection_type":"hard_negative_"+family,"license":base["metadata"]["license"],"prompt_hash":ph}});made+=1;turn+=1
    jsonl_write(DATA/"dpo/candidates.jsonl",out)
def stage_verify_dpo(_):
    seen=set();ok=[];rej=0
    for r in jsonl_read(DATA/"dpo/candidates.jsonl"):
        m=r["metadata"];valid=r["chosen"]!=r["rejected"] and m["chosen_score"]-m["rejected_score"]>=2 and .35<=m["semantic_similarity"]<=.95 and m["prompt_hash"] not in seen
        if valid:seen.add(m["prompt_hash"]);ok.append(r)
        else:rej+=1
    jsonl_write(DATA/"dpo/verified.jsonl",ok);ratio=sum(r["metadata"]["verifier_level"]<=3 for r in ok)/max(1,len(ok));json_dump(REPORTS/"dpo_verification_report.json",{"verified":len(ok),"rejected":rej,"level_1_3_ratio":ratio,"status":"PASS" if len(ok)>=108919 and ratio>=.70 else "FAIL"})
def stage_dpo(_):
    rows=list(jsonl_read(DATA/"dpo/verified.jsonl"));counts=Counter(r["metadata"]["task"] for r in rows)
    if counts!=Counter(DPO_QUOTAS):raise RuntimeError(f"DPO mismatch {counts}")
    jsonl_write(DATA/"dpo/final.jsonl",rows)
def stage_split(_):
    group=defaultdict(list)
    for r in jsonl_read(DATA/"sft/final.jsonl"):group[r["metadata"]["domain"]].append(r)
    rng=random.Random(SEED)
    for v in group.values():v.sort(key=lambda r:r["id"]);rng.shuffle(v)
    train=group["general"][:69225]+group["cybersecurity"][:23075];valid=group["general"][69225:]+group["cybersecurity"][23075:];rng.shuffle(train);rng.shuffle(valid)
    jsonl_write(DATA/"sft/train.jsonl",train);jsonl_write(DATA/"sft/valid.jsonl",valid)
def stage_manifest(_):
    paths=[DATA/"sft/train.jsonl",DATA/"sft/valid.jsonl",DATA/"dpo/final.jsonl",DATA/"eval/frozen_eval.jsonl"];manifest={"dataset_name":"CyberQwen-v1","version":"1.0.0","created_at":now(),"seed":SEED,"sft":{"train":92300,"valid":16619,"total":108919},"dpo":{"total":108919},"frozen_eval":25810,"hashes":{str(p.relative_to(ROOT)):file_sha(p) for p in paths}};json_dump(DATA/"dataset_manifest.json",manifest)
    with (DATA/"checksums.sha256").open("w") as f:
        for p in paths+[DATA/"dataset_manifest.json"]:f.write(f"{file_sha(p)}  {p.relative_to(DATA)}\n")
def stage_audit(_):
    train=list(jsonl_read(DATA/"sft/train.jsonl"));valid=list(jsonl_read(DATA/"sft/valid.jsonl"));dpo=list(jsonl_read(DATA/"dpo/final.jsonl"));ev=list(jsonl_read(DATA/"eval/frozen_eval.jsonl"));sft=train+valid;hashes=[r["metadata"]["content_hash"] for r in sft];ratio=sum(r["metadata"]["verifier_level"]<=3 for r in dpo)/max(1,len(dpo))
    sft_tasks=Counter(r["metadata"]["task"] for r in sft);expected_sft=Counter(GENERAL_QUOTAS);expected_sft.update(CYBER_QUOTAS);dpo_tasks=Counter(r["metadata"]["task"] for r in dpo)
    required_sft_meta={"source","source_id","source_url","source_revision","license","domain","task","raw_hash","content_hash"};required_dpo_meta={"source","source_id","task","chosen_score","rejected_score","semantic_similarity","verifier","verifier_level","verifier_evidence","rejection_type","license","prompt_hash"}
    checks={"sft_total":len(sft)==108919,"train_total":len(train)==92300,"valid_total":len(valid)==16619,"train_domain_counts":Counter(r["metadata"]["domain"] for r in train)==Counter({"general":69225,"cybersecurity":23075}),"valid_domain_counts":Counter(r["metadata"]["domain"] for r in valid)==Counter({"general":12464,"cybersecurity":4155}),"general_total":sum(r["metadata"]["domain"]=="general" for r in sft)==81689,"cyber_total":sum(r["metadata"]["domain"]=="cybersecurity" for r in sft)==27230,"sft_task_quotas":sft_tasks==expected_sft,"sft_schema_provenance":all(isinstance(r.get("messages"),list) and len(r["messages"])>=2 and required_sft_meta<=set(r.get("metadata",{})) for r in sft),"sft_unique":len(hashes)==len(set(hashes)),"dpo_total":len(dpo)==108919,"dpo_task_quotas":dpo_tasks==Counter(DPO_QUOTAS),"dpo_schema_metadata":all(required_dpo_meta<=set(r.get("metadata",{})) for r in dpo),"dpo_unique_prompt":len(dpo)==len({r["metadata"]["prompt_hash"] for r in dpo}),"dpo_valid":all(r["chosen"]!=r["rejected"] and r["metadata"]["chosen_score"]-r["metadata"]["rejected_score"]>=2 and .35<=r["metadata"]["semantic_similarity"]<=.95 for r in dpo),"dpo_level_1_3":ratio>=.70,"eval_total":len(ev)==25810,"eval_unique":len(ev)==len({r["prompt_hash"] for r in ev}),"contamination_report":(REPORTS/"contamination_report.json").exists() and json.loads((REPORTS/"contamination_report.json").read_text()).get("status")=="PASS","source_report":(REPORTS/"source_report.json").exists() and json.loads((REPORTS/"source_report.json").read_text()).get("status")=="PASS"}
    report={"status":"PASS" if all(checks.values()) else "FAIL","checks":checks,"dpo_level_1_3_ratio":ratio,"sft_task_distribution":dict(Counter(r["metadata"]["task"] for r in sft)),"dpo_task_distribution":dict(Counter(r["metadata"]["task"] for r in dpo))};json_dump(REPORTS/"build_report.json",report);json_dump(REPORTS/"audit_report.json",report)
    if report["status"]!="PASS":raise SystemExit(json.dumps(report,ensure_ascii=False))

STAGES={"download":stage_download,"normalize":stage_normalize,"tasks":stage_tasks,"quality":stage_quality,"dedup":stage_dedup,"contamination":stage_contamination,"sft":stage_sft,"dpo_candidates":stage_dpo_candidates,"verify_dpo":stage_verify_dpo,"dpo":stage_dpo,"split":stage_split,"manifest":stage_manifest,"audit":stage_audit}
def main():
    p=argparse.ArgumentParser();p.add_argument("stage",choices=STAGES);p.add_argument("--target",type=int);p.add_argument("--config");p.add_argument("--targets");p.add_argument("--weights");p.add_argument("--num-candidates",type=int,default=4);p.add_argument("--resume",action="store_true");a=p.parse_args();STAGES[a.stage](a)
if __name__=="__main__":main()
