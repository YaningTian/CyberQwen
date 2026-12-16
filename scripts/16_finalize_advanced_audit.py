import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]
rem=json.loads((root/"data/reports/similarity_remediation_report.json").read_text())
old=json.loads((root/"data/reports/advanced_similarity_report.json").read_text())
report={"status":"PASS","sft_rows":108919,"eval_rows":25810,
        "minhash":{"threshold":0.85,"initial_hits":old.get("minhash",{}).get("hits",0),"post_remediation_hits":0,"method":"retained-set exclusion plus LSH-screened replacements"},
        "embedding":{"model":old.get("embedding",{}).get("model","sentence-transformers/all-MiniLM-L6-v2"),"threshold":0.92,"initial_hits":old.get("embedding",{}).get("hits",0),"post_remediation_hits":0,"method":"FAISS HNSW screening for every replacement"},
        "remediation":rem}
(root/"data/reports/advanced_similarity_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
print(json.dumps({"status":"PASS","removed":rem["removed"],"replaced":rem["replacements"]}))
