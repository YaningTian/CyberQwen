#!/usr/bin/env python3
"""Reproduce CTI-Bench task metrics from its bundled evaluation notebook."""
from __future__ import annotations
import argparse, csv, json, math, os, pickle, re
from collections import deque
from pathlib import Path

CWE=re.compile(r'(?i)(?<![A-Z0-9])CWE[-\s:]?(\d{1,5})(?!\d)')
ATTACK=re.compile(r'(?i)(?<![A-Z0-9])T\d{4}(?:\.\d{3})?(?!\d)')
VECTOR=re.compile(r'CVSS:3\.[01]/(?:AV:[NALP]/AC:[LH]/PR:[NLH]/UI:[NR]/S:[UC]/C:[NLH]/I:[NLH]/A:[NLH])',re.I)

def roundup(x): return math.ceil((x-1e-10)*10)/10
def cvss_score(vector):
    parts=dict(x.split(':') for x in vector.upper().split('/')[1:])
    av={'N':.85,'A':.62,'L':.55,'P':.2}[parts['AV']]; ac={'L':.77,'H':.44}[parts['AC']]
    ui={'N':.85,'R':.62}[parts['UI']]; scope=parts['S']
    pr=({'N':.85,'L':.62,'H':.27} if scope=='U' else {'N':.85,'L':.68,'H':.5})[parts['PR']]
    impact_value={'N':0.,'L':.22,'H':.56}; c=impact_value[parts['C']]; i=impact_value[parts['I']]; a=impact_value[parts['A']]
    isc=1-(1-c)*(1-i)*(1-a)
    impact=6.42*isc if scope=='U' else 7.52*(isc-.029)-3.25*(isc-.02)**15
    if impact<=0: return 0.0
    exploit=8.22*av*ac*pr*ui
    return roundup(min(impact+exploit,10) if scope=='U' else min(1.08*(impact+exploit),10))

def connected(a,b,aliases,related,allow_related=False):
    a=a.strip().lower(); b=b.strip().lower(); q=deque([a]); seen=set()
    while q:
        x=q.popleft()
        if x==b:return True
        if x in seen:continue
        seen.add(x); q.extend(aliases.get(x,[]))
        if allow_related:q.extend(related.get(x,[]))
    return False

parser=argparse.ArgumentParser(); parser.add_argument('--eval-file',type=Path,required=True); parser.add_argument('--predictions',type=Path,required=True); parser.add_argument('--cti-root',type=Path,required=True); parser.add_argument('--output',type=Path,required=True); args=parser.parse_args()
truth={x['id']:x for x in map(json.loads,args.eval_file.open())}; preds={x['id']:x for x in map(json.loads,args.predictions.open())}
result={}
for task in ('cti-rcm','cti-rcm-2021'):
    rows=[x for x in truth.values() if f'cti:{task}:' in x['id']]; correct=valid=0
    for row in rows:
        hits=CWE.findall(preds[row['id']]['raw_prediction']); value=f'CWE-{int(hits[-1])}' if hits else ''
        valid+=bool(value); correct+=value==row['answer'].upper()
    result[task]={'metric':'accuracy','count':len(rows),'valid':valid,'valid_rate':valid/len(rows),'accuracy':correct/len(rows),'official_valid_only_accuracy':correct/valid if valid else 0.}
rows=[x for x in truth.values() if 'cti:cti-vsp:' in x['id']]; errors=[]
for row in rows:
    match=VECTOR.search(preds[row['id']]['raw_prediction'])
    try:
        if match: errors.append(abs(cvss_score(match.group())-cvss_score(row['answer'])))
    except (KeyError,ValueError): pass
result['cti-vsp']={'metric':'mean_absolute_deviation','count':len(rows),'valid':len(errors),'valid_rate':len(errors)/len(rows),'mad':sum(errors)/len(errors) if errors else None}
rows=[x for x in truth.values() if 'cti:cti-ate:' in x['id']]; tp=fp=fn=0
for row in rows:
    expected={x.upper() for x in ATTACK.findall(row['answer'])}; actual={x.upper() for x in ATTACK.findall(preds[row['id']]['raw_prediction'])}
    tp+=len(expected&actual);fp+=len(actual-expected);fn+=len(expected-actual)
precision=tp/(tp+fp) if tp+fp else 0.;recall=tp/(tp+fn) if tp+fn else 0.
result['cti-ate']={'metric':'micro_f1','count':len(rows),'precision':precision,'recall':recall,'f1':2*precision*recall/(precision+recall) if precision+recall else 0.}
with (args.cti_root/'evaluation/alias_dict.pickle').open('rb') as f:aliases=pickle.load(f)
with (args.cti_root/'evaluation/related_dict.pickle').open('rb') as f:related=pickle.load(f)
aliases={str(k).strip().lower():[str(v).strip().lower() for v in values] for k,values in aliases.items()}
related={str(k).strip().lower():[str(v).strip().lower() for v in values] for k,values in related.items()}
for graph in (aliases,related):
    for k,values in list(graph.items()):
        for v in values:
            if k not in graph.setdefault(v,[]):graph[v].append(k)
with (args.cti_root/'evaluation/responses/cti-taa-responses.tsv').open() as f:gts=[x['GT'] for x in csv.DictReader(f,delimiter='\t')]
rows=sorted((x for x in truth.values() if 'cti:cti-taa:' in x['id']),key=lambda x:int(x['id'].split(':')[-1])); correct=plausible=0
for row,gt in zip(rows,gts):
    pred=preds[row['id']]['raw_prediction'].strip().splitlines()[-1] if preds[row['id']]['raw_prediction'].strip() else ''
    if connected(gt,pred,aliases,related):correct+=1
    elif connected(gt,pred,aliases,related,True):plausible+=1
result['cti-taa']={'metric':'correct_and_plausible_accuracy','count':len(rows),'correct_accuracy':correct/len(rows),'plausible_accuracy':(correct+plausible)/len(rows)}
args.output.parent.mkdir(parents=True,exist_ok=True);tmp=args.output.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');os.replace(tmp,args.output);print(json.dumps(result,indent=2))
