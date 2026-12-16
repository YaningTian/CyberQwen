#!/usr/bin/env python3
import importlib, json, platform, subprocess, sys
from pathlib import Path
out=Path('/disk/yaningtian/CyberQwen/experiments/environment.txt'); out.parent.mkdir(parents=True,exist_ok=True)
lines=[f'python={sys.version}', f'platform={platform.platform()}']
for name in ['torch','transformers','trl','llamafactory']:
    try: lines.append(f'{name}={importlib.import_module(name).__version__}')
    except Exception as e: lines.append(f'{name}=UNAVAILABLE ({e})')
try: lines.append('nvidia-smi:\n'+subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.used,memory.total,utilization.gpu','--format=csv,noheader'],text=True,stderr=subprocess.STDOUT))
except Exception as e: lines.append(f'nvidia-smi=UNAVAILABLE ({e})')
out.write_text('\n'.join(lines)+'\n')
