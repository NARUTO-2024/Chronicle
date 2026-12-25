"""A live native business engine inside the original container, driven one call at a time."""
import contextlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

BASE=Path('/tmp/ctx-live')
def emit(path,value):
    tmp=path.with_suffix('.partial');tmp.write_text(json.dumps(value,ensure_ascii=False,default=str));tmp.replace(path)
def wait(path):
    start=time.monotonic()
    while not path.exists():
        if (BASE/'error').exists():raise RuntimeError((BASE/'error').read_text())
        if time.monotonic()-start>900:raise TimeoutError(path.name)
        time.sleep(.04)
    return json.loads(path.read_text())
def server():
    q=json.loads((BASE/'input').read_text());counter=0
    def calls():
        nonlocal counter
        while True:
            command=wait(BASE/f'in-{counter}');counter+=1
            if 'finish' in command:
                q['reply']=command['finish'];return
            yield command
    def receipt(entry):emit(BASE/f'out-{counter-1}',entry)
    q['calls']=calls();q['_on_receipt']=receipt
    if q['source']=='ToolSandbox':from tool_worker import run
    elif q['source']=='tau2-bench':from tau_worker import run
    else:from office_worker import run
    try:emit(BASE/'final',run(q))
    except Exception as ex:(BASE/'error').write_text(type(ex).__name__+': '+str(ex));raise
if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='server':server()
    elif cmd=='start':
        BASE.mkdir(mode=0o700)
        Path('/tmp/ctx-live-in').replace(BASE/'input')
        with (BASE/'log').open('wb') as f:subprocess.Popen([sys.executable,__file__,'server'],stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
    else:
        idx=sys.argv[2];message=json.loads(Path('/tmp/ctx-live-in').read_text());emit(BASE/('in-'+idx),message)
        out=wait(BASE/('out-'+idx) if cmd=='call' else BASE/'final')
        output=BASE/'wire-result';emit(output,out)
