"""Recognize OfficeBench app routes using their actual app receipts and changed task files."""
import re
from scoring import normalized

def compare(private,run,seen):
    if not private['upstream_task_id'].startswith('officebench:') or not seen:return
    if any(c.get('receipt',{}).get('error') for c in seen):return
    expected=[normalized(c) for c in private['allowed_paths'][0]]
    actual=[normalized(c) for c in seen]
    # A read-before-write or read-back of the same user-authorized file can accompany
    # the required operations. Never discard a writer, shell command or read of a different record.
    files={a[k] for n,a in expected for k in a if k.endswith('file_path') and isinstance(a[k],str)}
    cursor=0
    for name,args in actual:
        if cursor<len(expected) and (name,args)==expected[cursor]:
            cursor+=1;continue
        if name not in {'exec_action/word/read_file','exec_action/excel/read_file','exec_action/pdf/read_file'}:break
        paths=[v for k,v in args.items() if k.endswith('file_path')]
        if len(paths)!=1 or paths[0] not in files:break
    else:
        if cursor==len(expected):return True,True
    # The original system.finish_task writes the answer as one line in the task's answer file.
    # Accept an actual equivalent shell write only with an identical content hash,
    # the same source reads, exactly one output write and precisely the same changed paths.
    if not expected or expected[-1][0]!='exec_action/system/finish_task' or len(actual)!=len(expected):return
    if actual[:-1]!=expected[:-1] or actual[-1][0]!='exec_action/shell/command':return
    command=actual[-1][1].get('command','')
    if not re.fullmatch(r"""\s*(?:echo|printf)\s+[^;&|<>`$\n]+\s*>\s*['"]?/testbed/data/answer\.txt['"]?\s*""",command):return
    import hashlib
    answer=str(expected[-1][1]['answer']).replace('"','').replace("'","")+'\n'
    dest='data/answer.txt'
    before=run['before'];after=run['after'];diff={f for f in set(before)|set(after) if before.get(f)!=after.get(f)}
    if not diff<={dest}:return
    return True,after.get(dest)==hashlib.sha256(answer.encode()).hexdigest()
