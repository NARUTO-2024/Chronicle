"""OfficeBench's original app dispatcher and file checkers in the task image."""
import ast
import contextlib
import hashlib
import json
import logging
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tarfile
from types import SimpleNamespace

PRIVATE=Path('/tmp/ctx-office-private')
def file_hash(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def metadata(p):return {str(f.relative_to(p)):file_hash(f) for f in sorted(p.rglob('*')) if f.is_file()}
def setup():
    for author_asset in ('/tmp/office.tar','/tmp/ctx-trial.json','/tmp/catalog-input.json'):
        if Path(author_asset).is_file():os.chmod(author_asset,0o600)
    if not PRIVATE.exists():
        PRIVATE.mkdir(mode=0o700)
        with tarfile.open('/tmp/office.tar') as src:src.extractall(str(PRIVATE))
    sys.path.insert(0,str(PRIVATE))
    # The stripped Office image uses the pinned venv and /apps directory.
    sys.path.insert(0,'/')
    sys.path.insert(0,str(PRIVATE/'eval-deps'))
def action_methods():
    import apps
    src=(PRIVATE/'utils/env.py').read_text();cls=next(n for n in ast.parse(src).body if isinstance(n,ast.ClassDef) and n.name=='OfficeAgentEnv')
    defs=[n for n in cls.body if getattr(n,'name','') in {'exec_action','check_valid_action','_minor_action_fix','simplify_path'}]
    scope=dict(apps=apps,timeout=contextlib.nullcontext,ACTION_EXEC='action_exec',os=os)
    exec(compile(ast.Module(body=defs,type_ignores=[]),'OfficeAgentEnv','exec'),scope)
    actor=type('Actor',(),{d.name:scope[d.name] for d in defs})()
    def process(command,workdir):
        cmd=subprocess.run(['/bin/bash','-c',command],cwd=workdir,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=50,user=10001,group=10001,extra_groups=[])
        return cmd.returncode,cmd.stdout
    actor.container=SimpleNamespace(exec_run=process);actor.workdir='/';actor.info={};actor.logger=logging.getLogger('office')
    actor.current_app=None;actor.history=[];actor.clean_cmd=lambda x:x
    def write_answer(answer,path):
        content=str(answer).replace('"','').replace("'",'')+'\n'
        subprocess.run(['/bin/sh','-c','cat > "$1"','sh',path],input=content.encode(),user=10001,group=10001,extra_groups=[],check=True)
    actor._write_answer_to_docker=write_answer
    return actor,apps

def run(req):
    setup();name,idx=req['source_task_id'].split(':',1)[1].split('/')
    directory=PRIVATE/'tasks'/name; config=directory/'subtasks'/(idx+'.json'); task=json.loads(config.read_text())
    original=dict(title=task['task'].splitlines()[0][:160],instruction=task['task'],original_requirements={k:task[k] for k in ('username','date','weekday','time') if task.get(k)})
    actor,apps=action_methods()
    catalog={app:{action:module.DEMO for action,module in actions.items()} for app,actions in apps.AVAILABLE_ACTIONS.items()}
    catalog['system']={'switch_app':'target_app','finish_task':'answer','got_stuck':''}
    desc='Execute an OfficeBench action. action_string is a Python dictionary literal with app, action and the action parameters. Original actions: '+json.dumps(catalog)
    schemas=[{'name':'exec_action','description':desc,'inputSchema':{'type':'object','properties':{'action_string':{'type':'string'}},'required':['action_string'],'additionalProperties':False}}]
    testbed=Path('/testbed')
    if testbed.exists():shutil.rmtree(testbed)
    shutil.copytree(directory/'testbed',testbed) if (directory/'testbed').exists() else testbed.mkdir()
    for sub in ['data','calendar','emails']:(testbed/sub).mkdir(exist_ok=True)
    for f in [testbed,*testbed.rglob('*')]:os.chown(f,10001,10001)
    baseline=metadata(testbed);calls=[]
    def execute(c):
        try:
            if c['name']!='exec_action':raise ValueError('Not a registered OfficeBench entry point')
            action=ast.literal_eval(c['arguments']['action_string'])
            if not isinstance(action,dict) or action['action'] not in catalog[action['app']]:raise ValueError('Unregistered app action')
            actor.info.clear();actor.exec_action(repr(action));result=dict(content=actor.observation,error=None if actor.observation is not None and actor.info.get('action_exec',True) and not __import__('re').search(r'^(?:Failed|Error|Malformed)|does not exist',str(actor.observation),__import__('re').I) else 'Office action failed')
        except Exception as exc:result=dict(error=str(exc))
        return dict(**c,receipt=result)
    history=[]
    if req.get('replay'):
        witness=req['replay']
        for c in witness['operations']:
            record=execute(c)
            if record['receipt'].get('error'):raise ValueError('Historical replay failed: '+str(record))
            history.append(record)
        observed=execute(witness['probe']);history.append(observed)
        if observed['receipt'].get('error') or not all(s in str(observed['receipt']['content']) for s in witness['expected']):
            raise ValueError('Restored file differs from the historical read-back: '+str(observed))
    cut_before=metadata(testbed)
    for c in req.get('calls',[]):
        calls.append(execute(c))
        if req.get('_on_receipt'):req['_on_receipt'](calls[-1])
    out=dict(tools=schemas,scenario=req['source_task_id'],visible_task=task['task'],original_task_sha256=hashlib.sha256(json.dumps(original,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest(),matched_candidates=task['evaluation'],historical_replay=history,initial=baseline,before=cut_before,after=metadata(testbed),actual_calls=calls,fixture_sha256=file_hash(config),permissions={'uid':10001,'gid':10001},requirements=original['original_requirements'],evaluator_sha256=file_hash(PRIVATE/'utils/evaluate.py'))
    if req.get('question'):
        from utils import evaluate as ev
        items=[]
        for item in task['evaluation']:
            args=dict(item['args'])
            for k,v in args.items():
                if isinstance(v,str) and '/reference/' in v:args[k]=str(directory/'reference'/v.split('/reference/',1)[1])
                elif isinstance(v,str) and k in ('original_file','input_file','expected_file'):
                    args[k]=str(directory/'testbed'/v.split('/testbed/')[-1].lstrip('./'))
                elif k in ('file','output_file','result_file'):
                    args[k]=str(testbed/v.lstrip('./'))
            try:value=bool(getattr(ev,item['function'])(str(testbed),args));items.append(dict(passed=value,assertion=item))
            except Exception as e:items.append(dict(passed=None,error=str(e),assertion=item))
        out['native_result']=dict(items=items,full_pass=all(x['passed'] is True for x in items))
    return out
