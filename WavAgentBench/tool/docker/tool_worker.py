"""Runs inside the pinned original image. Start a new process per independent trial."""
import contextlib
import hashlib
import inspect
import json
import os
import random
import sys
from pathlib import Path

def run(req):
    from freezegun import freeze_time
    from tool_sandbox.common.execution_context import DatabaseNamespace
    from tool_sandbox.common.tool_discovery import ToolBackend
    from tool_sandbox.scenarios import named_scenarios
    from _business_engine import ToolSandbox
    n=req['native']
    with freeze_time(n['materialization_clock']['utc']):
        random.seed(n['materialization_clock']['random_seed'])
        s=named_scenarios(preferred_tool_backend=ToolBackend.DEFAULT)[n['scenario_name']]
        saved=s.starting_context.to_dict(serialize_console=False)
        messages=saved['_dbs'].pop(str(DatabaseNamespace.SANDBOX))
        visible=[m for m in messages if m['sender']=='USER' and m['recipient']=='AGENT' and (m['visible_to'] is None or 'AGENT' in m['visible_to'])]
        contract=[m['content'] for m in messages if m['sender']=='SYSTEM' and m['recipient']=='USER'][-1]
        policy=[m for m in messages if m['sender']=='SYSTEM' and m['recipient']=='AGENT']
        task=dict(title='ToolSandbox:'+n['scenario_name'],instruction='\n\n'.join([m['content'] for m in visible]+[contract]),original_requirements=dict(visible_initial_user_messages=visible,native_user_simulator_contract=contract,agent_policy=policy))
    n.setdefault('starting_context',saved)
    e=ToolSandbox({'environment':{'native':n}})
    initial=e.snapshot()
    refs=[]
    for i,m in enumerate(e.scenario.evaluation.milestone_matcher.milestones):
        for c in m.snapshot_constraints:
            if c.target_dataframe is not None:
                refs.append(dict(milestone=i,namespace=str(c.database_namespace),target=c.target_dataframe.to_dicts(),comparison=getattr(c.snapshot_constraint,'__name__',str(c.snapshot_constraint))))
    def invoke(call):
        try:
            value=e.call(call['name'],call['arguments'])
        except Exception as exc:
            value={'error':str(exc),'type':type(exc).__name__}
        return dict(**call,receipt=value)
    calls=[]
    for msg in req.get('prefix',[]):
        if msg['role'] in {'user','assistant'} and msg.get('content'):
            e.public(msg['role'],msg['content'])
    for call in req.get('prior_business_calls',[]):invoke(call)
    replay=req.get('replay') or {};history=[]
    for c in replay.get('operations',[]):
        from unittest.mock import patch
        from uuid import UUID
        original=c.get('restored_message_id')
        scope=patch('tool_sandbox.tools.messaging.uuid4',return_value=UUID(original)) if original else contextlib.nullcontext()
        with scope:entry=invoke({k:c[k] for k in ('name','arguments')})
        if entry['receipt'].get('error'):raise ValueError('Historical operation failed: '+str(entry))
        history.append(entry)
    for check in replay.get('probes',[]):
        rec=invoke(check['call']);history.append(rec)
        if rec['receipt'].get('error') or not all(t in str(rec['receipt'].get('content')) for t in check['contains']):raise ValueError('Cut read-back differs: '+str(rec))
    before=e.snapshot()
    if req.get('question'):e.public('user',req['question'])
    from trial import bind
    for call in req.get('calls',[]):
        args=bind(call['arguments'],calls);calls.append(invoke(dict(name=call['name'],arguments=args)))
        if req.get('_on_receipt'):req['_on_receipt'](calls[-1])
    if req.get('reply'):e.public('assistant',req['reply'])
    out=dict(historical_replay=history,tools=e.schemas,initial=initial,before=before,after=e.snapshot(),actual_calls=calls,matched_candidates=refs,
             scenario=n['scenario_name'],raw_task=task,original_task_sha256=hashlib.sha256(json.dumps(task,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest(),visible_task=[m['content'] for m in visible],tool_mapping={k:v.__name__ for k,v in e.tools.items()},registry_file=inspect.getsourcefile(e.scenario.evaluation.evaluate),
             evaluator_sha256=hashlib.sha256(Path(inspect.getsourcefile(e.scenario.evaluation.evaluate)).read_bytes()).hexdigest())
    if req.get('question'):out['native_result']=e.evaluate()
    return out

if __name__=='__main__':
    with contextlib.redirect_stdout(sys.stderr):
        result=run(json.loads(Path(sys.argv[1]).read_text()))
    print(json.dumps(result,default=str,ensure_ascii=False))
