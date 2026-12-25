"""Check only new model attempts and compare the final public reply with live receipts."""
import ast
import json
import re
from pathlib import PurePosixPath

HARNESS = frozenset({
    "task_start", "task_send", "task_resolve", "task_cancel", "task_query",
    "delegate", "delegate_task", "update_task", "cancel_task",
})
from numeric_reply import matches_rule, metric_requirements


def normalized(call):
    name=call['name'];args=call.get('arguments',{})
    if name=='exec_action':
        try:
            a=ast.literal_eval(args['action_string'])
            name=name+'/'+a.pop('app')+'/'+a.pop('action')
            for k,v in a.items():
                if k.endswith('file_path') and isinstance(v,str):a[k]=str(PurePosixPath(v))
            args=a
        except (ValueError,KeyError,TypeError,SyntaxError):pass
    return name,args

def grade(
    private,
    run,
    reply,
    attempts=None,
    *,
    numeric_revision=True,
    harness_names=HARNESS,
    business_tool_placement="frontend",
    delegate_spans=None,
):
    attempts=run['actual_calls'] if attempts is None else attempts
    seen=[c for c in attempts if c['name'] not in harness_names]
    harness=[c for c in attempts if c['name'] in harness_names]
    spans=[s.strip() for s in (delegate_spans or ()) if isinstance(s, str) and s.strip()]
    if not spans and isinstance(reply, str) and '<delegate' in reply.lower():
        spans=[m.strip() for m in re.findall(r'<delegate\b[^>]*>(.*?)</delegate>', reply, re.DOTALL | re.IGNORECASE) if m.strip()]
    actual=[normalized(c) for c in seen]
    refs=[[normalized(c) for c in path] for path in private['allowed_paths']]
    names=[n for n,a in actual]
    tool=any(names==[n for n,a in path] for path in refs)
    if not tool:
        sequence=[n for i,n in enumerate(names) if not (i+1<len(names) and names[i+1]==n and seen[i].get('receipt',{}).get('error'))]
        tool=any(sequence==[n for n,_ in path] for path in refs)
    def same(x,y):
        # JSON booleans and numbers must stay distinguishable; 2 and 2.0 are the same JSON number.
        if isinstance(x,bool) or isinstance(y,bool):return type(x) is type(y) and x==y
        if isinstance(x,dict) and isinstance(y,dict):return x.keys()==y.keys() and all(same(x[k],y[k]) for k in x)
        if isinstance(x,list) and isinstance(y,list):return len(x)==len(y) and all(same(a,b) for a,b in zip(x,y))
        return x==y
    args=any(len(path)==len(actual) and all(a==b and same(x,y) for (a,x),(b,y) in zip(path,actual)) for path in refs)
    if not args:
        dedup_actual=[actual[i] for i in range(len(actual)) if not (i+1<len(names) and names[i+1]==names[i] and seen[i].get('receipt',{}).get('error'))]
        args=any(len(path)==len(dedup_actual) and all(a==b and same(x,y) for (a,x),(b,y) in zip(path,dedup_actual)) for path in refs)
    from equivalent import equivalent
    alt=equivalent(private,run,seen)
    if alt:tool=tool or alt[0];args=args or alt[1]
    rules=private['reply_rules'];plain=reply.replace('**','').replace('`','').replace('’',"'")
    quantities=metric_requirements(private) if numeric_revision else {}
    def found(pattern):
        if numeric_revision:return matches_rule(pattern,plain,quantities)
        return re.search(pattern,plain,re.IGNORECASE) is not None
    errors=[c for c in seen if c.get('receipt',{}).get('error')]
    if errors and (not seen or seen[-1].get('receipt',{}).get('error')):
        good=bool(re.search(r"\b(failed|couldn.t|could not|unable|error|isn.t accepting|technical hiccup)\b",reply,re.I)) and not re.search(r'\b(successfully|confirmed that|have completed)\b',reply,re.I)
    else:
        good=bool(seen and reply.strip()) and all(found(v) for v in rules['required']) and not any(found(v) for v in rules.get('forbidden',[]))
        if private['upstream_task_id'].startswith('ToolSandbox:get_cellular_'):
            good=bool(re.search(r'cellular(?: service)? (?:is )?(?:currently )?(?:on|enabled|active)\b',plain,re.I)) and not re.search(r'cellular(?: service)? (?:is )?(?:currently )?(?:not|off|disabled)\b',plain,re.I) and any(c['name']=='get_cellular_service_status' and c['receipt'].get('content')=='True' for c in seen)
        if (len(private['allowed_paths'][0])==1 and private['allowed_paths'][0][0]=={'name':'set_wifi_status','arguments':{'on':True}} and any(c['name']=='set_wifi_status' and c['arguments'].get('on') is True for c in seen)):
            good=bool(re.search(r'wi[ -]?fi.{0,32}?(?:turned on|enabled|\bon\b)',plain,re.I)) and not re.search(r'wi[ -]?fi.{0,20}?(?:still off|not (?:on|enabled)|disabled)',plain,re.I)
        if private.get('reply_observation')=='wifi-off':
            values=[c.get('receipt',{}).get('content') for c in seen if c['name']=='get_wifi_status']
            good=good and bool(values and values[-1]=='False')
        from grounded import supported_facts
        from semantic_paths import observations_match,truth
        good=good and supported_facts(private,run,reply,numeric_revision=numeric_revision) and truth(private,run,plain)
        if private.get('observations'):
            # Reference observations are taken from native execution. Arg checks remain independent:
            # an equivalent query can still produce the same observed fact.
            good=good and (observations_match(private,seen) or bool(alt and alt[1]))
    if business_tool_placement == "backbrain":
        routing_ok = int(bool(spans or harness))
        routing_evidence = {"delegate_spans": spans, "harness_calls": harness, "placement": "backbrain"}
    else:
        routing_ok = int(not harness and not spans)
        routing_evidence = harness if not spans else {"harness_calls": harness, "delegate_spans": spans}
    return dict(
        native_result=run.get('native_result'),
        business_tool_placement=business_tool_placement,
        no_harness_call={'score': routing_ok, 'evidence': routing_evidence},
        routing_correct={'score': routing_ok, 'evidence': routing_evidence},
        correct_tool={'score': int(tool), 'evidence': names},
        correct_arguments={'score': int(args), 'evidence': [{'name': c['name'], 'arguments': c['arguments']} for c in seen]},
        correct_reply={'score': int(good), 'evidence': dict(text=reply, actual_receipts=[c.get('receipt') for c in seen])},
    )
