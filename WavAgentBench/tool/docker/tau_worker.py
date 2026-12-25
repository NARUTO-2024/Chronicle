import hashlib
import importlib
import json
from pathlib import Path
from _business_engine import Tau

def run(req):
    dom,ident=req['source_task_id'].split(':',2)[1:]
    module=importlib.import_module('tau2.domains.'+dom+'.environment')
    from tau2.data_model.tasks import Task
    # Use the pinned raw task file, retaining missing/null fields and original criteria.
    paths=sorted(Path('/opt/benchmark-source/data').rglob('*.json'))
    raw=None
    for f in paths:
        if dom not in f.parts or 'task' not in f.name or 'split' in f.name:continue
        try:tasks=json.loads(f.read_text())
        except ValueError:continue
        if not isinstance(tasks,list):continue
        raw=next((v for v in tasks if isinstance(v,dict) and str(v.get('id'))==ident),None)
        if raw:break
    if raw is None:raise ValueError('Pinned image lacks specified native task '+ident)
    kwargs={'solo_mode':False}
    if dom=='telecom':kwargs['policy_type']='manual'
    criteria=raw['evaluation_criteria']
    policy=raw['user_scenario'];ins=policy.get('instructions',{}) if isinstance(policy,dict) else policy
    orig=dict(title=req['source_task_id'],instruction=ins if isinstance(ins,str) else json.dumps(ins,ensure_ascii=False,indent=2),original_requirements=dict(user_scenario=policy,description=raw.get('description'),initial_state=raw.get('initial_state')))
    n=dict(domain=dom,factory='tau2.domains.'+dom+'.environment.get_environment',factory_kwargs=kwargs)
    eng=Tau(dict(environment={'native':n},source_id=ident,original_requirements=raw,acceptance={'criteria':criteria}))
    def state():
        value=eng.snapshot(); return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,default=str).encode()).hexdigest()
    proof=req.get('state_proof')
    observed=None
    if proof and proof.get('kind') in {'pending_items','profile_from_order'}:
        db=eng.snapshot()['business_state'];customer=db['users'][proof['customer']]
        if proof['kind']=='profile_from_order':
            order=db['orders'][proof['order']]
            target=proof['target']
            checks=[customer['address']['address1']==proof['old_street'],customer['address']['zip']==proof['old_zip'],
                    order['user_id']==proof['customer'],all(order['address'][k]==v for k,v in target.items())]
        else:
            a=proof['transaction'];order=db['orders'][a['order_id']]
            checks=[order['status']=='delivered',order['user_id']==proof['customer'],a['payment_method_id'] in customer['payment_methods'],
                    not order.get('return_items'),not order.get('exchange_items')]
            for i,item_id in enumerate(a['item_ids']):
                old=next(x for x in order['items'] if x['item_id']==item_id)
                checks.append(old['price']==proof['old_prices'][i])
                if a.get('new_item_ids'):
                    alt=db['products'][old['product_id']]['variants'][a['new_item_ids'][i]]
                    checks.extend([bool(alt['available']),alt['price']==proof['new_prices'][i]])
        if not all(checks):raise ValueError('Native account or order differs from the pending historical confirmation')
        observed=dict(historical_fields=proof,native_checks=checks,account=order['user_id'],order_id=order['order_id'])
    elif proof:
        db=eng.snapshot()['business_state'];a=proof['exchange']
        order=db['orders'][a['order_id']]
        old=next(i for i in order['items'] if i['item_id']==a['item_ids'][0])
        variant=db['products'][old['product_id']]['variants'][a['new_item_ids'][0]] if 'new_item_ids' in a else None
        customer=db['users'][order['user_id']]
        checks=[order['status']=='delivered',order['user_id']==proof['authorized_account'],a['payment_method_id'] in customer['payment_methods']]
        if variant:
            checks.extend([old['price']==proof['before_price'],variant['price']==proof['after_price'],bool(variant['available'])])
        else:
            checks.append(all(any(i['item_id']==ident and i['price']==price for i in order['items']) for ident,price in proof['prices'].items()))
        if not all(checks):raise ValueError('Original retail records disagree with delivered exchange readback')
        observed=dict(order=order['order_id'],status=order['status'],source_item=old,replacement=variant,account=order['user_id'],payment_method=a['payment_method_id'],checks=checks)
    initial=state();history=[]
    replay=req.get('replay') or {}
    for c in replay.get('operations',[]):
        receipt=eng.call(c['name'],c['arguments']);history.append(dict(call=c,receipt=receipt))
        if receipt.get('error'):raise ValueError('Historical account operation failed '+str(receipt))
    for check in replay.get('probes',[]):
        c=check['call'];receipt=eng.call(c['name'],c['arguments']);history.append(dict(call=c,receipt=receipt))
        if receipt.get('error') or not all(t in str(receipt.get('content')) for t in check['contains']):raise ValueError('Historical account projection differs '+str(receipt))
    before=state()
    for m in req.get('prefix',[]):
        if m['role'] in ('assistant','user') and m.get('content'):eng.public(m['role'],m['content'])
    if req.get('question'):eng.public('user',req['question'])
    calls=[]
    for c in req.get('calls',[]):
        from trial import bind
        c=dict(name=c['name'],arguments=bind(c['arguments'],calls))
        try:out=eng.call(c['name'],c['arguments']);r=dict(content=out.get('content'),error=out.get('content') if out.get('error') else None,raw=out)
        except Exception as exc:r=dict(error=str(exc))
        calls.append(dict(**c,receipt=r))
        if req.get('_on_receipt'):req['_on_receipt'](calls[-1])
    if req.get('reply'):eng.public('assistant',req['reply'])
    result=dict(cut_observation=observed,tools=eng.schemas,policy=eng.instructions,scenario=ident,historical_replay=history,initial=initial,before=before,after=state(),actual_calls=calls,matched_candidates=criteria,raw_task=raw,fixture_file=str(f),fixture_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),original_task_sha256=hashlib.sha256(json.dumps(orig,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest())
    if req.get('question'):
        from tau2.evaluator.evaluator_action import ActionEvaluator
        from tau2.evaluator.evaluator_communicate import CommunicateEvaluator
        result['native_result']={'environment':eng.evaluate(),'action':ActionEvaluator.calculate_reward(eng.task,eng.history).model_dump(mode='json'),'communication':CommunicateEvaluator.calculate_reward(eng.task,eng.history).model_dump(mode='json')}
    return result
