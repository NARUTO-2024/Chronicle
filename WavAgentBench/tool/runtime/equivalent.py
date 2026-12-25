"""Equivalent paths with the same needed reads, transaction and authorized entities."""
import json

def equivalent(private,run,seen):
    if private.get('supplemental_goal'):
        from supplement_grading import equivalent as supplement_equivalent
        result=supplement_equivalent(private,seen)
        if result is not None:return result
    sid=private['upstream_task_id'];calls=[(x['name'],x.get('arguments',{}),x.get('receipt',{})) for x in seen]
    from office_equivalence import compare
    office=compare(private,run,seen)
    if office is not None:return office
    from semantic_paths import relative_tools
    supported=relative_tools(private,run,seen)
    if supported is not None:return supported
    if any(obs.get('error') for _,_,obs in calls):return None
    expected=private['allowed_paths'][0]
    if sid.startswith('tau2-bench:telecom:') and any(x['name']=='refuel_data' for x in expected):
        names=[n for n,_,_ in calls]
        allowed={'get_customer_by_phone','get_details_by_id','get_data_usage','refuel_data'}
        if not {'refuel_data','get_customer_by_phone','get_details_by_id'}<=set(names) or not set(names)<=allowed or names.count('refuel_data')!=1:return None
        charge_at=names.index('refuel_data');before=calls[:charge_at];write=next(x for x in expected if x['name']=='refuel_data')['arguments']
        phone=next(x for x in expected if x['name']=='get_customer_by_phone')['arguments']
        match=next((json.loads(o['content']) for n,a,o in before if n=='get_customer_by_phone' and a==phone),{})
        line=next((json.loads(o['content']) for n,a,o in before if n=='get_details_by_id' and a.get('id')==write['line_id']),{})
        plan=next((json.loads(o['content']) for n,a,o in before if n=='get_details_by_id' and a.get('id')==line.get('plan_id')), {})
        ids=set(match.get('line_ids',[]))|{line.get('plan_id'),write['customer_id']}
        arg_ok=(match.get('customer_id')==write['customer_id'] and line.get('phone_number')==phone['phone_number'] and float(plan.get('data_refueling_price_per_gb',-1))==2 and calls[charge_at][1]==write and all(a.get('id') in ids for n,a,o in calls if n=='get_details_by_id') and all((a.get('customer_id'),a.get('line_id'))==(write['customer_id'],write['line_id']) for n,a,o in calls if n=='get_data_usage'))
        return True,arg_ok
    if sid.startswith('ToolSandbox:'):
        known={'set_wifi_status':'get_wifi_status','set_cellular_service_status':'get_cellular_service_status','set_low_battery_mode_status':'get_low_battery_mode_status','set_location_service_status':'get_location_service_status'}
        writes=[x for x in expected if x['name'] in known]
        if len(writes)==1:
            w=writes[0];g=known[w['name']];names=[n for n,_,_ in calls]
            if not names or names.count(w['name'])!=1 or any(n not in {g,w['name']} for n in names):return None
            if any(c['name']==g for c in expected) and g not in names[names.index(w['name'])+1:]:return None
            return True,all(a==(w['arguments'] if n==w['name'] else {}) for n,a,_ in calls)
    return None
