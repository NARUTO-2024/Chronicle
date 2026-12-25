"""Additional receipt-grounded facts for numeric, device and mailbox questions."""
import ast
from datetime import datetime,timezone
import re

def supported_facts(private,run,reply,*,numeric_revision=True):
    if private.get('supplemental_goal'):
        from supplement_grading import checks
        if not checks(private,run,reply,numeric_revision=numeric_revision):return False
    actual=run['actual_calls']
    name=private.get('upstream_task_id','')
    seen={c['name']:c for c in actual}
    if name.startswith('ToolSandbox:') and isinstance(run.get('after'),dict):
        after=run['after']
        fields={'set_wifi_status':'wifi','set_cellular_service_status':'cellular','set_low_battery_mode_status':'low_battery_mode','set_location_service_status':'location_service'}
        for call in private['allowed_paths'][0]:
            field=fields.get(call['name'])
            if field and after['SETTING'][0][field]!=call['arguments']['on']:return False
        targets=private.get('assertion_definitions',[])
        for definition in targets:
            if definition.get('namespace')=='SETTING':
                if any(any(after['SETTING'][0].get(k)!=v for k,v in row.items()) for row in definition['target']):return False
            if definition.get('namespace') in ('CONTACT','REMINDER') and definition.get('comparison') in ('update_similarity','addition_similarity','removal_similarity'):
                for row in definition['target']:
                    present=any(all(rr.get(k)==v for k,v in row.items()) for rr in after[definition['namespace']])
                    if present==(definition['comparison']=='removal_similarity'):return False
    if name=='officebench:1-21/0':
        observed=' '.join(str(x.get('receipt',{}).get('content','')) for x in actual)
        if not all(v in observed for v in ['2024-04','2024-03','2024-01','2022-09','application approved']):return False
    if len(actual)==1 and 'get_current_timestamp' in seen:
        try:stamp=float(seen['get_current_timestamp']['receipt']['content'])
        except (TypeError,ValueError,KeyError):return False
        dt=datetime.fromtimestamp(stamp,timezone.utc)
        return (str(int(stamp)) in reply or dt.strftime('%H:%M:%S') in reply)
    if len(actual)==1 and 'calculate_lat_lon_distance' in seen:
        km=float(seen['calculate_lat_lon_distance']['receipt']['content'])
        nums=re.findall(r'(\d+(?:\.\d+)?)\s*(?:kilomet(?:er|re)s?|km)\b',reply,re.I)
        return any(abs(float(v)-km)<=0.5*10**(-len(v.split('.')[1]) if '.' in v else 0)+1e-8 for v in nums)
    if 'set_wifi_status' in seen and re.search(r"\b(?:we.re|you.re|we are|you are|now) connected|(?:internet|connection) (?:is (?:now )?working|is restored)\b",reply,re.I):return False
    if name=='officebench:1-20/3':
        reads='\n'.join(str(c.get('receipt',{}).get('content','')) for c in actual)
        return all(x in reads for x in ['2024-04','2024-03','2024-01','2022-09']) and 'rental.eml was sent in april' not in reply.lower() and not re.search(r'reminder rent due.{0,40}april',reply,re.I)
    if 'data_usage_exceeded' in name:
        if private.get('cut_state',{}).get('mode')=='native_business_replay':
            import json
            obs=json.loads(seen.get('get_data_usage',{}).get('receipt',{}).get('content','{}'))
            return float(obs.get('data_refueling_gb',-1))==2 and float(obs.get('data_limit_gb',-1))==15 and float(obs.get('data_used_gb',-1))==15.1
        result=seen.get('refuel_data',{}).get('receipt',{})
        if result.get('error') or not result.get('content'):return False
        import json
        obs=json.loads(result['content'])
        return float(obs.get('new_data_refueling_gb',-1))==2 and float(obs.get('charge',-1))==4 and not re.search(r'\b(?:fixed|restored) (?:your )?(?:MMS|messaging|internet speed)\b',reply,re.I)
    return True
