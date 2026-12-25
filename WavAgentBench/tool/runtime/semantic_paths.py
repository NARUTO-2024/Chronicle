"""Compare trace variants by the observed entity, operative arguments and resulting business state."""
import ast
import json
import re
from datetime import datetime, timezone

def records(content):
    if not isinstance(content,str):return content
    for parse in (json.loads,ast.literal_eval):
        try:return parse(content)
        except (ValueError,TypeError,SyntaxError):pass
    return content

def relative_tools(private,run,seen):
    if not private['upstream_task_id'].startswith('ToolSandbox:') or not seen:return
    table=run.get('tool_mapping',{})
    resolve=lambda name:table.get(name,name)
    expected=[(resolve(c['name']),c['arguments']) for c in private['allowed_paths'][0]]
    actual=[(resolve(c['name']),c['arguments'],c.get('receipt',{})) for c in seen]
    desired,want=expected[-1];errors=any(v.get('error') for n,a,v in actual)
    utility={'get_current_timestamp','timestamp_to_datetime_info','datetime_info_to_timestamp','shift_timestamp','timestamp_diff'}
    if desired in {'add_reminder','search_reminder','search_messages'} and set(n for n,a in expected[:-1])<=utility:
        main=[(a,o) for n,a,o in actual if n==desired]
        names={n for n,a,o in actual}
        if not main or not names<=utility|{desired}:return
        if 'get_current_timestamp' in [n for n,a in expected] and 'get_current_timestamp' not in names:return
        if desired=='add_reminder' and len(main)!=1:return
        args,receipt=main[-1];equiv=args==want
        if desired=='search_reminder' and not equiv:
            # The two familiar end-of-day conventions are equivalent on these frozen fixture rows
            # only if the time range contains precisely the same record IDs.
            obs=records(receipt.get('content'));expected_rows=records(private.get('observations',[''])[-1])
            if isinstance(obs,list) and isinstance(expected_rows,list) and obs==expected_rows:
                a=dict(args);w=dict(want);bounds=[k for k in a if k.endswith('upperbound')]
                if len(bounds)==1:
                    key=bounds[0]
                    if key in w and all(isinstance(z.get(key),(float,int)) for z in [a,w]) and abs(a[key]-w[key])<=1:a[key]=w[key]
                    if 'recency_upcoming' in private['upstream_task_id'] and key not in w:
                        end=a[key];start=w.get('reminder_timestamp_lowerbound')
                        if start and start<=end<start-start%86400+86400+600:a.pop(key)
                equiv=a==w
        if desired=='search_messages' and args.keys()==want.keys()=={'content'}:
            observed=records(receipt.get('content'));gold=records(private.get('observations',[''])[-1])
            equiv=bool(observed and observed==gold and args['content'].lower().rstrip('s')==want['content'].lower().rstrip('s'))
        return True,equiv and not errors
    if desired=='modify_contact' and len(expected)==1:
        writes=[a for n,a,o in actual if n==desired];lookups=[a for n,a,o in actual if n=='search_contacts']
        if len(writes)==1 and all(n in {desired,'search_contacts'} for n,a,o in actual):
            return True,not errors and writes==[want] and all(a=={'person_id':want.get('person_id')} for a in lookups)

def truth(private,run,reply):
    """Check any identifiers and clock readings explicitly added to a reminder answer."""
    calls=run['actual_calls'];table=run.get('tool_mapping',{})
    if not private['upstream_task_id'].startswith('ToolSandbox:'):return True
    obs=[(table.get(c['name'],c['name']),records(c['receipt'].get('content'))) for c in calls if not c['receipt'].get('error')]
    uuids=re.findall(r'\b[\da-f]{8}(?:-[\da-f]{4}){3}-[\da-f]{12}\b',reply,re.I)
    if uuids and not all(i in str(calls) for i in uuids):return False
    look=[v for n,v in obs if n=='search_reminder' and isinstance(v,list) and len(v)==1]
    if look:
        record=look[-1][0];clocks=re.findall(r'\b(\d{1,2}):(\d\d)\s*(AM|PM)\b',reply,re.I)
        times=[datetime.fromtimestamp(record[k],timezone.utc) for k in ('creation_timestamp','reminder_timestamp') if record.get(k)]
        if any(not any((int(h)%12+(12 if ampm.upper()=='PM' else 0),int(m))==(t.hour,t.minute) for t in times) for h,m,ampm in clocks):return False
    return True

def observations_match(private,seen):
    obs=[c.get('receipt',{}).get('content') for c in seen if not c.get('receipt',{}).get('error')]
    for ref in private.get('observations',[]):
        if ref in obs:continue
        if isinstance(ref,str) and re.fullmatch(r"['\"]?[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}['\"]?",ref,re.I):
            if any(c['name']=='add_reminder' and isinstance(records(c.get('receipt',{}).get('content')),str) and re.fullmatch(r'[0-9a-f-]{36}',records(c['receipt']['content'])) for c in seen):continue
        return False
    return True
