"""Turn-based QA and general business-tool rollouts. Targets stay on the controller."""
import asyncio
from functools import lru_cache
import json
from pathlib import Path
from urllib.error import HTTPError

from .contracts import canonical_hash
from .io import post_json, read, rows, sha256_file, write_new
from .render import history_sample

VERSION='direct_turn_terminal_acceptance_v1'


@lru_cache(maxsize=4)
def records(manifest):
    base=Path(manifest).parent
    info=read(manifest)
    for path, expected in info['sha256'].items():
        if sha256_file(base/path)!=expected:
            raise ValueError('Direct-turn source changed: '+path)
    public={r['sample_id']:r for r in rows(base/'public/train.jsonl')}
    private={r['sample_id']:r for r in rows(base/'private/train.jsonl')}
    if set(public)!=set(private) or len(private)!=200:
        raise ValueError('The direct-turn manifest must bind exactly 200 distinct samples')
    return public,private


async def collect_group(config, task, directory, endpoints, *, policy_version, batch_id):
    from data.turn_based_general_v1 import qa_reward
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    sid=task['sample_id']
    public,private=records(config['curriculum']['direct_manifest'])
    example,ref=public[sid],private[sid]
    selector=config['curriculum'].get('direct_harness','gander')
    harness=qa_reward.load_harness(selector)
    prompt=qa_reward.policy_input(example,selector)
    endpoint=endpoints[task['policy_worker']]
    group_id=batch_id+'-'+sid
    stored=directory/'group.scored.json'
    if stored.is_file():
        saved=read(stored)
        if saved['group_id']!=group_id or saved['policy_version']!=policy_version or saved['task_hash']!=canonical_hash(task):
            raise ValueError('Direct group does not match the requested policy or task')
        return saved

    source = ref['source']
    if source == 'nvidia':
        from data.turn_based_general_v1.workplace import Workplace, grade as grade_workplace
    elif source == 'envscaler':
        from data.turn_based_general_v1.envscaler import EnvScaler
    elif source != 'suiji':
        raise ValueError('Unknown direct training source: ' + source)

    async def policy_call(route, payload):
        loop = asyncio.get_running_loop()
        deadline = loop.time() + config['rollout'].get('no_progress_seconds', 120)
        retries = config['rollout'].get('technical_retries', 3)
        for attempt in range(retries + 1):
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise TimeoutError('No policy response before the idle deadline')
            try:
                async with asyncio.timeout(remaining):
                    return await asyncio.to_thread(post_json, endpoint + route, payload, timeout=remaining)
            except OSError as error:
                if (attempt == retries or loop.time() >= deadline
                        or isinstance(error, HTTPError) and error.code < 500 and error.code not in (408, 429)):
                    raise
                await asyncio.sleep(min(2 ** attempt, max(0, deadline - loop.time())))

    async def branch(index):
        bid=group_id+'-b'+str(index)
        folder=directory/f'branch-{index}'
        result_path=folder/'result.json'
        if result_path.is_file():
            value=read(result_path)
            if value['branch_id']!=bid or value['policy_version']!=policy_version or value['task_hash']!=canonical_hash(task):
                raise ValueError('Cannot resume a direct branch from a different task or policy')
            return value
        folder.mkdir(exist_ok=True)
        history=list(prompt['messages'][1:])
        messages=[]
        actions=[]
        env = None
        if source == 'nvidia':
            env = Workplace()
        elif source == 'envscaler':
            env = EnvScaler(ref['original_id'])
        delegated=False
        terminal=False
        for step in range(config['rollout']['max_model_steps']):
            ident=f'{bid}-d{step}'
            sample=history_sample(history,prompt['messages'][0]['content'],prompt['tools'],{},
                                  sample_id=ident,text_user=True)
            seed=int(canonical_hash([config['seed'],sid,index,step])[:15],16)
            try:
                prefix = await policy_call('/prefix', {'sample': sample})
                if prefix['policy_version'] != policy_version:
                    raise ValueError('Direct policy version changed')
                candidate = await policy_call('/sample', {**prefix, 'candidate_id': ident,
                    'decision_id': ident, 'index': index, 'seed': seed, 'sampling': config['sampling']})
            except (OSError, json.JSONDecodeError) as error:
                return finish(index, bid, actions, {'status': 'infrastructure_error', 'y': None,
                              'reason': type(error).__name__}, messages)
            if (candidate.get('policy_version')!=policy_version or candidate.get('prefix_hash')!=prefix['prefix_hash']
                    or not candidate.get('generation_complete')):
                return finish(index,bid,actions,{'status':'infrastructure_error','y':None,
                              'reason':candidate.get('stop_reason','incomplete_generation')},messages)
            actions.append({'chunk':step,'prefix':prefix['prefix'],'token_ids':candidate['token_ids'],
                            'old_logprobs':candidate['old_logprobs']})
            text=[]; calls=[]
            for item in candidate['output']:
                if item.get('type')=='message':
                    text.extend(x['text'] for x in item['content'] if x.get('type') in ('text','output_text'))
                elif item.get('type')=='function_call':
                    calls.append({'id':item['call_id'],'function':{'name':item['name'],'arguments':item['arguments']}})
            raw = candidate.get('raw_text') if harness.protocol=='venus_delegate' else None
            _, tagged=harness.assistant_text([raw] if raw is not None else text)
            delegated=bool(tagged or any(harness.is_delegation(c['function']['name']) for c in calls))
            messages.append({'role':'assistant','content':''.join(text),'tool_calls':calls})
            if raw is not None:
                messages[-1]['raw_text']=raw
            history.extend(candidate['output'])
            if delegated or example['task']=='qa' or not calls:
                terminal=True
                break
            for call in calls:
                fn=call['function']; args=fn['arguments']
                try:
                    args=json.loads(args) if isinstance(args,str) else args
                except ValueError:
                    args=None
                output=env.call(fn['name'],args)
                history.append({'type':'function_call_output','call_id':call['id'],
                                'output':json.dumps(output,ensure_ascii=False,default=str)})
        if example['task']=='qa':
            reward=await asyncio.to_thread(qa_reward.grade,example,ref,{'complete':terminal,'harness':selector,
                                         'sample_id':sid,'messages':messages},harness=selector)
        elif not terminal or delegated:
            reward={'status':'valid','y':0,'delegated':delegated,'step_limit':not terminal}
        elif ref['source']=='envscaler':
            reward=env.grade()
        else:
            evidence=grade_workplace(env.calls,ref['reference_calls'],delegated=delegated)
            reward={'status':'valid','y':int(evidence['pass']),**evidence}
        return finish(index,bid,actions,reward,messages)

    def finish(index,bid,actions,reward,messages):
        value={'branch_id':bid,'policy_version':policy_version,'task_hash':canonical_hash(task),
               'task_reward':reward,'messages':messages,'prediction':{'policy_version':policy_version,'actions':actions}}
        write_new(directory/f'branch-{index}'/'result.json',value)
        return value

    branches=await asyncio.gather(*(branch(i) for i in range(4)))
    result={'group_id':group_id,'sample_id':sid,'task_hash':canonical_hash(task),'policy_version':policy_version,
            'branches':branches}
    write_new(stored,result)
    return result
