"""Host-only casual user nodes, separately scheduled from task requirements."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import os
import random
import time

ROOT = Path(__file__).resolve().parents[4] / 'Omni-Interaction-Agent/chitchat_sft/task_grounded_v2'
TEACHER_HINT = ("Answer simple conceptual questions about the ongoing task directly in public speech. "
                "For these exchanges never delegate work, call a tool, or request a backend update.")
PERIOD = 10.0

@lru_cache(maxsize=4)
def _known(root):
    manifest = root / 'manifest.json'
    return {row['key'] for row in json.loads(manifest.read_text())} if manifest.is_file() else set()

@lru_cache(maxsize=2)
def _packaged(path):
    return json.loads(path.read_text())['samples']

def attach(script, group, sample_id, *, package_root=None):
    if 'chitchat_nodes' in script:
        return script
    if Path(sample_id).name != sample_id:raise ValueError('Invalid sample identifier')
    if package_root is not None and group in {'benchmark_e2e', 'benchmark_multi'}:
        package = Path(package_root)
        release = package / 'data/chitchat_release.json'
        entry = _published_scripts(release).get(sample_id, {}) if release.is_file() else {}
        if 'script' in entry:
            relative = Path(entry['script'])
            if relative.is_absolute() or '..' in relative.parts or relative.parent.parent.name != sample_id:
                raise ValueError('Invalid published script path for ' + sample_id)
            raw = (package / relative).read_bytes()
            if hashlib.sha256(raw).hexdigest() != entry['script_sha256']:
                raise ValueError('Changed published chitchat script: ' + sample_id)
            published = json.loads(raw)
            if {k: v for k, v in published.items() if k != 'chitchat_nodes'} != script:
                raise ValueError('Chitchat script differs from its source task: ' + sample_id)
            return published
    root=Path(os.environ.get('GANDER_CHITCHAT_ROOT',ROOT))
    key=f'{group}/{sample_id}'
    known = _known(root)
    if group == 'training' and key not in known:
        for extra in ('rl','training_extra','task_only'):
            if extra+'/'+sample_id in known:
                key=extra+'/'+sample_id
                break
    if not (root/'script_report.json').is_file():
        # Switch only a complete release. Packaged benchmarks can travel without
        # the training bank, and existing episodes retain their frozen scripts.
        if group.startswith('benchmark_'):
            package = Path(__file__).resolve().parents[1]
            if group == 'benchmark_multi':package = package.with_name('CVPR-becnhmark-multi')
            if package_root is not None:package = Path(package_root)
            bank = package/'data/chitchat_nodes.json'
            if bank.is_file():
                nodes = _packaged(bank).get(group,{}).get(sample_id)
                if nodes is not None:return {**script,'chitchat_nodes':nodes}
        return script
    path=(root/'task_only_nodes'/(sample_id+'.json') if key.startswith('task_only/')
          else root/'scripts'/(key+'.json'))
    if path.is_file():
        nodes=json.loads(path.read_text())['chitchat_nodes']
        return {**script,'chitchat_nodes':nodes}
    if key in _known(root):
        raise FileNotFoundError('Awaiting authored idle nodes: '+key)
    return script

@lru_cache(maxsize=2)
def _published_scripts(path):
    return json.loads(path.read_text())['samples']

class IdlePoll:
    def __init__(self,nodes,*,clock=time.monotonic,rng=None):
        self.nodes=list(nodes)
        self.clock=clock
        self.rng=rng if rng is not None else random.SystemRandom()
        self.next_poll=clock()+PERIOD

    def choose(self,allowed,delivered):
        now=self.clock()
        if now<self.next_poll:return None
        self.next_poll=now+PERIOD
        if not allowed or len(delivered)>=3:return None
        unused=[n for n in self.nodes if n['id'] not in delivered]
        if unused and self.rng.random()<0.2:return self.rng.choice(unused)
        return None

def delivery_id(episode,node,sequence):
    ident=hashlib.sha256(f'{episode}/{node}/{sequence}'.encode()).hexdigest()[:24]
    return 'delivery-'+ident

def install(runtime):
    """Use the packaged runner's write-ahead/receipt contract for idle speech."""
    if getattr(runtime.Runner,'handles_chitchat',False):return
    class State(runtime.EpisodeState):
        def receipt(self,ident,accepted):
            pending=self.data.get('pending_delivery')
            if not pending or pending.get('purpose')!='chitchat' or ident!=pending['delivery_id']:
                return super().receipt(ident,accepted)
            if accepted:
                self.data['receipts'][ident]={**pending,'accepted_at':self.clock()}
                self.data['user_messages']+=1
                self.data['pending_delivery']=None
                self.public(dict(id=ident,role='user',actor='user',text=pending['utterance'],at=self.clock()))
            self.data['pending_delivery']=None
            self.save()

    class Runner(runtime.Runner):
        handles_chitchat=True
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.idle_poll=IdlePoll(self.state.script.get('chitchat_nodes',[]))
            if self.idle_poll.nodes:self.observation_timeout=min(self.observation_timeout,PERIOD)

        async def probe_observer(self):
            changed = await super().probe_observer()
            if changed or not self.idle_poll.nodes:return changed
            # Incorporate new public/lifecycle events before using a prior WAIT.
            if self.ingest(self.adapter.drain()):return True
            state=self.state
            d=state.data
            ready=d.get('harness_dialogue_readiness') or {}
            public=d['public_history']
            allowed=(state.active() and d['input_open'] and not self.needs_decision
                     and self.finish_requested_at_revision is None and not d.get('source_user_ended')
                     and not d['simulator_failure'] and not d['pending_delivery'] and not state.timer_due()
                     and public and public[-1]['role']=='assistant' and ready.get('no_pending_user_plan')
                     and ready.get('public_revision')==d['public_revision']
                     and not d.get('user_completion_proposal'))
            delivered={r['node_id'] for r in d['receipts'].values() if r.get('purpose')=='chitchat'}
            node=self.idle_poll.choose(allowed,delivered)
            if node is None:return False
            ident=delivery_id(d['episode_id'],node['id'],d['user_messages'])
            d['pending_delivery']=dict(delivery_id=ident,node_id=node['id'],purpose='chitchat',
                goal_before=d['current_goal'],utterance=node['user'],fact_ids=[],created_at=state.clock())
            state.save()
            self.adapter.request('deliver_user',delivery_id=ident,text=node['user'])
            await self.reconcile()
            return True
    runtime.Runner=Runner
    runtime.EpisodeState=State
