"""Bind the CURRENT release directly; reuse native training task environments only.

Unlike the former RL adapter, no simulator/episode AST is copied from an older
collector. The very same benchmark modules, prompts, recovery and lifecycle run.
Benchmark's online simulator assessments remain in its conversation state for
protocol parity; experience is logged only; it never enters the terminal-y advantage.
"""
from pathlib import Path
import asyncio, copy, hashlib, importlib, json, sys, time

def provenance(root):
    root=Path(root).resolve()
    paths=[root/'src/gander_chitchat.py']
    for relative in ('src/gander_benchmark/runtime','vendor/gander_e2e/gander_e2e',
                     'vendor/gander_e2e/vendor/gander_sim/e2e_v6','vendor/gander_e2e/prompts/e2e_v6',
                     'vendor/gander_e2e/vendor/snapshot_runtime'):
        paths.extend(p for p in (root/relative).rglob('*') if p.is_file() and p.suffix in {'.py','.md'})
    return {'benchmark_root':str(root),'mode':'direct_current_benchmark_import',
            'sha256':{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}}

def bind(config, source_root, branchdir):
    root=Path(config['benchmark_root']).resolve()
    expected=config['benchmark_provenance']
    if provenance(root)!=expected: raise ValueError('Pinned current benchmark sources changed')
    sys.path[:0]=[str(root/'src'),str(root.parent/'scripts')]
    from gander_voice.operator_settings import configure
    models = config.get('actor_models')
    configure(credentials=not models)
    for entry in (str(root/'scripts'), str(root.parent/'scripts'), str(root/'src')):
        while entry in sys.path:
            sys.path.remove(entry)
        sys.path.insert(0, entry)
    gb = sys.modules.get('gander_benchmark')
    if gb is not None and getattr(gb, '__file__', None):
        if not Path(gb.__file__).resolve().is_relative_to((root/'src').resolve()):
            for mod_name in [k for k in list(sys.modules) if k == 'gander_benchmark' or k.startswith('gander_benchmark.')]:
                sys.modules.pop(mod_name, None)
    from gander_benchmark.runtime.bootstrap import bind_runtime
    collection=config['collection_runtime']
    runtime=bind_runtime(root,runtime_config=collection)
    from gander_snapshot import backend_adapter,common
    from train_collect import environment
    environment.install(backend_adapter)
    for name in ('prepare_environment','create_backend','snapshot_environment','cleanup_environment'):
        setattr(runtime,name,getattr(backend_adapter,name))
    from gander_benchmark.runtime.components import portable_frontend_boundary
    from gander_benchmark.runtime.quiescence import draining_service_type
    from gander_benchmark.runtime.technical_retry import settings,validate_fallback,backend_failure_reason
    from gander_benchmark.runtime.simulator_retry import install
    from gander_benchmark.runtime.hooks import simulator_failure_reason
    options=settings(collection)
    if models:
        from .openai_actors import bind_codex_models, install_actor_routes, relay_kwargs
        from gander_benchmark.runtime import technical_retry
        install_actor_routes(technical_retry, models)
        bind_codex_models(models)
        runtime.load_api_kwargs = lambda _script=None: relay_kwargs('backbrain')
    else:
        validate_fallback(options)
    runtime.frontend_boundary=portable_frontend_boundary
    from .fast_simulator import fast_simulator_enabled, install_fast_single_simulator
    if fast_simulator_enabled(config):
        install_fast_single_simulator(runtime, config, models)
    base=draining_service_type(runtime.E2EServiceTurnClient)
    class CanonicalService(base):
        def __init__(self, config, *args, **kwargs):
            from .simulator_recovery import user_tool_schema
            if models:
                config = {**config, 'reference_model': models['user_simulator']}
                kwargs['api_kwargs'] = relay_kwargs('user_simulator')
            if 'user_tools' in kwargs:
                kwargs['user_tools'] = [user_tool_schema(tool) for tool in kwargs['user_tools']]
            super().__init__(config, *args, **kwargs)
    runtime.E2EServiceTurnClient=CanonicalService
    from .simulator_recovery import simulator_type
    native_simulator = runtime.E2ESimulator
    runtime.E2ESimulator = simulator_type(native_simulator, install(runtime, native_simulator, options), options)
    base_adapter=runtime.LiveAdapter
    active_adapters=[]
    class TrainingEnvironmentAdapter(base_adapter):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self._grl_changed=asyncio.Event()
            active_adapters.append(self)

        def _grl_notify(self):
            ev=self._grl_changed
            self._grl_changed=asyncio.Event()
            ev.set()

        async def _grl_wait_changed(self,replay):
            if replay.released:
                return
            t1=asyncio.create_task(self._grl_changed.wait())
            t2=asyncio.create_task(replay._changed.wait())
            try:
                done,pending=await asyncio.wait([t1,t2],timeout=replay.timeout,return_when=asyncio.FIRST_COMPLETED)
                for task in pending:
                    task.cancel()
                if pending:
                    await asyncio.gather(*pending,return_exceptions=True)
                if not done:
                    raise TimeoutError('Timed out waiting for live single-task E2E adapter event during replay')
            except BaseException:
                for task in (t1,t2):
                    if not task.done():
                        task.cancel()
                await asyncio.gather(t1,t2,return_exceptions=True)
                raise

        async def _grl_wait_public_len(self,target_len,replay):
            while len(self.public)<target_len and not replay.released:
                await self._grl_wait_changed(replay)

        def emit(self,kind,**payload):
            event=super().emit(kind,**payload)
            self._grl_notify()
            return event

        async def mirror_public(self,message):
            self._grl_notify()
            return await super().mirror_public(message)

        async def watch(self,update):
            if config.get('predicate_sibling'):
                from .predicate_tape import actors
                replay=getattr(actors,'e2e_replay',None)
                if replay is not None and replay.child:
                    while not actors.released and not self.closed:
                        await replay.wait_released(timeout=0.5)
                    if self.closed:
                        return
                    if replay.last_replayed_serial>self.serial:
                        self.serial=replay.last_replayed_serial
            return await super().watch(update)

        async def deliver(self,request):
            if config.get('predicate_sibling'):
                from .runtime import atomic
                self.frontend._grl_episode_state=self.state
                ident=request['delivery_id']
                if not ident or Path(ident).name!=ident:raise ValueError('Invalid delivery ID')
                pending=self.state.data.get('pending_delivery') or {}
                if pending.get('delivery_id')==ident:
                    target=Path(branchdir)/'predicate_bindings'
                    target.mkdir(exist_ok=True)
                    atomic(target/(ident+'.json'),{**pending,'delivery_id':ident})
            return await super().deliver(request)
        def current_files(self):
            if self.config['environment_kind']=='terminal':return environment.current_files(self.bundle)
            return super().current_files()
        def finish_collection(self,request=None,*,origin='harness'):
            reason=simulator_failure_reason(self.state.data) or backend_failure_reason(self.bundle)
            if reason and self.state.active() and not self.completion_sent:
                self.completion_sent=True
                self.trace('technical_stop',actor='harness',reason_code=reason,whole_episode_restarted=False)
                return self.emit('infrastructure_error',code=reason)
            return super().finish_collection(request,origin=origin)
    runtime.LiveAdapter=TrainingEnvironmentAdapter
    if config.get('predicate_sibling'):
        from .predicate_tape import actors

        def _live_adapter():
            return active_adapters[-1] if active_adapters else None

        base_event_adapter=runtime.FileEventAdapter
        class OrderedFileEventAdapter(base_event_adapter):
            def __init__(self,*args,**kwargs):
                super().__init__(*args,**kwargs)
                self._live_buffer=[]
                self._seen_delivery_receipts=set()

            def _pump_live(self):
                fresh=super().drain()
                if fresh:
                    super().commit()
                    for ev in fresh:
                        kind=ev.get('type')
                        if kind=='execution_status':
                            continue
                        if kind=='delivery_receipt' and (ev.get('delivery_id'),ev.get('accepted')) in self._seen_delivery_receipts:
                            continue
                        self._live_buffer.append(ev)

            def _pop_matching_live(self,rec_ev):
                kind=rec_ev.get('type')
                if kind=='execution_status':
                    return {**rec_ev,'episode_id':self.episode_id}
                for idx,live in enumerate(self._live_buffer):
                    if live.get('type')!=kind:
                        continue
                    if kind=='ready':
                        self._live_buffer.pop(idx)
                        return {**rec_ev,'episode_id':self.episode_id}
                    if kind=='delivery_receipt':
                        key=(rec_ev.get('delivery_id'),rec_ev.get('accepted'))
                        if (live.get('delivery_id'),live.get('accepted'))==key:
                            self._live_buffer.pop(idx)
                            self._seen_delivery_receipts.add(key)
                            return {**rec_ev,'episode_id':self.episode_id}
                        continue
                    if kind=='public_message':
                        lm,rm=live.get('message') or {},rec_ev.get('message') or {}
                        if lm.get('id')!=rm.get('id') or lm.get('text')!=rm.get('text'):
                            raise ValueError(f"Replayed public_message diverged: expected {rm.get('id')}, got {lm.get('id')}")
                        self._live_buffer.pop(idx)
                        return {**rec_ev,'episode_id':self.episode_id,'message':lm}
                    self._live_buffer.pop(idx)
                    return {**live,'event_id':rec_ev['event_id'],'episode_id':self.episode_id}
                if kind=='delivery_receipt' and (rec_ev.get('delivery_id'),rec_ev.get('accepted')) in self._seen_delivery_receipts:
                    # lookup_receipt can emit an idempotent duplicate receipt depending on 100ms consume ticks.
                    return {**rec_ev,'episode_id':self.episode_id}
                return None

            async def _materialize_async(self,recorded_events,replay):
                live_adapter=_live_adapter()
                out=[]
                for rec_ev in recorded_events:
                    while True:
                        if replay.released:
                            return None
                        self._pump_live()
                        matched=self._pop_matching_live(rec_ev)
                        if matched is not None:
                            replay.observe_replayed_event(matched)
                            out.append(matched)
                            break
                        if live_adapter is None:
                            await asyncio.sleep(0.02)
                        else:
                            await live_adapter._grl_wait_changed(replay)
                return out

            async def prepare_next_drain(self):
                replay=getattr(actors,'e2e_replay',None)
                if replay is None or not replay.active or replay.released or replay._prepared_drain is not None:
                    return
                nxt=replay.peek()
                if nxt is None or nxt[1]['op']!='drain':
                    return
                idx,entry=nxt
                await replay.wait_order(idx)
                if replay.released or not replay.active:
                    return
                events=await self._materialize_async(entry['events'],replay)
                if events is not None:
                    replay._prepared_drain=(idx,events)

            def drain(self):
                replay=getattr(actors,'e2e_replay',None)
                if replay is not None and replay.active and not replay.released:
                    if replay._prepared_drain is not None:
                        idx,events=replay._prepared_drain
                        replay._prepared_drain=None
                        replay.advance(idx)
                        return events
                    if replay.exhausted:
                        return []
                    nxt=replay.peek()
                    idx,entry=nxt
                    if entry['op']!='drain':
                        raise ValueError(f"Single-task E2E replay diverged: expected {entry['op']}, got drain at step {idx}")
                    self._pump_live()
                    out=[]
                    for rec_ev in entry['events']:
                        matched=self._pop_matching_live(rec_ev)
                        if matched is None:
                            raise ValueError(f"Single-task E2E synchronous drain missing live {rec_ev.get('type')} at step {idx}")
                        replay.observe_replayed_event(matched)
                        out.append(matched)
                    replay.advance(idx)
                    return out
                if self._live_buffer:
                    buffered,self._live_buffer=self._live_buffer,[]
                    return buffered+super().drain()
                events=super().drain()
                if replay is not None and replay.recording:
                    replay.record('drain',events=copy.deepcopy(events))
                return events

            def commit(self):
                replay=getattr(actors,'e2e_replay',None)
                if replay is not None and replay.active and not replay.released:
                    return
                return super().commit()

            async def poll(self,timeout):
                replay=getattr(actors,'e2e_replay',None)
                if replay is not None and replay.active and not replay.released:
                    if replay.exhausted:
                        while replay.active and not replay.released:
                            await replay.wait_released(timeout=0.5)
                    else:
                        idx,entry=replay.peek()
                        if entry['op']!='poll':
                            raise ValueError(f"Single-task E2E replay diverged: expected {entry['op']}, got poll at step {idx}")
                        await replay.wait_order(idx)
                        if replay.active and not replay.released:
                            events=await self._materialize_async(entry['events'],replay)
                            if events is not None:
                                replay.advance(idx)
                                return events
                if self._live_buffer:
                    buffered,self._live_buffer=self._live_buffer,[]
                    return buffered+super().drain()
                deadline=time.monotonic()+timeout
                events=[]
                while time.monotonic()<deadline:
                    events=super().drain()
                    if events:
                        break
                    await asyncio.sleep(min(.2,max(0.0,deadline-time.monotonic())))
                if replay is not None and replay.recording:
                    replay.record('poll',events=copy.deepcopy(events))
                return events

        runtime.FileEventAdapter=OrderedFileEventAdapter

        base_sim=runtime.E2ESimulator
        class OrderedE2ESimulator(base_sim):
            async def _prepare_exp_view(self):
                replay=getattr(actors,'e2e_replay',None)
                if replay is None or not replay.active or replay.released or replay._prepared_exp_view is not None:
                    return
                nxt=replay.peek()
                if nxt is None or nxt[1]['op']!='exp_view':
                    return
                idx,entry=nxt
                await replay.wait_order(idx)
                if replay.released or not replay.active:
                    return
                live_adapter=_live_adapter()
                if live_adapter is not None:
                    await live_adapter._grl_wait_public_len(entry['public_len'],replay)
                if replay.released or not replay.active:
                    return
                replay._prepared_exp_view=(idx,entry['public_len'])

            def _experience_view(self):
                replay=getattr(actors,'e2e_replay',None)
                if replay is not None and (replay.recording or (replay.active and not replay.released)):
                    provider=getattr(self,'experience_public_history',None)
                    history=provider() if callable(provider) else self.state.data.get('public_history',[])
                    if replay.recording:
                        replay.record('exp_view',public_len=len(history))
                    elif replay.active and not replay.released:
                        if replay._prepared_exp_view is not None:
                            idx,target_len=replay._prepared_exp_view
                            replay._prepared_exp_view=None
                            replay.advance(idx)
                            history=history[:target_len]
                        elif not replay.exhausted:
                            idx,entry=replay.peek()
                            if entry['op']!='exp_view':
                                raise ValueError(f"Single-task E2E replay diverged: expected {entry['op']}, got exp_view at step {idx}")
                            if len(history)<entry['public_len']:
                                raise ValueError(f"Single-task E2E exp_view missing public history ({len(history)} < {entry['public_len']}) at step {idx}")
                            replay.advance(idx)
                            history=history[:entry['public_len']]
                    return {'script':{'persona':copy.deepcopy(getattr(self.state,'script',{}).get('persona',{}))},
                            'data':{'public_history':copy.deepcopy(history),
                                    'observations':copy.deepcopy(self.state.data.get('observations',{}))}}
                return super()._experience_view()

            async def score_pending_public_replies(self):
                await self._prepare_exp_view()
                return await super().score_pending_public_replies()

            async def turn(self,prompt_name,packet,**kwargs):
                phase=kwargs.get('phase')
                failed=False
                cancelled=False
                try:
                    return await super().turn(prompt_name,packet,**kwargs)
                except asyncio.CancelledError:
                    cancelled=True
                    raise
                except Exception:
                    failed=True
                    raise
                finally:
                    if not cancelled and (phase=='SCORE' or (phase=='CLASSIFY' and failed)):
                        await self._prepare_exp_view()

            async def decide(self,event):
                cancelled=False
                try:
                    return await super().decide(event)
                except asyncio.CancelledError:
                    cancelled=True
                    raise
                finally:
                    if not cancelled:
                        adapter=getattr(self,'_grl_event_adapter',None)
                        if adapter is not None:
                            await adapter.prepare_next_drain()

            async def generate(self,plan):
                cancelled=False
                try:
                    return await super().generate(plan)
                except asyncio.CancelledError:
                    cancelled=True
                    raise
                finally:
                    if not cancelled:
                        adapter=getattr(self,'_grl_event_adapter',None)
                        if adapter is not None:
                            await adapter.prepare_next_drain()

        runtime.E2ESimulator=OrderedE2ESimulator

        had_chitchat=bool(getattr(runtime.Runner,'handles_chitchat',False))
        core_runner=runtime.Runner.__mro__[1] if had_chitchat else runtime.Runner

        class OrderedCoreRunner(core_runner):
            def __init__(self,state,simulator,adapter,*args,**kwargs):
                super().__init__(state,simulator,adapter,*args,**kwargs)
                simulator._grl_event_adapter=adapter

            async def probe_observer(self):
                replay=getattr(actors,'e2e_replay',None)
                if replay is not None and replay.active and not replay.released and not replay.exhausted:
                    idx,entry=replay.peek()
                    if entry['op']!='probe_observer':
                        raise ValueError(f"Single-task E2E replay diverged: expected {entry['op']}, got probe_observer at step {idx}")
                    await replay.wait_order(idx)
                    if replay.active and not replay.released:
                        self.observer_fingerprint=entry.get('fingerprint')
                        changed=bool(entry.get('changed'))
                        self.needs_decision|=changed
                        replay.advance(idx)
                        if hasattr(self.adapter,'prepare_next_drain'):
                            await self.adapter.prepare_next_drain()
                        return changed
                changed=await super().probe_observer()
                if replay is not None and replay.recording:
                    replay.record('probe_observer',changed=bool(changed),fingerprint=self.observer_fingerprint)
                return changed

            async def reconcile(self):
                cancelled=False
                try:
                    return await super().reconcile()
                except asyncio.CancelledError:
                    cancelled=True
                    raise
                finally:
                    if not cancelled and hasattr(self.adapter,'prepare_next_drain'):
                        await self.adapter.prepare_next_drain()

            async def deliver(self,plan):
                cancelled=False
                try:
                    return await super().deliver(plan)
                except asyncio.CancelledError:
                    cancelled=True
                    raise
                finally:
                    if not cancelled and hasattr(self.adapter,'prepare_next_drain'):
                        await self.adapter.prepare_next_drain()

        if had_chitchat:
            import gander_chitchat
            saved_state_cls=runtime.EpisodeState
            runtime.Runner=OrderedCoreRunner
            gander_chitchat.install(runtime)
            runtime.EpisodeState=saved_state_cls
            chitchat_runner=runtime.Runner

            class OrderedChitchatRunner(chitchat_runner):
                def __init__(self,*args,**kwargs):
                    super().__init__(*args,**kwargs)
                    idle_poll=getattr(self,'idle_poll',None)
                    if idle_poll is not None:
                        orig_choose=idle_poll.choose
                        def ordered_choose(allowed,delivered):
                            replay=getattr(actors,'e2e_replay',None)
                            if replay is not None and replay.active and not replay.released and not replay.exhausted:
                                idx,entry=replay.peek()
                                if entry['op']!='idle_poll':
                                    raise ValueError(f"Single-task E2E replay diverged: expected {entry['op']}, got idle_poll at step {idx}")
                                node_id=entry.get('node_id')
                                replay.advance(idx)
                                if node_id is None:
                                    return None
                                match=next((n for n in idle_poll.nodes if n.get('id')==node_id),None)
                                if match is None:
                                    raise ValueError(f"Replayed chitchat node missing: {node_id}")
                                return match
                            node=orig_choose(allowed,delivered)
                            if replay is not None and replay.recording:
                                replay.record('idle_poll',node_id=(node['id'] if isinstance(node,dict) else None))
                            return node
                        idle_poll.choose=ordered_choose

                async def probe_observer(self):
                    cancelled=False
                    try:
                        return await super().probe_observer()
                    except asyncio.CancelledError:
                        cancelled=True
                        raise
                    finally:
                        if not cancelled and hasattr(self.adapter,'prepare_next_drain'):
                            await self.adapter.prepare_next_drain()

            runtime.Runner=OrderedChitchatRunner
        else:
            runtime.Runner=OrderedCoreRunner
    # All shared-file mutations stay in this attempt; helper assets remain read-only.
    common.PROJECT_ROOT=Path(__file__).resolve().parents[1]
    limiter_path=Path(config['node_limiter_source'])
    spec=importlib.util.spec_from_file_location('_grl_current_node_limiter',limiter_path)
    limiter=importlib.util.module_from_spec(spec);spec.loader.exec_module(limiter)
    node = config['_docker_node']
    if config.get('nex'):
        # The frozen limiter requires a numeric node name. Each independent daemon has its own pool.
        import re
        match = re.fullmatch(r'nex-([a-z0-9]+)', node)
        if not match:
            raise ValueError('Missing NEX instance identity for request permits')
        node = 'node'+str(int.from_bytes(match.group(1).encode(), 'big'))
    limiter.install(node=node,run_id=Path(config['run_root']).name,
        cap=config['docker']['max_processes_per_node'],audit_path=Path(branchdir)/'qwen_request_permits.jsonl')
    prior=runtime.runtime_manifest
    runtime.runtime_manifest=lambda:{**prior(),'grl_benchmark_contract':expected,
        'task_environment':'original frozen RL source task, current benchmark harness',
        'reward':'native_y_and_local_checklist','online_experience_used_as_reward':False}
    # Literal-note adapter requires these installation receipts; it will invoke
    # actual current methods, not the old RL experience implementation.
    runtime._grl_benchmark_lifecycle={'status':'installed','pipeline':'e2e','provenance':expected}
    runtime._grl_benchmark_experience={'source':'current benchmark native online hooks; reward ignored'}
    return runtime
