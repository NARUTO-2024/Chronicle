"""Main trajectories only: native benchmark executor plus passive RL evidence.

Local counterfactual candidates still call the existing /sample endpoint and
never instantiate this frontend. No reward or advantage calculation lives here.
"""
import asyncio
import copy
import inspect
import json
import re
from pathlib import Path

from .gander_talker import uses_gander_talker
from .contracts import canonical_hash
from .io import append, post_json, read, require_complete_candidate
from .render import history_sample
from .speech import SpeechClient


def resolve_e2e_instructions(body_instructions, config, *, task_slate=None):
    """Resolve the active RL e2e system prompt from config without mutating frozen benchmark files."""
    override = config.get('e2e_system_prompt')
    if override:
        instructions = override.strip()
        if config.get('e2e_include_task_slate', False) and task_slate is not None:
            instructions = instructions + '\n\nCurrent Gander task slate:\n' + task_slate
        return instructions
    instructions = body_instructions
    prefix_text = config.get('e2e_system_prompt_prefix')
    if prefix_text:
        prefix_text = prefix_text.strip()
        if prefix_text and not instructions.lstrip().startswith(prefix_text):
            instructions = prefix_text + '\n\n' + instructions
    return instructions


def reconcile_decisions(decisions, events):
    """Attach only observed native dispatch/receipt facts to original spans."""
    decisions = copy.deepcopy(decisions)
    by_request = {d['native_request_id']: d for d in decisions}
    action_sequence = 0
    for event in events:
        decision = by_request.get(event.get('request_id'))
        if decision is None:
            raise ValueError('Native output event has no recorded policy generation')
        candidate = decision['candidates'][0]
        kind = event['event_type']
        if kind == 'public_reply':
            candidate['delivered'] = True
            continue
        if decision.get('harness') == 'realtime_venus' and str(event.get('call_id') or '').startswith('venus-mid-'):
            receipts = decision.setdefault('venus_midbrain_receipts', [])
            if kind == 'frontend_tool_call':
                action_sequence += 1
                receipts.append({
                    'action_id': event['call_id'],
                    'action_seq': action_sequence,
                    'native_unit_id': event['request_id'],
                    'status': 'submitted_to_harness',
                })
            elif kind == 'frontend_tool_result':
                receipts.append({
                    'action_id': event['call_id'],
                    'native_unit_id': event['request_id'],
                    'delivery_result': event.get('result'),
                })
            continue
        part = next((p for p in candidate['output']
                     if p.get('type') == 'function_call' and p.get('call_id') == event['call_id']), None)
        if part is None:
            raise ValueError('Native call receipt does not identify an original policy output')
        span = next((s for s in candidate['spans']
                     if s['kind'] == 'coordination' and s['start'] == part['start']), None)
        if span is None:
            raise ValueError('Native call has no sampled coordination token span')
        if kind == 'frontend_tool_call':
            if span.get('submitted'):
                raise ValueError('Duplicate native action submission')
            action_sequence += 1
            span.update(action_id=event['call_id'], action_seq=action_sequence,
                action_type=part['name'], submitted=True,
                native_unit_id=event['request_id'],
                native_unit_size=sum(p.get('type') == 'function_call' for p in candidate['output']),
                delivery_result={'status': 'submitted_to_harness'})
        elif kind == 'frontend_tool_result':
            if not span.get('submitted'):
                raise ValueError('Native tool result appeared before submission')
            span['delivery_result'] = {'status': 'returned', 'result': event['result']}
            candidate['delivered'] = True
        else:
            raise ValueError('Unsupported native delivery event')
    return decisions


def factory(context, base_class=None):
    if base_class is None:
        from snapshot_runtime.qwen_frontend import QwenFrontend
    else:
        QwenFrontend = base_class
    options = context.component.options['rl']
    config = read(options['config_path'])
    branch = Path(options['branch_dir'])
    endpoint = options['policy_endpoint'].rstrip('/')
    speech = SpeechClient(config['speech'], voice_key=options['voice_key'])

    gate=None
    if config.get('predicate_sibling'):
        from .predicate_gate import Gate
        from .predicate_order import has_public_reply
        gate=Gate(config,branch)

    class PolicyClient:
        def __init__(self):
            self.frontend = None
            self.counter = 0
            self.rejected_calls = {}

        async def complete(self, body):
            self.counter += 1
            frontend = self.frontend
            event = frontend.current_input_event()
            ident = options['branch_id'] + '-d' + str(self.counter)
            if gate:
                if gate.child:
                    await gate.order.wait('policy_enter', self.counter)
                if event['source'] == 'user':
                    if gate.child:
                        gate.order.advance('policy_enter', self.counter)
                    else:
                        gate.order.record('policy_enter', self.counter)
            quiescent = False
            if gate:
                quiescent = await gate.align_backend({'decision_id':ident,'input_event':event},frontend)
            async def policy(path, payload):
                if quiescent:
                    # Native participant coroutines stay at the accepted input while the
                    # independent policy server computes the pre-dispatch decision.
                    return post_json(endpoint + path, payload)
                return await asyncio.to_thread(post_json, endpoint + path, payload)
            audios = {i: frontend.user_audio[i] for i, item in enumerate(body['input'])
                      if item.get('role') == 'user'}
            is_venus = config.get('active_harness') == 'realtime_venus' or config.get('active_mode') == 'e2e_venus'
            task_slate = '' if is_venus else frontend.coordinator.task_tools.system_prompt_slate()
            instructions = resolve_e2e_instructions(body['instructions'], config, task_slate=task_slate)
            front_input = body['input']
            front_tools = body['tools']
            if is_venus:
                from .venus_runtime import format_venus_backend
                front_tools = []
                rewritten_input = []
                for item in body['input']:
                    if not isinstance(item, dict):
                        continue
                    itype = item.get('type')
                    role = item.get('role')
                    if itype == 'function_call':
                        # Venus frontbrain never sees Gander tool-call syntax in history
                        continue
                    if itype == 'function_call_output':
                        out_txt = str(item.get('output') or '').strip()
                        if out_txt:
                            rewritten_input.append({'role': 'user', 'content': format_venus_backend(out_txt)})
                        continue
                    if role == 'developer':
                        raw_c = str(item.get('content') or '').strip()
                        body_txt = raw_c
                        try:
                            pj = json.loads(raw_c)
                            if isinstance(pj, dict) and isinstance(pj.get('backend_result'), dict):
                                br = pj['backend_result']
                                body_txt = str(br.get('content') or br.get('summary') or br.get('message') or raw_c)
                        except Exception:
                            pass
                        rewritten_input.append({'role': 'user', 'content': format_venus_backend(body_txt)})
                        continue
                    rewritten_input.append(item)
                front_input = rewritten_input
                audios = {i: frontend.user_audio[orig_i]
                          for orig_i, orig_item in enumerate(body['input'])
                          if orig_i in frontend.user_audio
                          for i, ri in enumerate(front_input) if ri is orig_item}
            sample = history_sample(front_input, instructions, front_tools, audios,
                                    sample_id=ident, rejected_calls=self.rejected_calls)
            snapshot = {'input_event': event, 'instructions': instructions,
                'tools': front_tools, 'task_slate': task_slate,
                'public_and_delivered_history': copy.deepcopy(front_input)}
            if gate and event['source'] != 'user':
                if gate.child:
                    gate.order.advance('policy_enter', self.counter)
                else:
                    gate.order.record('policy_enter', self.counter)
            prefix = await policy('/prefix', {'sample': sample, 'context': snapshot})
            if prefix['policy_version'] != options['policy_version']:
                raise ValueError('Policy changed during a main trajectory')
            candidate = gate.replay(self.counter,prefix) if gate else None
            if candidate is None:
                seed_material = [options['seed'], ident, 0]
                if config.get('sibling_sampling_seed_salt'):
                    seed_material.append(config['sibling_sampling_seed_salt'])
                candidate = await policy('/sample', {
                **prefix, 'candidate_id': ident + '-c0', 'index': 0, 'decision_id': ident,
                'seed': int(canonical_hash(seed_material)[:15], 16),
                'sampling': config['sampling']})
            decision = {'decision_id': ident, 'input_event': event, 'selected': False,
                'native_request_id': frontend.current_request_id,
                'prefix': prefix['prefix'], 'prefix_hash': prefix['prefix_hash'],
                'candidates': [candidate],
                **({'harness': 'realtime_venus'} if is_venus else {})}
            if (candidate.get('status') == 'incomplete_generation'
                    and candidate.get('token_ids') and candidate.get('old_logprobs')):
                # Preserve the unclosed (max_new_tokens) generation in decisions.jsonl
                # so RL can directly penalize rambling instead of discarding & retrying.
                append(branch / 'decisions.jsonl', decision)
            require_complete_candidate(candidate, branch / 'sampling_failures.jsonl', decision_id=ident)
            if gate:
                await gate.before_dispatch(decision,frontend)
            for span in candidate['spans']:
                if span.get('rejected_history_text') and span.get('action_id'):
                    self.rejected_calls[span['action_id']] = span['rejected_history_text']
            consumed = [frontend.user_delivery_ids[i] for i in sorted(frontend.user_delivery_ids)
                        if i < len(body['input'])]
            if consumed:
                decision['literal_note_boundary'] = {'latest_user_delivery_id': consumed[-1],
                    'consumed_user_delivery_ids': consumed}
            append(branch / 'generation_attempts.jsonl', decision)
            if uses_gander_talker(config['speech']) and config['speech'].get('delivery_mode') != 'text_direct':
                for index, part in enumerate(candidate['output']):
                    if part.get('type') == 'message':
                        receipt = await asyncio.to_thread(post_json, endpoint + '/speak', {
                            'prefix': prefix['prefix'], 'candidate': candidate, 'part_index': index,
                            'output_dir': str(branch / 'public_speech')})
                        append(branch / 'audio_events.jsonl', {'kind': 'assistant',
                               'decision_id': ident, 'part_index': index, 'audio': receipt})
            # Actual delivery flags and receipts come exclusively from native
            # executor trace events, after this request returns to that executor.
            dispatch_output = candidate['output']
            if is_venus:
                from .venus_runtime import VenusRLMidbrainAdapter, parse_venus_turn
                parsed_v = parse_venus_turn(str(candidate.get('raw_text') or ''))
                decision['venus_turn'] = parsed_v
                # Only forward public speech to user; translate <delegate> via Realtime-Venus Midbrain
                clean_msg = [{'type': 'message', 'role': 'assistant',
                              'content': [{'type': 'output_text', 'text': parsed_v['public_reply']}]}] if parsed_v['public_reply'] else []
                mid_calls = []
                if parsed_v['has_delegate'] and parsed_v['protocol_valid']:
                    if not hasattr(self, '_venus_midbrain'):
                        self._venus_midbrain = VenusRLMidbrainAdapter(
                            multi_task=bool(len(getattr(frontend.coordinator, 'task_ids', ()) or ()) > 1)
                        )
                    # Sync currently active tasks into midbrain progress_targets
                    active_map = getattr(getattr(frontend.coordinator, 'task_tools', None), 'tasks', None) or {}
                    for tid, tinfo in (active_map.items() if isinstance(active_map, dict) else ()):
                        t_title = tinfo.get('title', tid) if isinstance(tinfo, dict) else getattr(tinfo, 'title', tid)
                        t_status = tinfo.get('status', 'running') if isinstance(tinfo, dict) else getattr(tinfo, 'status', 'running')
                        self._venus_midbrain.register_task(str(tid), title=str(t_title), status=str(t_status))
                    route_res = await asyncio.to_thread(
                        self._venus_midbrain.route_delegate,
                        parsed_v['delegate_text'],
                    )
                    decision['venus_midbrain_route'] = route_res
                    rkind = route_res.get('kind')
                    avail_tools = {t.get('name') for t in (body.get('tools') or []) if isinstance(t, dict) and t.get('name')}
                    clean_name = re.sub(r'[\r\n:：]+', ' ', parsed_v['delegate_text']).strip()
                    clean_name = re.sub(r'\s+', ' ', clean_name)[:56].strip() or 'user-task'
                    delegate_lower = parsed_v['delegate_text'].lower()
                    is_cancel_req = (
                        'task_resolve' in avail_tools
                        and bool(active_map)
                        and any(w in delegate_lower for w in ('cancel', 'abort', 'stop the task', 'terminate'))
                    )
                    if is_cancel_req:
                        target_t = route_res.get('task_id') or (next(iter(active_map.keys())) if len(active_map) == 1 else None)
                        resolve_args = {'action': 'cancel'}
                        if target_t:
                            resolve_args['task'] = str(target_t)
                        mid_calls.append({
                            'type': 'function_call',
                            'call_id': f'venus-mid-{ident}',
                            'name': 'task_resolve',
                            'arguments': json.dumps(resolve_args, ensure_ascii=False),
                        })
                    elif rkind in ('backbrain_send', 'progress_query') and 'task_send' in avail_tools and (route_res.get('task_id') or active_map):
                        target_t = route_res.get('task_id') or route_res.get('target_task_id')
                        send_args = {'lane': 'fork' if rkind == 'progress_query' else 'main'}
                        if target_t:
                            send_args['task'] = str(target_t)
                        mid_calls.append({
                            'type': 'function_call',
                            'call_id': f'venus-mid-{ident}',
                            'name': 'task_send',
                            'arguments': json.dumps(send_args, ensure_ascii=False),
                        })
                    elif rkind == 'backbrain_start' and 'task_start' in avail_tools:
                        mid_calls.append({
                            'type': 'function_call',
                            'call_id': f'venus-mid-{ident}',
                            'name': 'task_start',
                            'arguments': json.dumps({'name': clean_name}, ensure_ascii=False),
                        })
                dispatch_output = clean_msg + mid_calls
            append(branch / 'decisions.jsonl', decision)
            if gate and gate.child and not gate.injected and has_public_reply(dispatch_output):
                await gate.order.wait('public_reply', self.counter)
            return {'response': {'status': 'completed', 'model': options['policy_version'],
                                 'output': dispatch_output}, 'events': []}

        async def close(self):
            if gate:
                gate.order.release()

    client = PolicyClient()

    class Frontend(QwenFrontend):
        _grl_user_delivery_hook_contract = 'after_user_audio_before_native_send-v1'

        def __init__(self):
            self.audio_by_turn = {}
            self.user_audio = {}
            self.user_delivery_ids = {}
            self.backend_delivery = None
            self.current_request_id = None
            orig_before_user_delivery = getattr(context, 'before_user_delivery', None)
            init_params = inspect.signature(QwenFrontend.__init__).parameters
            accepts_before_hook = (
                'before_user_delivery' in init_params
                or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in init_params.values())
            )
            if gate is not None and accepts_before_hook:
                async def ordered_before_user_delivery(event):
                    turn_id = event['turn_id']
                    if gate.child:
                        await gate.order.wait('user_delivery', turn_id)
                    if orig_before_user_delivery is not None:
                        outcome = orig_before_user_delivery(event)
                        if inspect.isawaitable(outcome):
                            await outcome
                    if gate.child:
                        gate.order.advance('user_delivery', turn_id)
                    else:
                        gate.order.record('user_delivery', turn_id)
                extra_kwargs = {'before_user_delivery': ordered_before_user_delivery}
            elif orig_before_user_delivery is not None:
                extra_kwargs = {'before_user_delivery': orig_before_user_delivery}
            else:
                extra_kwargs = {}
            effective_system_prompt = (config.get('e2e_system_prompt') or '').strip() or context.system_prompt
            super().__init__(context.harness.native, context.owner_id, context.episode_id,
                on_public_reply=context.on_public_reply, trace=context.component.trace, client=client,
                provider_name=context.component.options['backend_name'], goal_version=context.goal_version,
                system_prompt=effective_system_prompt, max_output_tokens=2048,
                max_model_steps=config['rollout']['max_model_steps'],
                **extra_kwargs)

        async def send_user(self, text, *, turn_id, environment_ref=''):
            if turn_id not in self.audio_by_turn:
                audio = (await gate.audio(text,lambda:speech.user_audio(text)) if gate else await speech.user_audio(text))
                self.audio_by_turn[turn_id] = (audio, text)
                append(branch / 'audio_events.jsonl', {'kind': 'user', 'turn_id': turn_id,
                    'audio': audio, 'trusted_simulator_text': text, 'model_input': 'audio_only'})
            if self.audio_by_turn[turn_id][1] != text:
                raise ValueError('User delivery ID reused with different speech')
            hook = getattr(self, '_before_native_user_delivery', None)
            if hook:
                result = hook(text, turn_id=turn_id, environment_ref=environment_ref)
                if inspect.isawaitable(result):
                    await result
            if gate:
                await gate.order.step('sim_enqueue', turn_id)
            acceptance = await super().send_user(text, turn_id=turn_id, environment_ref=environment_ref)
            if gate:
                await gate.order.step('sim_user_accepted', turn_id, hold_if_unscheduled=True)
            return acceptance

        def _receive_backend(self, item):
            if gate and not gate.child and not gate.frozen:
                append(gate.folder/'backend_deliveries.jsonl',item)
            self.backend_delivery = copy.deepcopy(item)
            return super()._receive_backend(item)

        def _trace(self, event_type, fields=None, **more):
            value = {**(fields or {}), **more}
            if event_type == 'trusted_turn_bound':
                ident = value['turn_id']
                if gate:gate.accepted[ident]=value['accepted_at']
                self.user_audio[len(self.history) - 1] = self.audio_by_turn[ident][0]
                self.user_delivery_ids[len(self.history) - 1] = ident
                self.backend_delivery = None
            elif event_type == 'frontend_request':
                self.current_request_id = value['request_id']
            elif event_type in {'frontend_tool_call', 'frontend_tool_result', 'public_reply'}:
                append(branch / 'native_delivery_events.jsonl', {'event_type': event_type, **value})
                if gate and not gate.child and not gate.frozen:
                    append(gate.folder/'frontend_events.jsonl',{'event_type':event_type,**value})
                if gate and event_type == 'public_reply':
                    if gate.child:
                        if not gate.injected:
                            gate.order.advance('public_reply', client.counter)
                    elif not gate.frozen:
                        gate.order.record('public_reply', client.counter)
            elif event_type == 'frontend_error':
                if gate:
                    gate.order.release()
            return super()._trace(event_type, fields, **more)

        def current_input_event(self):
            last = self.history[-1]
            receipt = (self.backend_delivery or {}).get('receipt')
            if last.get('type') == 'function_call_output':
                ident, source = 'receipt-' + last['call_id'], 'harness'
                tags, task_id, request_id = [], None, last['call_id']
            elif last.get('role') == 'developer':
                body = json.loads(last['content'])
                ident, source = body['backend_event_id'], 'backend'
                task_id = body.get('task_id')
                delivery = self.gateway.ledger.get_delivery(receipt['delivery_id']) if receipt else None
                request_id = getattr(delivery, 'interaction_id', None)
                response = (self.backend_delivery or {}).get('response') or {}
                response = response if isinstance(response, dict) else {}
                interaction = response.get('interaction') or {}
                kind, topic = interaction.get('kind'), response.get('topic')
                tags = (['authorization_request'] if topic == 'interaction' and kind == 'permission' else
                        ['information_request'] if topic == 'interaction' and kind in {'question', 'choice'} else
                        ['backend_progress'] if topic == 'progress' else ['backend_result'])
            else:
                ident, source, task_id, request_id = self._latest_turn_id, 'user', None, None
                tags = ['initial_task'] if len(self.user_audio) == 1 else ['ordinary']
            return {'input_id': ident, 'source': source, 'delivery_seq': client.counter,
                'tags': tags, 'task_id': task_id, 'request_id': request_id,
                'source_receipt': receipt, 'model_triggered': True}

    frontend = Frontend()
    client.frontend = frontend
    if gate is not None:
        gateway = getattr(frontend, 'gateway', None)
        if gateway is not None and not getattr(gateway, '_grl_order_wrapped', False):
            orig_ingest = getattr(gateway, 'ingest_worker_event', None)
            if callable(orig_ingest):
                async def ordered_ingest_worker_event(event):
                    if gate.child:
                        await gate.order.wait('worker_event', event.event_id, hold_if_unscheduled=True)
                        accepted = await orig_ingest(event)
                        gate.order.advance('worker_event', event.event_id)
                        return accepted
                    accepted = await orig_ingest(event)
                    if accepted:
                        gate.order.record('worker_event', event.event_id)
                    return accepted
                gateway.ingest_worker_event = ordered_ingest_worker_event
            broker = getattr(gateway, 'delivery', None)
            orig_claim = getattr(broker, 'claim', None)
            if callable(orig_claim):
                def ordered_claim(owner_id):
                    if gate.child and gate.order.active:
                        if not gate.order.is_next_claim():
                            return None
                        delivery = orig_claim(owner_id)
                        if delivery is None:
                            return None
                        if not gate.order.is_next_claim(delivery.delivery_id):
                            expected = (
                                gate.order.schedule[gate.order.index]
                                if gate.order.index < len(gate.order.schedule)
                                else None
                            )
                            raise ValueError(
                                f'Delivery claim diverged: claimed {delivery.delivery_id}, expected {expected}'
                            )
                        gate.order.advance('delivery_claim', delivery.delivery_id)
                        return delivery
                    delivery = orig_claim(owner_id)
                    if delivery is not None and not gate.child:
                        gate.order.record('delivery_claim', delivery.delivery_id)
                    return delivery
                broker.claim = ordered_claim
            gateway._grl_order_wrapped = True
    assert type(frontend)._generate is QwenFrontend._generate
    return frontend
