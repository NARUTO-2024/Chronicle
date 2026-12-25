"""Drop-in frontend for the preserved Gander harness and user simulators.

Every complete() call starts at an actual delivered input. Synchronous receipts
are new boundaries only when the runtime actually asks the model to act again.
Branches call the policy endpoint directly and never instantiate this executor.
"""
from __future__ import annotations

import asyncio
import copy
import inspect
import json
from pathlib import Path
import time

from .contracts import canonical_hash
from .io import append, post_json, read, require_complete_candidate
from .render import history_sample
from .speech import SpeechClient


def output_units(output):
    """Preserve public/call order; only adjacent calls form one native unit.

    Gander consumes one task-action unit per trusted user turn. A model that
    inserts speech between two call groups submits two units; the native
    coordinator may reject the second. Never reorder its actions or bypass that
    restriction to make a sampled answer appear successful.
    """
    index = 0
    while index < len(output):
        unit = [(index, output[index])]
        index += 1
        if unit[0][1].get('type') == 'function_call':
            while index < len(output) and output[index].get('type') == 'function_call':
                unit.append((index, output[index]))
                index += 1
        yield unit


async def public_content(config, text, *, policy_endpoint, prefix, candidate, part_index, output_dir, speech):
    mode = config['speech']['delivery_mode']
    if mode == 'text_direct':
        return {'text': text, 'delivery_source': 'model_text', 'delivery_mode': mode}
    if mode != 'audio_asr':
        raise ValueError('Unknown public delivery mode: ' + mode)
    audio = await asyncio.to_thread(post_json, policy_endpoint + '/speak',
        {'prefix': prefix, 'candidate': candidate, 'part_index': part_index, 'output_dir': str(output_dir)})
    transcript = await speech.transcribe(audio)
    return {'text': transcript['text'], 'audio': audio, 'delivery_source': 'actual_audio_asr',
            'delivery_mode': mode, 'transcription_source': 'actual_audio_asr'}


async def dispatch_call_unit(frontend, calls, candidate, decision_id, branch_dir, model_event_type):
    """One exact native coordinator batch, with a receipt for every call span."""
    parsed, spans = [], []
    parse_error = None
    unit_id = decision_id + '-unit-' + str(frontend.action_sequence + 1)
    for part in calls:
        frontend.history.append(copy.deepcopy(part))
        try:
            arguments = json.loads(part['arguments'])
        except (TypeError, ValueError):
            arguments = None
        if not isinstance(arguments, dict):
            parse_error = 'Function arguments must be valid JSON objects'
        span = next(s for s in candidate['spans']
                    if s['kind'] == 'coordination' and s['start'] == part['start'])
        frontend.action_sequence += 1
        span.update(action_id=part['call_id'], action_seq=frontend.action_sequence,
                    action_type=part['name'], native_unit_id=unit_id, native_unit_size=len(calls))
        append(branch_dir / 'action_intents.jsonl', {'decision_id': decision_id,
               'action_id': part['call_id'], 'action_seq': frontend.action_sequence,
               'native_unit_id': unit_id, 'native_unit_size': len(calls), 'call': part})
        frontend._trace('frontend_tool_call', request_id=decision_id, call_id=part['call_id'],
                        name=part['name'], arguments=arguments, raw_arguments=part['arguments'],
                        trusted_turn_id=frontend._latest_turn_id, native_unit_id=unit_id)
        parsed.append({'name': part['name'], 'arguments': arguments})
        spans.append(span)
    for span in spans:
        span.update(submitted=True, delivery_result={'status': 'submitted_to_harness'})
    frontend.coordinator.observe_frontbrain(model_event_type(
        is_tool_call=True, tool_calls=tuple(parsed), tool_error=parse_error, end_of_turn=False))
    result = await asyncio.wait_for(frontend._tool_results.get(), timeout=120)
    values = result.get('results', []) if isinstance(result, dict) and result.get('status') == 'batch' else [result] * len(calls)
    if len(values) != len(calls):
        raise ValueError('Harness returned incorrect receipt count')
    received = []
    for part, span, value in zip(calls, spans, values):
        span['delivery_result'] = {'status': 'returned', 'result': value}
        received.append({'type': 'function_call_output', 'call_id': part['call_id'],
                         'output': json.dumps(value, ensure_ascii=False)})
        frontend._trace('frontend_tool_result', call_id=part['call_id'], request_id=decision_id,
                        result=value, trusted_turn_id=frontend._latest_turn_id, native_unit_id=unit_id)
    candidate['delivered'] = True
    return received


def factory(context):
    from gander_snapshot.backend_adapter import vendor_imports
    vendor_imports()
    from snapshot_runtime.qwen_frontend import QwenFrontend, _ModelEvent
    options = context.component.options['rl']
    config = read(options['config_path'])
    branch_dir = Path(options['branch_dir'])
    policy_endpoint = options['policy_endpoint'].rstrip('/')
    voice_key = options.get('voice_key', options.get('sample_id', context.episode_id))

    class RLFrontend(QwenFrontend):
        _grl_user_delivery_hook_contract = 'after_user_audio_before_native_send-v1'

        def __init__(self):
            super().__init__(context.harness.native, context.owner_id, context.episode_id,
                             on_public_reply=context.on_public_reply, trace=context.component.trace,
                             client=self, provider_name=context.component.options['backend_name'],
                             goal_version=context.goal_version, system_prompt=context.system_prompt,
                             max_model_steps=config['rollout']['max_model_steps'])
            self.speech = SpeechClient(config['speech'], voice_key=voice_key)
            self.user_audio = {}
            self.user_delivery_ids = {}
            self.audio_by_turn = {}
            self.delivery_sequence = 0
            self.action_sequence = 0
            self.backend_delivery = None
            self._closing_rl = False

        async def send_user(self, text, *, turn_id, environment_ref=''):
            if turn_id not in self.audio_by_turn:
                audio = await self.speech.user_audio(text)
                # Only audio is rendered into the Thinker. The harness keeps
                # the simulator's original utterance for its trusted binding.
                self.audio_by_turn[turn_id] = (audio, text)
                append(branch_dir / 'audio_events.jsonl', {'kind': 'user', 'turn_id': turn_id,
                       'audio': audio, 'trusted_simulator_text': text})
            audio, actual_text = self.audio_by_turn[turn_id]
            if actual_text != text:
                raise ValueError('A user delivery ID cannot be reused with changed speech')
            before_delivery = getattr(self, '_before_native_user_delivery', None)
            if before_delivery is not None:
                pending = before_delivery(actual_text, turn_id=turn_id,
                                          environment_ref=environment_ref)
                if inspect.isawaitable(pending):
                    await pending
            return await super().send_user(actual_text, turn_id=turn_id, environment_ref=environment_ref)

        def _trace(self, event_type, fields=None, **more):
            payload = {**(fields or {}), **more}
            if event_type == 'trusted_turn_bound':
                ident = payload['turn_id']
                self.user_audio[len(self.history) - 1] = self.audio_by_turn[ident][0]
                self.user_delivery_ids[len(self.history) - 1] = ident
                self.backend_delivery = None
            super()._trace(event_type, fields, **more)

        def _receive_backend(self, item):
            super()._receive_backend(item)
            self.backend_delivery = copy.deepcopy(item)

        def input_event(self, receipt, step):
            self.delivery_sequence += 1
            last = self.history[-1]
            if last.get('type') == 'function_call_output':
                ident = 'receipt-' + last['call_id']
                source, tags = 'harness', []
                task_id, request_id = None, last['call_id']
            elif last.get('role') == 'developer':
                body = json.loads(last['content'])
                ident = body['backend_event_id']; source = 'backend'
                task_id = body.get('task_id')
                delivery_id = (receipt or {}).get('delivery_id')
                delivery = self.gateway.ledger.get_delivery(delivery_id) if delivery_id else None
                request_id = getattr(delivery, 'interaction_id', None)
                # Backend event type is trusted delivery metadata, never inferred
                # from the frontbrain's choice of tool or subsequent outcome.
                response = (self.backend_delivery or {}).get('response', {})
                response = response if isinstance(response, dict) else {}
                interaction = response.get('interaction') or {}
                kind, topic = interaction.get('kind'), response.get('topic')
                tags = ['authorization_request'] if topic == 'interaction' and kind == 'permission' else \
                       ['information_request'] if topic == 'interaction' and kind in {'question', 'choice'} else \
                       ['backend_progress'] if topic == 'progress' else ['backend_result']
            else:
                ident, source = self._latest_turn_id, 'user'
                task_id, request_id = None, None
                tags = ['initial_task'] if len(self.user_audio) == 1 else ['ordinary']
            return {'input_id': ident, 'source': source, 'delivery_seq': self.delivery_sequence,
                    'tags': tags, 'task_id': task_id, 'request_id': request_id,
                    'source_receipt': receipt, 'model_triggered': True}

        async def _generate(self, receipt):
            for step in range(self.max_model_steps):
                event = self.input_event(receipt, step)
                decision_id = options['branch_id'] + '-d' + str(self.delivery_sequence)
                tools = [{'type': 'function', **schema}
                         for schema in self.coordinator.task_tools.task_tool_schemas()]
                slate = self.coordinator.task_tools.system_prompt_slate()
                instructions = self.system_prompt + '\n\nCurrent Gander task slate:\n' + slate
                sample = history_sample(self.history, instructions, tools, self.user_audio,
                                        sample_id=decision_id)
                snapshot = {'input_event': event, 'instructions': instructions, 'task_slate': slate, 'tools': tools,
                            'public_and_delivered_history': copy.deepcopy(self.history)}
                # Freeze evidence at prefix construction, before network awaits
                # allow any later input to be queued or consumed.
                consumed = [self.user_delivery_ids[index] for index in sorted(self.user_delivery_ids)
                            if index < len(snapshot['public_and_delivered_history'])]
                prepared = await asyncio.to_thread(post_json, policy_endpoint + '/prefix',
                                                   {'sample': sample, 'context': snapshot})
                if prepared['policy_version'] != options['policy_version']:
                    raise ValueError('Policy server version changed before sampling')
                seed = int(canonical_hash([options['seed'], decision_id, 0])[:15], 16)
                request = {**prepared, 'candidate_id': decision_id + '-c0', 'index': 0,
                           'decision_id': decision_id, 'seed': seed, 'sampling': config['sampling']}
                candidate = await asyncio.to_thread(post_json, policy_endpoint + '/sample', request)
                require_complete_candidate(candidate, branch_dir / 'sampling_failures.jsonl',
                                           decision_id=decision_id, **prepared)
                decision = {'decision_id': decision_id, 'input_event': event, 'selected': False,
                            'prefix': prepared['prefix'], 'prefix_hash': prepared['prefix_hash'],
                            'candidates': [candidate]}
                # Evaluator provenance only. A prepared/queued utterance is
                # not an input until the native trusted-turn binding consumed
                # it. Never put note contents or these private IDs in prefix.
                if consumed:
                    decision['literal_note_boundary'] = {
                        'latest_user_delivery_id': consumed[-1],
                        'consumed_user_delivery_ids': consumed}
                append(branch_dir / 'decision_intents.jsonl', decision)
                output = copy.deepcopy(candidate['output'])
                calls = [item for item in output if item.get('type') == 'function_call']
                request_hash = canonical_hash({'instructions': instructions, 'history': self.history,
                                               'tools': tools, 'prefix_hash': prepared['prefix_hash']})
                self._trace('frontend_request', event_id=decision_id, actor='frontend', request_id=decision_id,
                            reply_to_turn_id=self._latest_turn_id, messages=copy.deepcopy(self.history),
                            request_sha256=request_hash, backend_context_bindings=self._context_bindings,
                            instructions=instructions, tools=tools, model=options['policy_version'])
                self._trace('frontend_response', request_id=decision_id, response={'output': output})
                received = []
                try:
                    for unit in output_units(output):
                        if unit[0][1]['type'] == 'function_call':
                            received.extend(await dispatch_call_unit(self, [part for _, part in unit],
                                candidate, decision_id, branch_dir, _ModelEvent))
                            continue
                        part_index, part = unit[0]
                        self.history.append(copy.deepcopy(part))
                        if part['type'] == 'message':
                            text = '\n'.join(p.get('text', '') for p in part['content']).strip()
                            if not text:
                                continue
                            delivered = await public_content(config, text, policy_endpoint=policy_endpoint,
                                prefix=prepared['prefix'], candidate=candidate, part_index=part_index,
                                output_dir=branch_dir / 'audio', speech=self.speech)
                            generated = _ModelEvent(text=text, end_of_turn=not calls, receipt=receipt)
                            wrapped = self.coordinator.model_output(generated)
                            self.coordinator.observe_frontbrain(generated)
                            evidence_ids = [binding['backend_event_id'] for binding in self._context_bindings]
                            tasks = [binding['task_id'] for binding in self._context_bindings if binding.get('task_id')]
                            task_id = tasks[-1] if tasks else None
                            public = {'event_id': decision_id + '-public-' + str(part_index),
                                      **delivered, 'request_id': decision_id,
                                      'generation_request_id': decision_id, 'reply_to_turn_id': self._latest_turn_id,
                                      'task_id': task_id, 'effective_goal_version': self.goal_version(task_id),
                                      'backend_evidence_ids': evidence_ids, 'context_request_sha256': request_hash,
                                      'delivery_id': (receipt or {}).get('delivery_id'),
                                      'timestamp': time.time()}
                            published = self.on_public_reply(copy.deepcopy(public))
                            if inspect.isawaitable(published):
                                await published
                            self.public_replies.append(public)
                            self._trace('public_reply', actor='frontend', **public)
                            append(branch_dir / 'public_delivery_events.jsonl', {'kind': 'assistant',
                                   **delivered, 'intended_text': text, 'decision_id': decision_id})
                            acknowledged = self.coordinator.acknowledge_output(wrapped, delivered=True)
                            if acknowledged is not None:
                                self._trace('delivery_acknowledged', delivery_id=acknowledged.delivery_id,
                                            state=acknowledged.state, public_event_id=public['event_id'])
                                receipt = None
                            candidate['delivered'] = True
                    self.history.extend(received)
                    if not candidate.get('delivered'):
                        raise RuntimeError('Frontbrain produced neither public speech nor a task call')
                finally:
                    # If a dispatch outcome is uncertain, preserve it and stop.
                    # There is no branch-level retry that could duplicate effects.
                    append(branch_dir / 'decisions.jsonl', decision)
                if not calls:
                    return
            raise RuntimeError('Frontbrain exceeded configured tool-response cycles')

        async def close(self):
            # QwenFrontend.close also calls self.client.close; client=self is a
            # deliberately inert transport so guard that second invocation.
            if self._closing_rl:
                return
            self._closing_rl = True
            await super().close()

    return RLFrontend()
