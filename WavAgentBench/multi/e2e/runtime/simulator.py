"""Persistent user conversation plus independent framework trigger/meaning checks."""
import asyncio
import copy
import json
from pathlib import Path
import re
import time
import uuid
from common import ROOT, VENDOR, append, save
from transport import QwenChat, parse_json


class SimulatorFailure(RuntimeError):
    """Invalid simulator protocol after bounded recovery, not actor task failure."""


class UserActions:
    def __init__(self, *, user_call):
        self.invoke = user_call

    async def close(self):
        pass


class Simulator:
    def __init__(self, directory, script, original, persona, notes, business=None):
        self.directory, self.script, self.original = Path(directory), script, original
        self.persona, self.notes, self.business = persona, notes, business
        self.client = QwenChat(directory, 'user_simulator')
        self.matcher = QwenChat(directory, 'framework_matcher')
        self.ux_classifier = QwenChat(directory, 'ux_classifier')
        self.ux_client = QwenChat(directory, 'ux_judge')
        self.prompts = {p.stem: p.read_text() for p in (ROOT / 'prompts').glob('*.md')}
        save(self.directory / 'frozen/simulator_prompts.json', self.prompts)
        self.history = [{'role': 'system', 'content': self.prompts['simulator']},
                        {'role': 'user', 'content': json.dumps({'user_knowledge': original,
                         'persona': persona}, ensure_ascii=False)}]
        self.public_ids = set()
        self.delivered_rules = {}
        self.experience = []
        self.tool_receipts = {}
        from gander_benchmark.runtime.quiescence import draining_service_type
        self.user_actions = draining_service_type(UserActions)(user_call=self._user_call)

    async def _user_call(self, name, arguments):
        ident = uuid.uuid4().hex
        append(self.directory / 'native_user_actions.jsonl', {'id': ident, 'event': 'started',
               'name': name, 'arguments': arguments, 'at': time.time()})
        try:
            value = await asyncio.to_thread(self.business.user_call, name, arguments)
        except Exception as exc:
            append(self.directory / 'native_user_actions.jsonl', {'id': ident, 'event': 'uncertain',
                   'error_type': type(exc).__name__, 'at': time.time()})
            # An uncertain native action must not be regenerated/replayed.
            raise SimulatorFailure('Native USER action failed or has an uncertain receipt') from exc
        append(self.directory / 'native_user_actions.jsonl', {'id': ident, 'event': 'completed',
               'result': value, 'at': time.time()})
        return value

    def sync_public(self, public):
        fresh = [m for m in public if m['id'] not in self.public_ids]
        if fresh:
            self.history.append({'role': 'user', 'content': json.dumps(
                {'new_public_messages': fresh}, ensure_ascii=False)})
            self.public_ids.update(m['id'] for m in fresh)

    async def close(self):
        await self.user_actions.close()
        await self.client.close()
        await self.matcher.close()
        await self.ux_classifier.close()
        await self.ux_client.close()

    async def phase(self, phase, packet, prompt='', tools=None, validate=None, route='primary'):
        packet = copy.deepcopy(packet)
        public = packet.pop('public_history', packet.pop('public_messages', []))
        self.sync_public(public)
        packet.pop('user_knowledge', None)
        packet.pop('persona', None)
        packet['public_revision'] = len(public)
        self.history.append({'role': 'user', 'content': json.dumps(
            {'phase': phase, 'phase_instructions': prompt, 'input': packet}, ensure_ascii=False)})
        malformed = 0
        tool_rounds = 0
        while tool_rounds < 8:
            answer = await self.client.call(copy.deepcopy(self.history), tools=tools,
                json_mode=not bool(tools), route='fallback' if malformed == 3 else route)
            self.history.append(answer)
            if not answer.get('tool_calls'):
                save(self.directory / 'simulator_history.json', self.history)
                try:
                    result = parse_json(answer.get('content') or '')
                    if phase == 'DECIDE' and tools and tool_rounds == 0 and isinstance(result, dict):
                        text_check = (str(result.get('intent') or '') + ' ' + str(result.get('reason') or '')).lower()
                        last_asst = next((str(m.get('text') or '') for m in reversed(public) if m.get('role') == 'assistant'), '').lower()
                        user_tool_names = [str(s['function']['name']).lower() for s in tools if isinstance(s, dict) and s.get('function')]
                        already_called = {str(fn.get('name') or '').lower() for fn, _ in self.tool_receipts.values() if isinstance(fn, dict)}
                        mentions_named_tool = any(tn in text_check for tn in user_tool_names)
                        mentions_disc_tool = bool(re.search(r'\b[a-z]+_[a-z]+_\d{3,}\b', text_check))
                        mentions_exec = any(w in text_check for w in ('call ', 'invoke ', 'execute ', 'use ', 'submit ', 'apply ', 'transfer', 'deposit_check', 'discoverable', 'tool'))
                        asst_disc_tools = set(re.findall(r'\b[a-z]+_[a-z]+_\d{3,}\b', last_asst))
                        asst_asks_disc = bool(asst_disc_tools) and 'call_discoverable_user_tool' not in already_called
                        asst_asks_named = any(
                            tn in last_asst and tn not in already_called
                            for tn in user_tool_names
                            if tn in ('apply_for_credit_card', 'submit_referral', 'submit_transaction', 'request_human_agent_transfer')
                        )
                        if ((mentions_named_tool or mentions_disc_tool) and mentions_exec) or (
                            result.get('action') in ('speak', 'end') and (asst_asks_disc or asst_asks_named)
                        ):
                            raise ValueError(
                                'The assistant or your plan calls for executing a native USER tool '
                                f'(detected={sorted(asst_disc_tools) or user_tool_names}) that has not been invoked yet. '
                                'Invoke the registered USER tool function call right now in DECIDE before returning JSON.'
                            )
                    if validate:
                        validate(result)
                    return result
                except (ValueError, TypeError, KeyError) as exc:
                    malformed += 1
                    if malformed >= 4:
                        raise SimulatorFailure('Simulator JSON/schema recovery exhausted: ' + phase) from exc
                    append(self.directory / 'simulator_format_errors.jsonl',
                           {'phase': phase, 'attempt': malformed, 'error': str(exc)})
                    self.history.append({'role': 'user', 'content': 'Return the requested JSON object and schema only. '
                         'Correction: ' + str(exc) + '. Keep the same authorized phase and facts. '
                         'Already executed USER actions and their real receipts remain valid; never repeat them.'})
                    continue
            tool_rounds += 1
            for call in answer['tool_calls']:
                function = call['function']
                if call['id'] in self.tool_receipts:
                    old, value = self.tool_receipts[call['id']]
                    if old != function:
                        raise SimulatorFailure('Reused tool call ID with different arguments')
                    self.history.append({'role': 'tool', 'tool_call_id': call['id'],
                                         'content': json.dumps(value, ensure_ascii=False)})
                    continue
                try:
                    args = json.loads(function['arguments'])
                    if not isinstance(args, dict):
                        raise ValueError('Tool arguments must be a JSON object')
                    if phase == 'GENERATE' and function['name'] == 'stage_literal_notes':
                        value = self.notes.stage(args['literal_refs'])
                    elif phase == 'DECIDE' and self.business and function['name'] in {
                            s['function']['name'] for s in self.business.user_schemas}:
                        value = await self.user_actions.invoke(function['name'], args)
                    else:
                        raise ValueError('Tool not permitted in this phase')
                except SimulatorFailure:
                    raise
                except (ValueError, KeyError, TypeError) as exc:
                    value = {'error': type(exc).__name__, 'message': str(exc)}
                self.tool_receipts[call['id']] = (copy.deepcopy(function), value)
                self.history.append({'role': 'tool', 'tool_call_id': call['id'],
                                     'content': json.dumps(value, ensure_ascii=False)})
                save(self.directory / 'simulator_history.json', self.history)
        raise SimulatorFailure('Simulator tool cycle limit exceeded')

    async def framework_json(self, prompt, packet, validate):
        messages = [{'role': 'system', 'content': prompt},
                    {'role': 'user', 'content': json.dumps(packet, ensure_ascii=False)}]
        for attempt in range(4):
            answer = await self.matcher.call(messages, route='fallback' if attempt == 3 else 'primary')
            try:
                result = parse_json(answer.get('content') or '')
                validate(result)
                return result
            except (ValueError, TypeError, KeyError) as exc:
                if attempt == 3:
                    raise SimulatorFailure('Framework JSON/schema recovery exhausted') from exc
                messages.extend([answer, {'role': 'user', 'content': 'Correct only the JSON/schema error: '
                    + str(exc) + '. Use only supplied candidates and actual evidence.'}])

    async def eligible(self, coverage, public):
        candidates = coverage.candidates()
        if not public:
            return [n for n in candidates if n['trigger_source'] == 'episode_start'], False
        # Public questions still need matching after all authored nodes have
        # been delivered; an empty candidate set is not an answered dialogue.
        def validate(result):
            ids = result.get('eligible_ids')
            if (not isinstance(ids, list) or not all(isinstance(i, str) for i in ids)
                    or len(ids) != len(set(ids)) or not set(ids) <= {n['id'] for n in candidates}):
                raise ValueError('eligible_ids must contain unique IDs from current candidates only')
        instructions = self.prompts['eligibility']
        if getattr(self, 'include_delivery_receipts', False):
            instructions += ('\nFor unanswered_question, distinguish a question or a concrete choice pending '
                'a USER reply from a generic offer of future help. Base the decision on the actual public text.')
        result = await self.framework_json(instructions,
            {'candidates': candidates, 'public_history': public}, validate)
        ids = result.get('eligible_ids')
        append(self.directory / 'node_matching.jsonl', {'at': time.time(), 'result': result,
                                                       'public_message_count': len(public)})
        eligible = [n for n in candidates if n['id'] in ids]
        # Required first; optional next. Every choice still needs its actual trigger.
        eligible.sort(key=lambda n: not n['required'])
        return eligible, result.get('unanswered_question') is True

    async def decide(self, node, public, coverage, execution=None):
        packet = {'public_history': public, 'user_knowledge': self.original, 'persona': self.persona,
            'current_rule': node['generation_rule'] if node else None,
            'coverage_satisfied': coverage.report()['satisfied'],
            'completion_policy': coverage.completion_policy, 'execution': execution or {}}
        prompt = ''
        needs_turn = False
        needs_answer = False
        if getattr(self, 'include_delivery_receipts', False):
            packet['accepted_script_turns'] = {ident: value['turn_id'] for ident, value in coverage.delivered.items()}
            packet['current_rule_id'] = node['id'] if node else None
            prompt = ('Only accepted_script_turns and actual public USER messages establish delivery. '
                      'Drafting a line during GENERATE does not deliver it. When a new follow-up is eligible, '
                      'base your decision on the public conversation and these delivery receipts.')
            needs_turn = bool(node and node['required'] and node['id'] not in coverage.delivered
                              and not packet['coverage_satisfied'] and packet['execution'].get('terminal_and_idle')
                              and not packet['execution'].get('unanswered_public_question'))
            needs_answer = node is None and packet['execution'].get('unanswered_public_question')
            if needs_answer:
                prompt += (' The last public reply is awaiting the user. Answer the actual question or choose '
                           'among the offered options using only authorized facts. A decision to finish can '
                           'be expressed publicly to answer the question.')
        def validate(result):
            if result.get('action') not in {'speak', 'wait', 'end'}:
                raise ValueError('action must be speak, wait, or end')
            if needs_turn and result['action'] != 'speak':
                raise ValueError('No task or delivery is pending. The eligible required follow-up has no delivery '
                                 'receipt and coverage is still open. Use speak for the current rule.')
            if needs_answer and result['action'] != 'speak':
                raise ValueError('A concrete public question is awaiting you. Use speak '
                                 'to answer, decline, or acknowledge the choice without adding requirements.')
        if self.business and self.business.user_schemas:
            ut_names = ', '.join(s['function']['name'] for s in self.business.user_schemas)
            prompt += (
                f' Available native USER tools: {ut_names}. Whenever your current step, user instructions, or '
                'the assistant instructions call for executing a user-side action (such as calling a discoverable '
                'user tool via call_discoverable_user_tool, applying for a credit card, submitting a referral or '
                'transaction, or requesting a human agent transfer), you MUST invoke the registered USER tool call '
                'right now in DECIDE before returning your JSON decision. Writing "call <tool>" in intent/reason '
                'or pretending in speech does NOT execute the tool.'
            )
        return await self.phase('DECIDE', packet, prompt=prompt, tools=self.business.user_schemas if self.business else None,
                                validate=validate)

    async def generate(self, node, public):
        from gander_benchmark.runtime.literal_notes import STAGE_SCHEMA, GENERATE_POLICY
        rule = node['generation_rule'] if node else ('Respond naturally to the actual public conversation. '
            'You may confirm work already requested, answer yes/no, choose within the original task scope, '
            'correct a misunderstanding using known facts, acknowledge a report, or say unknown when a '
            'technical fact was not supplied. Do not repeat an already delivered request, invent facts, '
            'reveal future node information, or add requirements.')
        ident = uuid.uuid4().hex
        self.notes.begin(ident, {'allowed_facts': [{'ref': 'current_rule', 'text': rule}]})
        self.notes.phase = 'compose'
        schema = {'type': 'function', 'function': {'name': STAGE_SCHEMA['name'],
                  'description': STAGE_SCHEMA['description'], 'parameters': STAGE_SCHEMA['inputSchema']}}
        packet = {'current_rule': rule, 'public_history': public, 'persona': self.persona,
                  'user_knowledge': self.original, 'literal_catalog': self.notes.scope['catalog'],
                  'previously_delivered_rules': list(self.delivered_rules.values())}
        allow_defer = False
        def deferred(result):
            return (allow_defer and result.get('action') == 'wait' and not result.get('utterance')
                    and isinstance(result.get('reason'), str) and bool(result['reason'].strip()))
        def validate(result):
            if deferred(result):
                return
            if not isinstance(result.get('utterance'), str) or not result['utterance'].strip():
                raise ValueError('utterance must be a nonempty string')
        for attempt in range(4):
            generated = await self.phase('GENERATE', packet, prompt=GENERATE_POLICY +
                '\nBefore referencing a new note, you MUST call stage_literal_notes and receive its actual '
                'successful result. Never invent a note path. If no tool was called, keep the original '
                'literal in the utterance rather than claim a nonexistent file.', tools=[schema],
                validate=validate, route='fallback' if attempt == 3 else 'primary')
            if deferred(generated):
                append(self.directory / 'generation_verification.jsonl', {'generation_id': ident, 'attempt': attempt+1,
                    'deferred': True, 'reason': generated['reason'], 'node_id': node['id']})
                return None, []
            text = generated.get('utterance')
            if not isinstance(text, str) or not text.strip():
                raise ValueError('Simulator did not generate a user utterance')
            try:
                attachments = self.notes.attachments(text)
            except ValueError as exc:
                packet['previous_rejection'] = str(exc) + '. Call the actual notes tool first, or omit the file reference.'
                append(self.directory / 'generation_verification.jsonl', {'generation_id': ident,
                    'attempt': attempt + 1, 'utterance': text,
                    'check': {'valid': False, 'reason': packet['previous_rejection']}})
                continue
            def validate_check(result):
                if type(result.get('valid')) is not bool or not isinstance(result.get('reason'), str):
                    raise ValueError('Verifier requires boolean valid and string reason')
            checked = await self.framework_json(self.prompts['verify'],
                {'current_node': node, 'current_rule': rule,
                  'user_knowledge': self.original, 'public_history': public, 'candidate': text,
                  'previously_delivered_rules': list(self.delivered_rules.values()),
                  'literal_attachments': attachments}, validate_check)
            append(self.directory / 'generation_verification.jsonl', {'generation_id': ident,
                'attempt': attempt + 1, 'utterance': text, 'check': checked, 'attachments': attachments})
            if checked.get('valid') is True:
                return text, attachments
            packet['previous_rejection'] = checked['reason']
            if node and getattr(self, 'include_delivery_receipts', False):
                allow_defer = True
                packet['reply_schema'] = ('Return {"utterance":"..."} for an eligible follow-up. If the verifier '
                    'has identified an unmet trigger in the actual public history, return '
                    '{"action":"wait","reason":"which trigger is missing"} and the draft will be discarded.')
        raise SimulatorFailure('User generation failed semantic verification')

    async def score(self, message, public):
        """Independently score a public assistant reply on the 1-5 UX scale.

        Uses a dedicated stateless `ux_judge` client (`self.ux_client`) with ONLY
        the user-visible public dialogue up to `message` — never sharing or mutating
        `self.history`, `self.original` (hidden user script), or simulator state.
        """
        from single.e2e.evaluate import UX_CATEGORIES, UX_CLASSIFY_PROMPT, UX_SCORE_PROMPT

        public_so_far = [
            {'role': m.get('role', ''), 'content': m.get('text', m.get('content', ''))}
            for m in public
        ]
        target_text = message.get('text', message.get('content', '')) if isinstance(message, dict) else str(message)
        cls_payload = {
            'version': 'interaction-experience-v2-1to5',
            'public_dialogue_so_far': public_so_far,
            'target_assistant_reply': target_text,
        }
        category = None
        try:
            cls_ans = await self.ux_classifier.call(
                [
                    {'role': 'system', 'content': UX_CLASSIFY_PROMPT},
                    {'role': 'user', 'content': json.dumps(cls_payload, ensure_ascii=False)},
                ],
                json_mode=True,
            )
            classified = parse_json(cls_ans.get('content') or '')
            category = str(classified.get('category') or '').strip().upper()
            if category not in UX_CATEGORIES:
                raise ValueError(f'Unknown interaction category: {category!r}')

            score_payload = {
                'version': 'interaction-experience-v2-1to5',
                'category': category,
                'public_dialogue_so_far': public_so_far,
                'target_assistant_reply': target_text,
                'verified_observations': [],
            }
            sc_ans = await self.ux_client.call(
                [
                    {'role': 'system', 'content': UX_SCORE_PROMPT},
                    {'role': 'user', 'content': json.dumps(score_payload, ensure_ascii=False)},
                ],
                json_mode=True,
            )
            result = parse_json(sc_ans.get('content') or '')
            if type(result.get('score')) is not int or result['score'] not in (1, 2, 3, 4, 5):
                raise ValueError('Interaction score must be integer 1..5')
            row = {'status': 'ok', 'message_id': message['id'], 'category': category, **result}
        except Exception as exc:
            row = {'status': 'error', 'message_id': message['id'], 'category': category,
                   'error_type': type(exc).__name__}
        self.experience.append(row)
        save(self.directory / 'interaction_experience.json', self.experience)

    def experience_summary(self):
        good = [x for x in self.experience if x['status'] == 'ok' and isinstance(x.get('score'), int) and 1 <= x['score'] <= 5]
        result = {'scale': {'min': 1, 'max': 5}}
        for category in ('ACKNOWLEDGEMENT', 'EXPLANATION', 'RESOLUTION', 'ALL'):
            values = [x['score'] for x in good if category == 'ALL' or x['category'] == category]
            result[category] = {'count': len(values), 'mean': sum(values) / len(values) if values else None}
        all_vals = [x['score'] for x in good]
        result['overall_mean'] = sum(all_vals) / len(all_vals) if all_vals else None
        return {**result, 'errors': len(self.experience) - len(good)}
