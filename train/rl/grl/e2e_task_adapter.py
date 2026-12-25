"""Lossless source retention plus request-behavior support for formal E2E.

No old single simulator is used. The formal E2E classes still own generation,
semantic review, delivery receipts, notes, timers and termination. This module
adds only the three explicitly approved request categories and their real
public/native-request binding. Importing it never accesses Docker or a model.
"""
from __future__ import annotations

import copy
import importlib
import inspect
from pathlib import Path

from .contracts import canonical_hash

VERSION = 'grl-formal-e2e-request-extension-v1'
REQUEST_BEHAVIORS = {'INFO_PROVIDE': 'provide', 'BOUNDARY_CONFIRM': 'confirm_boundary',
                     'AUTH_ALLOW': 'allow_operation'}
SCHEMA = '6-e2e-single-simulator'


def require(value, message):
    if not value:
        raise ValueError(message)


def _source_validate(script):
    require(script.get('schema_version') == 'gander-request-snapshot-script-v1', 'Unknown request script schema')
    kind = script.get('behavior_id')
    require(kind in REQUEST_BEHAVIORS, 'Unapproved request behavior')
    require(script['response_policy']['kind'] == REQUEST_BEHAVIORS[kind], 'Request response mode changed')
    nodes = script['agenda']
    require(nodes and nodes[0]['kind'] == 'content', 'Request script must start with original content')
    by_id = {node['node_id']: node for node in nodes}
    require(len(by_id) == len(nodes), 'Duplicate original node IDs')
    main = [node['node_id'] for node in nodes if node['kind'] == 'interaction']
    require(len(main) == 1, 'Exactly one original request interaction required')
    facts = {fact['fact_id']: fact for fact in script['user_facts']}
    require(len(facts) == len(script['user_facts']), 'Duplicate original fact IDs')
    require(set(script['initial_disclosure']) <= facts.keys(), 'Unknown initial facts')
    for node in nodes:
        require(set(node['depends_on']) <= by_id.keys(), 'Unknown original node dependency')
        allowed, needed = set(node['allowed_fact_ids']), set(node['required_fact_ids'])
        require(needed <= allowed <= facts.keys(), 'Unknown required/allowed original facts')
        for ident in allowed:
            fact = facts[ident]
            require(node['node_id'] in fact['allowed_nodes'], 'Fact exposed outside its authored node scope')
            require(fact['known_to_user'] and fact['disclosure_policy'] != 'never', 'Unknown/never fact exposed by source node')
            if node['kind'] == 'content':
                require(fact['disclosure_policy'] in {'initial', 'ordinary'}, 'Reserved answer in ordinary disclosure')
    visiting, visited = set(), set()
    def visit(ident):
        require(ident not in visiting, 'Original node dependency cycle')
        if ident in visited:
            return
        visiting.add(ident)
        for dep in by_id[ident]['depends_on']:
            visit(dep)
        visiting.remove(ident); visited.add(ident)
    for ident in by_id:
        visit(ident)
    return facts, main[0]


def _script(script, *, task_ref, original_goal, permission_hash, rules_hash):
    facts, main = _source_validate(script)
    first = script['agenda'][0]['node_id']
    converted_facts = {}
    for ident, fact in facts.items():
        available = main if fact['disclosure_policy'] == 'on_public_request' else next(
            (node['node_id'] for node in script['agenda'] if ident in node['allowed_fact_ids']), first)
        converted_facts[ident] = {**copy.deepcopy(fact), 'kind': fact['disclosure_policy'],
                                'available_from_node': available}
    nodes = []
    for node in script['agenda']:
        ident = node['node_id']
        rule = 'source_rule_' + ident
        trigger = {'decision_conditions': [node['public_trigger']['description']],
                   'public_conditions': [node['public_trigger']['description']]}
        if ident == main:
            trigger['policy'] = {'version': VERSION, 'disclosure_scope': 'request',
                'delay_kind': 'none', 'delay_range_seconds': None,
                'require_main_pending': True, 'require_input_open': True,
                'required_delivered_node_ids': list(node['depends_on']),
                'required_disclosed_fact_ids': list(script['agenda'][0]['required_fact_ids'])}
        nodes.append({'id': ident, 'kind': node['kind'], 'required': node['required_in_script'],
            'milestone_roles': ['interaction'] if ident == main else ['content'],
            'objective': node['generation_requirements'],
            'source_basis': {'kind': 'original_request_script', 'description': node['public_trigger']['description']},
            'depends_on': list(node['depends_on']), 'applies_to_requirement_ids': ['original_task'],
            'trigger': trigger, 'disclosure': {'allowed_fact_ids': list(node['allowed_fact_ids']),
                'required_fact_ids': list(node['required_fact_ids']), 'observation_policy': 'none'},
            'generation_requirements': {'rules': {rule: {'instruction': node['generation_requirements']}},
                                        'default_rule_id': rule},
            'on_delivery': {}, 'completion': {'success_condition': 'Original authored statement actually delivered.',
                'failure_condition': 'No corresponding accepted delivery receipt.'}, 'if_unmet': node['fallback']})
    # The source request schema has no authored goal-version objects. A neutral
    # runtime reference avoids leaking the withheld answer through _goal(). The
    # complete original goal remains private and native acceptance is unchanged.
    goal_text = ('Carry out the original task as disclosed in the public dialogue, '
                 'using only supplied facts and actual authorization; do not guess withheld answers.')
    timer = lambda seconds: {'distribution': 'uniform', 'range_seconds': seconds,
        'sampling_owner': 'host_program', 'sample_once_per_interaction': True,
        'reset_on_new_reply': False, 'seed': 20261112}
    return {**({'chitchat_nodes': copy.deepcopy(script['chitchat_nodes'])} if 'chitchat_nodes' in script else {}),
        'schema_version': SCHEMA, 'script_id': script['script_id'], 'mode': 'e2e',
        'task_ref': copy.deepcopy(task_ref), 'persona': copy.deepcopy(script['persona']),
        'user_facts': {'facts': converted_facts, 'initial_disclosure_fact_ids': list(script['initial_disclosure']),
            'unknown_topics': ['Explicitly unknown or undisclosed source facts remain unknown.']
                if any(not fact['known_to_user'] for fact in facts.values()) else []},
        'primary_interaction': {'type': script['behavior_id'], 'node_id': main, 'max_primary_deliveries': 1,
            'target_scope': script['response_policy']['public_object'],
            'description': 'Answer only a matching actual public request within the original response policy.'},
        'agenda': nodes, 'goal_versions': {'initial': {'id': 'g0', 'summary': goal_text,
            'requirement_ids': ['original_task']}, 'requirements': {'original_task': {'text': goal_text}}, 'change': None},
        'completion_contracts': {'acceptance_ref': 'native_acceptance.json',
            'success_policy': 'Use the unchanged original task native acceptance, never a simulated completion claim.',
            'lifecycle_policy': 'The formal benchmark terminal-and-drained or acknowledged public-completion lifecycle.',
            'no_progress_policy': 'No wait-count, message-count or wall-clock termination.'},
        'fallback_and_budget': {'policies': {**copy.deepcopy(script['fallbacks']),
                'termination': 'Use the formal benchmark lifecycle.', 'no_progress': 'Waiting is diagnostic only.'},
            'query_delay': timer([5, 20]), 'cancel_delay': timer([1, 5]), 'budgets': {'api_format_retries': 2}},
        'evaluation_ref': 'rules.json', 'generation_metadata': {'adapter_version': VERSION,
            'original_script': copy.deepcopy(script), 'original_goal': copy.deepcopy(original_goal),
            'original_script_sha256': canonical_hash(script), 'permission_policy_sha256': permission_hash,
            'rules_sha256': rules_hash, 'goal_representation': 'private original goal retained; public runtime goal is a reference, not rewritten task content'}}


def adapt_record(record, *, training_chitchat=False):
    """Return isolated execution data; never mutate the original task/selection."""
    require(record.get('pipeline') in {'single', 'e2e'}, 'Unknown source pipeline')
    result = copy.deepcopy(record)
    script = record['script']
    idle_audit = {}
    if training_chitchat:
        from .training_chitchat import report, selected_nodes
        nodes = selected_nodes(script)
        idle_audit = {'chitchat': report(script, nodes)}
    if record['pipeline'] == 'e2e':
        if training_chitchat:
            result['script']['chitchat_nodes'] = nodes
        return {'record': result, 'script': result['script'], 'audit': {'version': VERSION,
            'adapted': False, 'source_pipeline': 'e2e', 'script_sha256': canonical_hash(script), **idle_audit}}
    task_ref = {'task_id': record.get('source_task_id', record.get('id')), 'domain': record['domain'],
        'source': copy.deepcopy(script['source_ref']), 'environment': copy.deepcopy(script['environment_ref']),
        'evaluation': {'ref': 'native_acceptance.json', 'sha256': canonical_hash(record['native_acceptance'])}}
    runtime_script = _script(script, task_ref=task_ref, original_goal=record['original_task'],
        permission_hash=canonical_hash(record.get('permission_policy')), rules_hash=canonical_hash(record.get('rules')))
    if training_chitchat:
        runtime_script['chitchat_nodes'] = nodes
        runtime_script['generation_metadata']['training_chitchat'] = idle_audit['chitchat']
    result['script'] = runtime_script
    return {'record': result, 'script': runtime_script, 'audit': {'version': VERSION, 'adapted': True,
        'source_pipeline': 'single', 'execution_pipeline': 'e2e', 'behavior_preserved': script['behavior_id'],
        'original_script_sha256': canonical_hash(script), 'runtime_script_sha256': canonical_hash(runtime_script),
        'original_goal_sha256': canonical_hash(record['original_task']),
        'persona_sha256': canonical_hash(script['persona']), 'fact_count': len(script['user_facts']),
        'source_agenda_count': len(script['agenda']), 'rules_preserved': True,
        'native_acceptance_preserved': True, 'permission_policy_preserved': True,
        'only_record_field_changed': 'script', **idle_audit}}


def validate_request_script(script):
    metadata = script.get('generation_metadata', {})
    require(metadata.get('adapter_version') == VERSION, 'Missing request-adapter provenance')
    original = metadata['original_script']
    require(metadata['original_script_sha256'] == canonical_hash(original), 'Original request script changed')
    expected = _script(original, task_ref=script['task_ref'], original_goal=metadata['original_goal'],
        permission_hash=metadata['permission_policy_sha256'], rules_hash=metadata['rules_sha256'])
    if 'training_chitchat' in metadata:
        from .training_chitchat import report, selected_nodes
        nodes = selected_nodes(original)
        expected['chitchat_nodes'] = nodes
        expected['generation_metadata']['training_chitchat'] = report(original, nodes)
    if script != expected:
        # The formal episode overlays exactly its documented lifecycle prose.
        from gander_e2e.user_completion import effective_runtime_script
        require(script == effective_runtime_script(expected), 'Request runtime script changed outside formal lifecycle overlay')
    return script


def current_request_bindings(frontend, ledger, kind, answered=()):
    """Read native linkage only; never expose the private worker prompt."""
    if frontend is None:
        return []
    native = getattr(frontend, 'native', frontend)
    owner = native.owner_id
    wanted = {'permission'} if kind == 'AUTH_ALLOW' else {'question', 'choice'}
    result, seen = [], set()
    for public in native.public_replies:
        delivery_id = public.get('delivery_id')
        if not delivery_id:
            continue
        delivery = ledger.get_delivery(delivery_id)
        if delivery is None or delivery.owner_id != owner or delivery.topic != 'interaction' or not delivery.interaction_id:
            continue
        interaction = ledger.get_interaction(delivery.interaction_id)
        if (interaction is None or interaction.interaction_id in answered or interaction.owner_id != owner
                or interaction.source != 'worker' or interaction.audience != 'user' or interaction.state != 'pending'
                or interaction.kind not in wanted or not interaction.source_event_id
                or delivery.event_id != interaction.source_event_id):
            continue
        ident = public['event_id']
        if ident in seen:
            continue
        seen.add(ident)
        result.append({'public_message_id': ident, 'delivery_id': delivery_id,
            'interaction_id': interaction.interaction_id, 'native_request_kind': interaction.kind,
            'source_event_id': interaction.source_event_id, 'task_id': interaction.task_id})
    return result


def request_state_type(base):
    class RequestState(base):
        def bindings(self):
            provider = getattr(self, '_request_binding_provider', None)
            visible = {message['id'] for message in self.data['public_history'] if message['role'] == 'assistant'}
            return [binding for binding in (provider() if provider else [])
                    if binding['public_message_id'] in visible]

        def eligible(self, node):
            super().eligible(node)
            if node == self.main:
                require(self.bindings(), 'Request interaction needs a real pending publicly relayed native request')

        def validate_binding(self, binding):
            require(isinstance(binding, dict) and binding in self.bindings(), 'Request binding is absent, stale or not public')

        def validate_plan(self, node, plan):
            super().validate_plan(node, plan)
            if node == self.main:
                self.validate_binding(plan.get('_request_binding'))
                require(plan['_request_binding']['public_message_id'] in plan['public_message_ids'],
                        'Request plan omitted its actual public question')

        def support_fact_ids(self):
            source = self.script['generation_metadata']['original_script']
            facts = {row['fact_id']: row for row in source['user_facts']}
            return [ident for ident in super().support_fact_ids()
                    if facts[ident]['known_to_user'] and facts[ident]['disclosure_policy'] != 'never']

        def candidate(self, plan, generated):
            result = super().candidate(plan, generated)
            if result is not None and plan['_node_id'] == self.main and plan.get('_purpose') != 'support':
                result['_request_binding'] = copy.deepcopy(plan['_request_binding'])
                self.data['pending_delivery']['_request_binding'] = copy.deepcopy(plan['_request_binding'])
                self.save()
            return result

        def receipt(self, delivery_id, accepted):
            pending = copy.deepcopy(self.data.get('pending_delivery'))
            super().receipt(delivery_id, accepted)
            if accepted and pending and pending.get('_request_binding'):
                ident = pending['_request_binding']['interaction_id']
                values = self.data.setdefault('answered_request_interaction_ids', [])
                if ident not in values:
                    values.append(ident)
                self.save()
    return RequestState


def request_protocol_type(base):
    class RequestProtocol(base):
        def decision_packet(self, event):
            packet, context = super().decision_packet(event)
            mapping = {row['id']: f'M{i}' for i, row in enumerate(self.state.data['public_history'], 1)}
            replacements = []
            source = self.state.script['generation_metadata']['original_script']
            for option, choice in list(context['options'].items()):
                if choice['kind'] != 'interaction' or choice['node_id'] != self.state.main:
                    continue
                original = next(row for row in packet['options'] if row['option'] == option)
                packet['options'] = [row for row in packet['options'] if row['option'] != option]
                del context['options'][option]
                for binding in self.state.bindings():
                    replacements.append((choice, original, binding))
            for choice, original, binding in replacements:
                number = max(context['options'], default=-1) + 1
                context['options'][number] = {**copy.deepcopy(choice), '_request_binding': copy.deepcopy(binding)}
                packet['options'].append({**copy.deepcopy(original), 'option': number,
                    'reply_to': mapping[binding['public_message_id']],
                    'request_policy': {key: copy.deepcopy(source['response_policy'].get(key))
                        for key in ('kind', 'public_object', 'scope', 'knowledge_mode', 'wrong_question_policy')},
                    'binding_rule': 'Choose only if this actual public question matches the original object and scope. Otherwise wait or answer support without disclosing reserved facts or granting authorization.'})
            return packet, context

        def _plan(self, node, rule, **kwargs):
            plan = super()._plan(node, rule, **kwargs)
            if node == self.state.main and not kwargs.get('support_message'):
                binding = getattr(self, '_selected_request_binding', None)
                self.state.validate_binding(binding)
                plan['_request_binding'] = copy.deepcopy(binding)
                plan['public_message_ids'] = list(dict.fromkeys([binding['public_message_id'], *plan['public_message_ids']]))
            return plan

        def compile_decision(self, answer, context):
            choice = context['options'].get(answer.get('option'), {})
            self._selected_request_binding = choice.get('_request_binding')
            try:
                return super().compile_decision(answer, context)
            finally:
                self._selected_request_binding = None

        def generation_packet(self, plan):
            packet, context = super().generation_packet(plan)
            if plan['_node_id'] == self.state.main and plan.get('_purpose') != 'support':
                self.state.validate_binding(plan.get('_request_binding'))
                source = self.state.script['generation_metadata']['original_script']
                packet['request_response_policy'] = copy.deepcopy(source['response_policy'])
                packet['request_target'] = copy.deepcopy(source['target_request_spec'])
                packet['instruction'] += (' Answer ONLY the bound real public request within this original policy. '
                    'This does not authorize unrelated operations. If it does not match, replan instead.')
                context['generation_packet'] = copy.deepcopy(packet)
            return packet, context
    return RequestProtocol


def install_request_extension(runtime, original_script, *, benchmark_root=None):
    """Install after the formal runtime, before an episode creates its state.

    All E2E generator/Runner/lifecycle methods remain official. Independent class
    namespaces avoid changing the native validator for ordinary E2E scripts.
    """
    if original_script.get('schema_version') != 'gander-request-snapshot-script-v1':
        return {'version': VERSION, 'applied': False}
    _source_validate(original_script)
    from .benchmark_lifecycle import _compile, _root
    root = _root(benchmark_root)
    vendor = root / 'vendor/gander_e2e'
    native = importlib.import_module('gander_sim.e2e_v6.state')
    native_namespace = {**vars(native), 'validate_script': validate_request_script}
    native_class = _compile(vendor / 'vendor/gander_sim/e2e_v6/state.py', 'EpisodeState', native_namespace)
    completion = importlib.import_module('gander_e2e.user_completion')
    completion_namespace = {**vars(completion), 'NativeEpisodeState': native_class}
    completion_class = _compile(vendor / 'gander_e2e/user_completion.py', 'EpisodeState', completion_namespace)
    runtime.EpisodeState = request_state_type(completion_class)
    runner=getattr(runtime,'Runner',None)
    if getattr(runner,'handles_chitchat',False):
        # bootstrap has already installed the idle runner. Reapply its receipt handler
        # to the request-aware state so an idle delivery never consumes an agenda node.
        from types import SimpleNamespace
        from gander_chitchat import install
        wrapper=SimpleNamespace(EpisodeState=runtime.EpisodeState,Runner=runner.__base__)
        install(wrapper)
        runtime.EpisodeState=wrapper.EpisodeState
    simulator_base = runtime.E2ESimulator
    class RequestSimulator(simulator_base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # The formal constructor owns an isolated HostProtocol global;
            # replace this instance, never mutate another episode's namespace.
            self.protocol = request_protocol_type(type(self.protocol))(self.state)
    runtime.E2ESimulator = RequestSimulator
    adapter_base = runtime.LiveAdapter
    class RequestAdapter(adapter_base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            ledger = self.bundle.harness.native.ledger
            self.state._request_binding_provider = lambda: current_request_bindings(
                self.frontend, ledger, self.state.kind,
                self.state.data.get('answered_request_interaction_ids', []))

        async def deliver(self, request):
            pending = self.state.data.get('pending_delivery') or {}
            binding = pending.get('_request_binding')
            if pending.get('node_id') != self.state.main or pending.get('purpose') == 'support':
                return await super().deliver(request)
            self.state.validate_binding(binding)
            frontend = getattr(self.frontend, 'native', self.frontend)
            previous = getattr(frontend, 'before_user_delivery', None)
            previous_audio = getattr(frontend, '_before_native_user_delivery', None)
            async def after_audio_before_notes(text, *, turn_id, environment_ref=''):
                require(turn_id == request['delivery_id'], 'Request audio delivery identity changed')
                # Run BEFORE the composed literal-note publisher: an expired
                # request must not disclose its reserved literal after slow TTS.
                self.state.validate_binding(binding)
                if previous_audio is not None:
                    value = previous_audio(text, turn_id=turn_id, environment_ref=environment_ref)
                    if inspect.isawaitable(value):
                        await value
            async def actual_delivery(message):
                require(message['turn_id'] == request['delivery_id'], 'Request delivery identity changed')
                self.state.validate_binding(binding)
                if previous is not None:
                    value = previous(message)
                    if inspect.isawaitable(value):
                        await value
            frontend.before_user_delivery = actual_delivery
            frontend._before_native_user_delivery = after_audio_before_notes
            try:
                return await super().deliver(request)
            finally:
                frontend.before_user_delivery = previous
                frontend._before_native_user_delivery = previous_audio
    runtime.LiveAdapter = RequestAdapter
    return {'version': VERSION, 'applied': True, 'behavior': original_script['behavior_id'],
        'original_script_sha256': canonical_hash(original_script),
        'generator': 'formal_E2ESimulator', 'request_binding': 'actual_public_delivery_and_pending_native_interaction',
        'stopping_rules': 'unchanged_formal_benchmark'}
