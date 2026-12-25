"""Private Docker-side RPC over the unchanged tau3 environment and evaluator."""
import contextlib
import importlib
import json
from pathlib import Path
import sys
import traceback
import types
import time
import datetime

WIRE = sys.stdout


def light_package(name, path):
    module = types.ModuleType(name)
    module.__path__, module.__file__ = [path], path + '/__init__.py'
    sys.modules[name] = module


def encode(value):
    if hasattr(value, 'model_dump'):
        return value.model_dump(mode='json')
    return value


def main():
    sys.path.insert(0, '/opt/tau/src')
    # Avoid importing optional voice orchestrators from tau2's top-level re-exports.
    # Actual task, environment, tools and evaluator modules remain source-identical.
    light_package('tau2', '/opt/tau/src/tau2')
    for package in ('tau2.voice.audio_native.openai', 'tau2.agent', 'tau2.agent.base'):
        light_package(package, '/opt/tau/src/' + package.replace('.', '/'))
    from tau2.data_model.tasks import Task
    from tau2.data_model.message import AssistantMessage, UserMessage, ToolCall, ToolMessage
    config = json.loads(Path('/opt/task.json').read_text())
    module = importlib.import_module('tau2.domains.' + config['domain'] + '.environment')
    task = Task.model_validate(config['task'])
    environment = module.get_environment(**config.get('env_kwargs', {}))
    initial = task.initial_state
    history = list(initial.message_history or []) if initial else []
    environment.set_state(initialization_data=initial.initialization_data if initial else None,
        initialization_actions=initial.initialization_actions if initial else None, message_history=history)
    native_calls = []
    started = time.time()
    for line in sys.stdin:
        try:
            request = json.loads(line)
            op = request['op']
            with contextlib.redirect_stdout(sys.stderr):
                if op == 'initialize':
                    result = {'policy': environment.get_policy(),
                        'tools': [t.openai_schema for t in environment.get_tools()],
                        'user_tools': [t.openai_schema for t in environment.get_user_tools()] if environment.user_tools else [],
                        'initial_db_hash': environment.get_db_hash()}
                elif op == 'call':
                    actor = request.get('actor', 'assistant')
                    name, args = request['name'], request['arguments']
                    ident = request['id']
                    call = ToolCall(id=ident, name=name, arguments=args, requestor=actor)
                    result = environment.get_response(call)
                    native_calls.append({'id': ident, 'actor': actor, 'name': name, 'arguments': args,
                                         'result': encode(result)})
                    message_cls = UserMessage if actor == 'user' else AssistantMessage
                    history.append(message_cls(role=actor, content=None, tool_calls=[call]))
                    history.append(result)
                    result = {'content': result.content, 'error': result.error}
                elif op == 'public':
                    message_cls = UserMessage if request['role'] == 'user' else AssistantMessage
                    history.append(message_cls(role=request['role'], content=request['text']))
                    result = {'recorded': True}
                elif op == 'snapshot':
                    result = {'db': encode(environment.tools.db),
                              'user_db': encode(getattr(environment.user_tools, 'db', None)),
                              'db_hash': environment.get_db_hash(), 'calls': native_calls,
                              'native_messages': [encode(m) for m in history]}
                elif op == 'restore_evaluation_history':
                    # Offline native re-grading uses preserved real messages, never new actor output.
                    from pydantic import TypeAdapter
                    from tau2.data_model.message import Message
                    history = TypeAdapter(list[Message]).validate_python(request['messages'])
                    result = {'messages': len(history)}
                elif op == 'evaluate':
                    registry_module = types.ModuleType('tau2.registry')
                    registry_module.registry = types.SimpleNamespace(get_env_constructor=lambda domain: module.get_environment)
                    sys.modules['tau2.registry'] = registry_module
                    from tau2.evaluator.evaluator import evaluate_simulation, EvaluationType
                    from tau2.data_model.simulation import SimulationRun, TerminationReason
                    import tau2.evaluator.evaluator_nl_assertions as nl
                    def host_generate(*, messages, **kwargs):
                        print(json.dumps({'llm_request': [{'role': m.role, 'content': m.content} for m in messages]}),
                              file=WIRE, flush=True)
                        answer = json.loads(sys.stdin.readline())
                        return AssistantMessage(role='assistant', content=answer['content'])
                    nl.generate = host_generate
                    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
                    simulation = SimulationRun(id=config['task']['id'], task_id=task.id,
                        start_time=datetime.datetime.fromtimestamp(started, datetime.timezone.utc).isoformat(),
                        end_time=now, duration=time.time()-started,
                        termination_reason=TerminationReason(request['termination_reason']),
                        messages=history)
                    reward = evaluate_simulation(simulation, task, EvaluationType.ALL, False, config['domain'],
                                                 env_kwargs=config.get('env_kwargs', {}))
                    result = {'status': 'ok', 'task_score': reward.reward, 'native_reward': encode(reward),
                              'native_messages': [encode(m) for m in history]}
                else:
                    raise ValueError('Unsupported private operation')
            print(json.dumps({'ok': True, 'result': encode(result)}, ensure_ascii=False, default=encode), file=WIRE, flush=True)
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            print(json.dumps({'ok': False, 'error_type': type(exc).__name__, 'error': str(exc)}), file=WIRE, flush=True)


if __name__ == '__main__':
    # Third-party initialization may print non-JSON notices. Keep the wire clean.
    with contextlib.redirect_stdout(sys.stderr):
        # The request loop explicitly writes only JSON replies to WIRE.
        main()
