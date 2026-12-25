"""Small multi-node adapter for the reference E2E event-driven runner contract."""
import asyncio
import copy
from contextlib import contextmanager
import time


class EventGate:
    """Polling, busy flags, token deltas and retry logs do not trigger DECIDE."""
    def __init__(self):
        self.seen = None

    @staticmethod
    def signature(public, tasks):
        return (tuple(m['id'] for m in public),
                tuple(sorted((t.task_id, t.status) for t in tasks)))

    def consume(self, public, tasks):
        signature = self.signature(public, tasks)
        if signature == self.seen:
            return False
        self.seen = signature
        return True


class Progress:
    """Count real activity; bounded model service time is excluded from idle."""
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.last = clock()
        self.active = {}

    def mark(self):
        self.last = self.clock()

    def begin(self, key):
        self.active.setdefault(key, self.clock())

    def end(self, key):
        start = self.active.pop(key, None)
        if start is not None:
            self.last += max(0, self.clock() - max(start, self.last))

    @contextmanager
    def inference(self):
        token = object()
        self.begin(token)
        try:
            yield
        finally:
            self.end(token)

    def expired(self, seconds=600):
        return not self.active and self.clock() - self.last >= seconds


async def drive(*, frontend, harness, simulator, coverage, public, wake,
                assess, deliver, trace, update, poll_seconds=1,
                pending_deliveries=lambda: False):
    """Reuse native lifecycle; specialize only authored multi-node selection.

    A consumed WAIT/END is retained until a genuine public/lifecycle change.
    Native terminal state alone cannot bypass the authored-node minimum or
    an unanswered public question. Lack of progress remains watchdog-owned.
    """
    from gander_sim.e2e_v6.native_collection import collection_lifecycle
    from gander_benchmark.runtime.technical_retry import TechnicalRetryExhausted
    gate, decision, revision = EventGate(), None, None
    from gander_chitchat import IdlePoll
    idle = IdlePoll(getattr(coverage, 'chitchat', {}).values())
    eligible = []
    reviewed = None
    unanswered = True
    blocked = None
    idle_nudged = None
    def signature():
        return gate.signature(public, harness.tasks(frontend.owner_id))
    def native_lifecycle(tasks):
        last = public[-1]['id'] if public else None
        return collection_lifecycle(task_statuses={t.task_id: t.status for t in tasks},
            frontend_busy=frontend.is_busy, pending_deliveries=pending_deliveries(),
            last_public_message_id=last, expected_last_public_message_id=last,
            has_public_user_input=any(m['role']=='user' for m in public))
    while True:
        # Clear before observation so notifications during model calls survive.
        wake.clear()
        if getattr(getattr(frontend, 'client', None), 'model_failed', False) and not frontend.is_busy:
            raise RuntimeError('Frontend model output failed protocol validation; retained as model failure')
        if frontend.error:
            if getattr(getattr(frontend, 'client', None), 'exhausted', False):
                raise TechnicalRetryExhausted('frontend')
            raise RuntimeError('Frontend failed: ' + str(frontend.error))
        tasks = harness.tasks(frontend.owner_id)
        if gate.consume(public, tasks):
            trace.progress.mark()
            revision = len(public)
            observed = signature()
            with trace.progress.inference():
                await assess()
                if observed != signature():
                    continue
                eligible, unanswered = await simulator.eligible(coverage, copy.deepcopy(public))
                if observed != signature():
                    continue
                node = eligible[0] if eligible else None
                target=getattr(simulator,'window_collection_target',None)
                if target and eligible:
                    kind,band=target
                    heard=sum(m['role']=='user' for m in public)
                    if band=='late' and heard<2:
                        # Only reorder branches whose authored triggers are already satisfied.
                        other=next((n for n in eligible if n['kind']!=kind),None)
                        if other is not None:
                            node=other
                        elif unanswered and public and public[-1]['role']=='assistant':
                            node=None
                    else:
                        node=next((n for n in eligible if n['kind']==kind),node)
                # Only lifecycle metadata, never private backend reasoning/results.
                execution={'task_statuses': {t.task_id: t.status for t in tasks},
                           'terminal_and_idle': bool(native_lifecycle(tasks)),
                           'unanswered_public_question': bool(unanswered and public and public[-1]['role']=='assistant')}
                choices = [node]
                if node and execution.get('unanswered_public_question'):
                    # The authored condition can be unrelated to the actual question.
                    # A spontaneous answer has no authored node or coverage credit.
                    choices.append(None)
                for selected in choices:
                    decision = await simulator.decide(selected, copy.deepcopy(public), coverage, execution=execution)
                    trace('simulator_decision', public_revision=revision,
                          node_id=selected['id'] if selected else None, decision=decision)
                    if observed != signature():
                        break
                    reviewed = observed
                    if decision['action'] != 'speak':
                        continue
                    text, attachments = await simulator.generate(selected, copy.deepcopy(public))
                    if observed != signature():
                        trace('discarded_generation', reason='public_context_changed', text=text)
                        break
                    if text is None:
                        trace('simulator_generation_deferred', public_revision=revision, node_id=selected['id'])
                        eligible = [n for n in eligible if n['id'] != selected['id']]
                        decision = {'action': 'wait', 'reason': 'conditional follow-up deferred before delivery'}
                        continue
                    await deliver(selected, text, attachments)
                    decision = None
                    update('collecting')
                    break
                if decision is None or observed != signature():
                    continue
            update('awaiting_public_event')
        if (decision and decision['action'] in {'wait', 'end'}
                and reviewed == signature()):
            tasks = harness.tasks(frontend.owner_id)
            conditions = {
                'coverage_satisfied': coverage.report()['satisfied'],
                'latest_public_reply_reviewed': bool(public and public[-1]['role'] == 'assistant'),
                'no_unanswered_question': not unanswered,
                'no_pending_delivery': not pending_deliveries(),
                'frontend_idle': not frontend.is_busy,
                'latest_dialogue_and_task_state_reviewed': reviewed == signature(),
            }
            lifecycle = native_lifecycle(tasks)
            if lifecycle and all(conditions.values()):
                trace('native_collection_complete', lifecycle=lifecycle,
                      coverage_satisfied=True, completion_conditions=conditions,
                      policy_version='covered_terminal_and_drained_v2')
                return lifecycle['reason']
            if lifecycle:
                # Guard against mathematical idle-wait deadlock: both frontend and backend are
                # completely idle (terminal), so no new assistant message can ever arrive unless
                # the user speaks. Give the simulator one explicit nudge; if it still waits/ends,
                # terminate cleanly rather than hanging 600s for TimeoutError.
                if (not pending_deliveries() and not frontend.is_busy
                        and public and public[-1]['role'] == 'assistant'):
                    if decision['action'] == 'wait' and idle_nudged != reviewed:
                        idle_nudged = reviewed
                        observed = signature()
                        nudge_exec = {
                            'task_statuses': {t.task_id: t.status for t in tasks},
                            'terminal_and_idle': True,
                            'unanswered_public_question': bool(unanswered),
                            'idle_deadlock_notice': (
                                'All assistant tasks have finished and the assistant is completely idle. '
                                'No further message will arrive unless you speak now (to clarify/answer/follow up) '
                                'or choose end.'
                            ),
                        }
                        with trace.progress.inference():
                            decision = await simulator.decide(None, copy.deepcopy(public), coverage, execution=nudge_exec)
                            trace('simulator_decision', public_revision=len(public), node_id=None,
                                  decision=decision, idle_nudge=True)
                            if observed == signature() and decision['action'] == 'speak':
                                text, attachments = await simulator.generate(None, copy.deepcopy(public))
                                if observed == signature() and text is not None:
                                    await deliver(None, text, attachments)
                                    decision = None
                                    update('collecting')
                                    continue
                    if (reviewed == signature() and decision and decision['action'] in {'wait', 'end'}
                            and not frontend.is_busy and not pending_deliveries()):
                        trace('native_collection_complete', lifecycle=lifecycle,
                              coverage_satisfied=conditions['coverage_satisfied'],
                              completion_conditions=conditions,
                              idle_deadlock_resolved=True,
                              policy_version='covered_terminal_and_drained_v2')
                        return lifecycle['reason']
                reason = (reviewed, tuple(conditions.items()))
                if reason != blocked:
                    trace('collection_completion_deferred', lifecycle=lifecycle,
                          completion_conditions=conditions,
                          policy_version='covered_terminal_and_drained_v2')
                    update('awaiting_completion_conditions')
                    blocked = reason
            allowed = (decision['action'] == 'wait' and not eligible and not unanswered and public
                       and public[-1]['role'] == 'assistant' and not frontend.is_busy and not pending_deliveries())
            node = idle.choose(allowed, getattr(coverage, 'chitchat_deliveries', {}))
            if node:
                await deliver(node, node['user'], [])
                decision = None
                update('collecting')
                continue
        try:
            await asyncio.wait_for(wake.wait(), timeout=poll_seconds)
        except asyncio.TimeoutError:
            pass  # Only observe again. No new history/model call for this tick.
