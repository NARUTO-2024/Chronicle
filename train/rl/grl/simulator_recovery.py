"""Training simulator acceptance and bounded recovery inside the live app-server thread."""
import asyncio
import uuid


def user_tool_schema(schema):
    """Convert the supported function envelopes to the app-server dynamic tool schema."""
    schema = dict(schema)
    nested = schema.pop('function', None)
    if nested is not None:
        if not isinstance(nested, dict) or any(k in schema and schema[k] != v for k, v in nested.items()):
            raise ValueError('Conflicting USER tool definition')
        schema.update(nested)
    if schema.get('type', 'function') != 'function':
        raise ValueError('Unsupported USER tool type')
    schema['type'] = 'function'
    params = schema.pop('parameters', None)
    if params is not None:
        if 'inputSchema' in schema and schema['inputSchema'] != params:
            raise ValueError('Conflicting USER tool argument schemas')
        schema['inputSchema'] = params
    return schema


def simulator_type(native, installed, options):
    from gander_benchmark.runtime.simulator_retry import preflight
    from gander_benchmark.runtime.technical_retry import TechnicalRetryExhausted
    from gander_e2e.runtime import SimulatorRetryExhausted
    from gander_sim.e2e_v6.state import EndProposalRejected
    from gander_snapshot.service_turn import ServiceTransportError

    class TrainingSimulator(installed):
        async def generate(self, plan):
            def validate(value):
                if value.get('status') == 'replan':
                    # This native branch validates the envelope and returns without
                    # changing state. A successful replan has no utterance to deliver.
                    self.state.candidate(plan, value)
                else:
                    preflight(self.state, 'candidate', plan, value)
            return await self._recover('GENERATE', lambda: native.generate(self, plan), validate)

        async def turn(self, prompt_name, packet, **kwargs):
            current = getattr(self, '_local_recovery', None) or {}
            if current.get('validation_feedback'):
                packet = {**packet, 'previous_validation_error': current['validation_feedback']}
            return await super().turn(prompt_name, packet, **kwargs)

        async def _recover(self, phase, operation, validate=None):
            if phase not in ('DECIDE', 'GENERATE') or getattr(self, '_local_recovery', None) is not None:
                return await super()._recover(phase, operation, validate)
            logical = phase.lower() + '-' + uuid.uuid4().hex
            recovery = previous = feedback = None
            exhausted_sequences = 0
            for attempt in range(1, 5):
                service = self.service
                thread = service.thread_id
                relay = getattr(service, 'relay', None)
                before = getattr(relay, '_technical_exhaustions', 0)
                self._local_recovery = dict(logical_id=logical, attempt=attempt,
                                            previous_error=previous, recovery=recovery, validation_feedback=feedback)
                if relay is not None:
                    relay._technical_route = 'primary' if attempt <= 3 else 'fallback'
                self._retry_record(logical, phase, attempt, 'started')
                try:
                    value = await operation()
                    if validate:
                        validate(value)
                    self._retry_record(logical, phase, attempt, 'completed')
                    return value
                except (asyncio.CancelledError, EndProposalRejected):
                    raise
                except (ValueError, KeyError, ServiceTransportError, SimulatorRetryExhausted,
                        TechnicalRetryExhausted, TimeoutError, ConnectionError) as error:
                    previous = type(error).__name__
                    # Only host validation messages are supplied to the simulator.
                    feedback = str(error)[:320] if isinstance(error, (ValueError, KeyError)) else None
                    exhausted = (getattr(relay, '_technical_exhaustions', 0) > before
                                 or isinstance(error, TechnicalRetryExhausted))
                    exhausted_sequences += int(exhausted)
                    self._retry_record(logical, phase, attempt, 'failed', error_type=previous,
                        reason_code=getattr(error, 'reason_code', None), transport_budget_exhausted=exhausted)
                    if (attempt == 4 or exhausted_sequences >= 2 or not self.state.active()
                            or self.state.data.get('pending_delivery') or not thread):
                        self._retry_record(logical, phase, attempt, 'exhausted_or_unsafe')
                        raise TechnicalRetryExhausted(phase) from error
                    try:
                        recovery = await service.prepare_retry(error)
                    except Exception as exc:
                        self._retry_record(logical, phase, attempt, 'settlement_failed', error_type=type(exc).__name__)
                        raise TechnicalRetryExhausted('turn_settlement') from exc
                    if not recovery.get('turn_terminated') or service.thread_id != thread:
                        raise TechnicalRetryExhausted('previous_turn_not_settled_on_same_thread') from error
                    if recovery.get('native_user_action_outcome_unknown'):
                        recovery = {**recovery, 'require_format_recovery': True}
                    delay = min(options['backoff_max_seconds'], options['backoff_seconds'] * 2 ** (attempt - 1))
                    self._retry_record(logical, phase, attempt, 'backoff', seconds=delay,
                        turn_terminated=True, previous_turn_id=recovery.get('previous_turn_id'),
                        native_user_action_attempted=bool(recovery.get('native_user_action_attempted')))
                    await asyncio.sleep(delay)
                finally:
                    self._local_recovery = None
                    if relay is not None:
                        relay._technical_route = 'primary'
    return TrainingSimulator

def multitask_simulator_type(native):
    class TrainingMultitaskSimulator(native):
        async def generate(self, node, public):
            # Full rollout retains its usual terminal verifier. During composition
            # it also accepts the native wait envelope after a verifier rejection.
            previous = self.include_delivery_receipts
            self.include_delivery_receipts = True
            try:
                return await super().generate(node, public)
            finally:
                self.include_delivery_receipts = previous
    return TrainingMultitaskSimulator
