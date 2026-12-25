"""Native GPT-Live components and continuous-stream evidence for the multi-task runner."""
import asyncio
from pathlib import Path
import shutil
import sys
import uuid

from common import BENCH, read, save, sha

LIVE = BENCH / 'gpt_live_eval'
if str(LIVE) not in sys.path:
    sys.path.insert(0, str(LIVE))


class UserSpeech:
    def __init__(self, config, episode, progress):
        from gpt_live_eval.tts_client import TTSPool
        self.pool = TTSPool(config['tts_endpoints'])
        self.staging = Path(config['tts_output_root']) / episode
        self.progress = progress

    async def synthesize(self, text, *, destination, utterance_id, voice_key):
        from gander_benchmark.runtime.technical_retry import TechnicalRetryExhausted
        from gpt_live_eval.tts_client import validate_audio
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            with self.progress.inference():
                result = await self.pool.synthesize(text, destination=self.staging / destination.name,
                                                    utterance_id=utterance_id, voice_key=voice_key)
            source = result['audio']['path']
            await asyncio.to_thread(shutil.copyfile, source, destination)
            result = {**result, 'source_audio': source, 'audio': validate_audio(destination, result['receipt'])}
            save(destination.with_suffix('.live-tts.json'), result)
            return result
        except Exception as exc:
            raise TechnicalRetryExhausted('user_tts') from exc

    async def close(self):
        await self.pool.close()


def build(context, config, on_public, before_delivery):
    from gander_benchmark.runtime.contracts import FrontendContext
    from gpt_live_eval.frontend import LiveFrontend
    from gpt_live_eval.native_backend import NativeBackend, NativeHarness
    env = context.environment
    binary = env['runtime_root'] + '/codex'
    env['codex_binary_sha256'] = context.docker('exec', env['backend_container'],
                                                'sha256sum', binary).split()[0]
    save(Path(env['run_dir']) / 'environment.json', env)
    backend = NativeBackend(context)
    harness = NativeHarness(context, backend)
    front_context = FrontendContext(context, harness, 'multi-live-' + uuid.uuid4().hex,
                                   env['episode_id'], on_public, lambda _: 'g0', '')
    frontend = LiveFrontend(front_context, tts=UserSpeech(config, env['episode_id'], context.trace.progress))
    frontend.before_user_delivery = before_delivery
    return backend, harness, frontend


def extract(attempt, persona):
    from gpt_live_eval.scoring import observed_turns
    from turn_scoring import lines
    trace_path = attempt / 'trace.jsonl'
    events = []
    for sequence, row in enumerate(lines(trace_path), 1):
        event = dict(row, sequence=sequence, event_type=row['event'])
        event.setdefault('event_id', f'multi-live-{sequence}')
        events.append(event)
    boundaries = {p.stem: read(p) for p in (attempt / 'input_boundaries').glob('*.json')}
    public = lines(attempt / 'public_dialogue.jsonl')
    idle = {r['id'] for r in public if r.get('speech_kind') == 'chitchat'}
    terminal = read(attempt / 'collection_termination.json')
    turns = observed_turns(attempt, events, {'persona': persona or {'profile_available': False}},
                           {'technical_failure': terminal['status'] == 'technical_failed'})
    notes = {}
    for turn in turns:
        value = turn['input']
        delivery = value['trigger'].get('delivery_id')
        boundary = boundaries.get(delivery, {})
        if delivery:
            path = attempt / 'literal_notes' / (delivery + '.json')
            if path.is_file():
                actual = {(n['path'], n.get('sha256')) for n in read(path)['records']}
                for note in boundary.get('literal_attachments', []):
                    if (note['path'], note.get('sha256')) in actual:
                        notes[note['path']] = note
        if notes:
            value['literal_attachments_evaluator_only'] = {'notes': list(notes.values())}
        if delivery in idle:
            turn['input_kind'] = value['trigger']['kind'] = 'CHITCHAT'
        errors = turn['excluded_reasons']
        turn.update(status='evidence_error' if errors else 'ready', reason=';'.join(errors))
    evidence = dict(sample_id=read(attempt / 'frozen/row.json')['sample_id'],
                    protocol='multitaYOUR_API_KEY', turns=turns, audit_errors=[],
                    request_coverage={'native_inputs': len(turns), 'boundary': 'observed input to next input'},
                    source_hashes={str(trace_path): sha(trace_path)})
    save(attempt / 'turn_evaluation/evidence.json', evidence)
    return evidence
