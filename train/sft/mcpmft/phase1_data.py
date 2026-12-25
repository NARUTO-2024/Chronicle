"""CPU-only preparation/audit for 40k Kaiyuan S2S + 30k Nemotron tool samples.

Never starts Ray, loads model weights, generates speech, or trains a model.
S3 targets must be extracted separately with the repository's data_cli s3 command.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import itertools
import json
import math
import os
from pathlib import Path, PurePosixPath
import struct
import time

from mcpmft.args import ProjectConfig, load_project_document
from mcpmft.data.sample import AudioRef, OmniSample, Turn, infer_capabilities
from mcpmft.frontbrain.serialize import serialize_frontbrain_sample
from mcpmft.tool_protocol import normalize_tool_call, normalize_tool_schema

DEFAULT_DATA = Path('/cpfs_intern/users/user.lyz/Omni-Interaction-Agent/train/phase1')
DEFAULT_TOKENIZER = '/cpfs_intern/users/user.lyz/checkpoint/Gander/thinker'
FORMAT = 'gander_phase1_sequential_duplex_v1'


class InvalidSample(ValueError):
    pass


def compose_gander_base(gander_root, destination):
    """Merge materialized release indexes using symlinks, without loading weights.

    A complete base is needed for both training and inference: thinker/ alone has
    no TTS tensors, and trainable-only checkpoints omit the frozen speaker projector.
    """
    root, destination = Path(gander_root).resolve(), Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    thinker = root / 'thinker'
    index = json.loads((thinker / 'model.safetensors.index.json').read_text())
    talker = root / 'talker/model.safetensors'
    with talker.open('rb') as handle:
        length = struct.unpack('<Q', handle.read(8))[0]
        header = json.loads(handle.read(length))
    talker_keys = {key for key in header if key != '__metadata__'}
    if not talker_keys or any(not key.startswith('tts.') for key in talker_keys):
        raise ValueError('Gander talker must contain materialized tts.* tensors')
    if talker_keys & set(index['weight_map']):
        raise ValueError('Thinker and Talker checkpoint keys overlap')
    for name in set(index['weight_map'].values()):
        if not (thinker / name).is_file():
            raise FileNotFoundError(thinker / name)
    destination.mkdir(parents=True)
    for path in thinker.iterdir():
        if path.is_file() and path.name not in {'config.json', 'model.safetensors.index.json'}:
            (destination / path.name).symlink_to(path)
    talker_name = 'gander-talker.safetensors'
    (destination / talker_name).symlink_to(talker)
    index['weight_map'].update({key: talker_name for key in talker_keys})
    index.setdefault('metadata', {})['total_size'] = (
        index.get('metadata', {}).get('total_size', 0)
        + sum(value['data_offsets'][1] - value['data_offsets'][0]
              for key, value in header.items() if key != '__metadata__'))
    config = json.loads((thinker / 'config.json').read_text())
    config['init_tts'] = True
    write_json(destination / 'config.json', config)
    write_json(destination / 'model.safetensors.index.json', index)
    write_json(destination / 'composition.json', {'thinker': str(thinker), 'talker': str(talker),
        'tensor_count': len(index['weight_map']), 'talker_tensor_count': len(talker_keys),
        'weight_storage': 'symlinks_to_original_materialized_release'})


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load_tokenizer(path):
    os.environ.setdefault('HF_MODULES_CACHE', '/tmp/gander-phase1-hf-modules')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    from transformers import AutoTokenizer
    from mcpmft.tokenizer_tools import assert_minicpmo_tokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True, local_files_only=True)
    assert_minicpmo_tokenizer(tokenizer)
    return tokenizer


def kaiyuan_relative(value):
    """The source deliberately spells the directory 'sematic'; do not correct it."""
    value = str(value)
    if '/latent/' in value:
        value = value.split('/latent/', 1)[1]
    path = PurePosixPath(value)
    if path.is_absolute() or '..' in path.parts or not path.parts:
        raise InvalidSample('unrecognized_kaiyuan_path')
    if path.parts[0] not in {'sematic', 'shengxue', 'answer', 'if'}:
        raise InvalidSample('unexpected_kaiyuan_root')
    return path.as_posix()


def audio_ref(path):
    import soundfile as sf

    info = sf.info(str(path))
    if info.frames <= 0 or info.samplerate <= 0 or info.channels != 1:
        raise InvalidSample('empty_or_nonmono_audio')
    duration_ms = math.ceil(info.frames * 1000 / info.samplerate)
    ref = AudioRef(path=str(path), sample_rate=info.samplerate,
                   source={'native_frames': info.frames, 'native_sample_rate': info.samplerate,
                           'duration_ms': duration_ms, 'pairing': 'source_metadata'})
    return ref, duration_ms


def text_units(text, tokenizer, tokens_per_unit):
    return max(1, math.ceil(len(tokenizer.encode(text, add_special_tokens=False)) / tokens_per_unit))


def finish_sample(sample_id, turns, tools, meta, source_system=''):
    if source_system.strip():
        meta['pinned_context'] = '\n<source_system>\n' + source_system + '\n</source_system>\n'
        meta['requires_pinned_context'] = True
    meta.update(format=FORMAT, timing='synthetic_sequential_not_observed_overlap',
                strict_no_truncation=True, thinking=False)
    return OmniSample(sample_id, turns, infer_capabilities(turns, omniflow=True, tools=tools), tools, meta)


def convert_kaiyuan(row, root, tokenizer, *, text_per_unit=8, max_talker=4096):
    question = row.get('audio') or row.get('question_audio')
    answer = row.get('answer_text') or row.get('answer')
    if not question or not isinstance(answer, str) or not answer.strip() or not row.get('answer_audio'):
        raise InvalidSample('missing_kaiyuan_pair')
    relative = kaiyuan_relative(question)
    user_audio, user_ms = audio_ref(root / relative)
    answer_audio, answer_ms = audio_ref(root / kaiyuan_relative(row['answer_audio']))
    n_text = len(tokenizer.encode(answer, add_special_tokens=False))
    n_units = math.ceil(n_text / text_per_unit)
    # Conservative bound for speech_tokenizer_v2_25hz; exact S3 lengths are checked
    # after extraction. Include all text conditions, one audio BOS per unit and EOS.
    packed_bound = math.ceil(answer_ms * 25 / 1000) + 8 + n_text + n_units + 2
    if packed_bound > max_talker:
        raise InvalidSample('talker_duration_bound')
    start = math.ceil(user_ms / 1000) * 1000
    turns = [
        Turn(role='user', audio_in=user_audio, start_ms=0, end_ms=user_ms,
             meta={'transcript_provenance': row.get('question')}),
        Turn(role='assistant', text=answer, speech_out=answer_audio,
             start_ms=start, end_ms=start + max(answer_ms, n_units * 1000),
             turn_state='complete'),
    ]
    sample_id = 'kaiyuan_' + hashlib.sha256(relative.encode()).hexdigest()[:20]
    return finish_sample(sample_id, turns, [], {
        'source': {'dataset': 'kaiyuan', 'file': row['_source_file'], 'row': row['_source_row'],
                   'question_audio': relative},
        'talker_enabled': True, 'estimated_talker_tokens_upper_bound': packed_bound,
        'excluded_fields': ['cot', 'generate_cot', 'cot-concated', 'audio_label'],
    })


def convert_agent(row, data_root, mapping, tokenizer, *, text_per_unit=8):
    sample_id = row['id']
    tools = row.get('tools') or []
    schemas = [normalize_tool_schema(schema) for schema in tools]
    names = [schema['name'] for schema in schemas]
    if len(names) != len(set(names)):
        raise InvalidSample('duplicate_tool_schema')
    clock = 0
    turns = []
    source_system = []
    call_names = {}
    for source in row['turns']:
        role = source['role']
        source_meta = source.get('meta') or {}
        provenance = {'native_message_index': source_meta.get('native_message_index')}
        if role == 'system':
            if source.get('text'):
                source_system.append(source['text'])
            continue
        if role == 'user':
            if source.get('audio_in'):
                request_id = source_meta.get('tts_request_id')
                if (sample_id, request_id) not in mapping:
                    raise InvalidSample('missing_audio_mapping')
                ref, duration = audio_ref(data_root / mapping[sample_id, request_id])
                turns.append(Turn(role='user', audio_in=ref, start_ms=clock,
                    end_ms=clock + duration, meta={**provenance,
                    'tts_request_id': request_id,
                    'user_text_provenance': source_meta.get('user_text_provenance')}))
                clock += math.ceil(duration / 1000) * 1000
            elif source.get('text'):
                raise InvalidSample('user_text_without_audio')
        elif role == 'assistant':
            text = source.get('text') or ''
            if text:
                duration = text_units(text, tokenizer, text_per_unit) * 1000
                turns.append(Turn(role='assistant', text=text, start_ms=clock,
                    end_ms=clock + duration, turn_state='complete', meta=dict(provenance)))
                clock += duration
            raw_calls = source.get('tool_calls') or []
            calls = [normalize_tool_call(call) for call in raw_calls]
            if any(call['name'] not in names for call in calls):
                raise InvalidSample('called_tool_not_in_schema')
            for raw, call in zip(raw_calls, calls):
                if raw.get('id'):
                    call_names[raw['id']] = call['name']
            for offset in range(0, len(calls), 4):
                turns.append(Turn(role='assistant', tool_calls=calls[offset:offset + 4],
                    start_ms=clock, end_ms=clock + 1000,
                    meta={**provenance, 'tool_block_index': clock // 1000,
                          'original_call_ids': [c.get('id') for c in raw_calls[offset:offset + 4]]}))
                clock += 1000
        elif role == 'tool':
            call_id = source_meta.get('tool_call_id')
            response = source.get('tool_response')
            if response is None:
                response = source.get('text') or ''
            if call_id and call_id not in call_names:
                raise InvalidSample('tool_response_without_visible_call')
            turns.append(Turn(role='tool', start_ms=clock, end_ms=clock + 1000,
                tool_response={'name': call_names.get(call_id), 'content': response},
                meta={**provenance, 'tool_call_id': call_id, 'tool_block_index': clock // 1000}))
            clock += 1000
        else:
            raise InvalidSample('unsupported_role')
    if not any(t.audio_in for t in turns) or not any(t.role == 'assistant' for t in turns):
        raise InvalidSample('missing_agent_input_or_target')
    return finish_sample(sample_id, turns, tools,
        {'source': row.get('meta', {}).get('source', {}), 'dataset': 'nemotron-tooluse35k',
         'talker_enabled': False, 'supervision': 'assistant_text_control_and_tool_calls'},
        '\n'.join(source_system))


def serialized_audit(sample, tokenizer, max_seq, text_per_unit=8, speech_per_unit=50):
    # At least 10 microphone positions + unit boundaries + control per second.
    end = max((turn.end_ms or 0 for turn in sample.turns), default=0)
    if math.ceil(end / 1000) * 13 > max_seq:
        raise InvalidSample('thinker_timeline_lower_bound')
    result = serialize_frontbrain_sample(sample, tokenizer, max_seq_length=10**9,
        text_tokens_per_block=text_per_unit, speech_tokens_per_unit=speech_per_unit)
    if len(result.input_ids) > max_seq:
        raise InvalidSample('thinker_sequence_too_long')
    supervised = sum(label != -100 for label in result.labels)
    if not supervised:
        raise InvalidSample('no_supervised_tokens')
    return {'tokens': len(result.input_ids), 'supervised_tokens': supervised,
            'units': len(set(result.unit_ids) - {-1}), 'speech_segments': len(result.speech_segments)}


def read_kaiyuan(root):
    result = []
    for name in ['cot-answer.json', 'total_data_v8.jsonl']:
        path = root / 'jsonl' / name
        with path.open() as handle:
            rows = json.load(handle) if path.suffix == '.json' else (json.loads(line) for line in handle)
            for index, row in enumerate(rows):
                # Keep only the paired public answer, never latent-model chain of thought.
                keep = {key: row[key] for key in ('audio', 'question_audio', 'question',
                        'answer_text', 'answer', 'answer_audio') if key in row}
                keep.update(_source_file=name, _source_row=index)
                result.append(keep)
    return result


def heldout_audio(root):
    result = set()
    for name in ['cot-answer.json', 'total_data_v8.jsonl']:
        path = root / 'jsonl/diffusion/test' / name
        if path.exists():
            with path.open() as handle:
                rows = json.load(handle) if path.suffix == '.json' else map(json.loads, handle)
                for row in rows:
                    result.add(kaiyuan_relative(row.get('audio') or row['question_audio']))
    return result


def source_order(seed, sample_id):
    return hashlib.sha256(f'{seed}:{sample_id}'.encode()).hexdigest()


def prepare(args):
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    for name in ['kaiyuan_40k.jsonl', 'agent_30k.jsonl', 'PREPARED.json', 'TRAINING_READY.json']:
        if (output / name).exists():
            raise FileExistsError(f'Use a new output directory; refusing to overwrite {output / name}')
    tokenizer = load_tokenizer(args.tokenizer)
    compose_gander_base(args.gander_root, output / 'gander_joint_base')
    data_root = Path(args.data_root).resolve()
    kai_root = data_root / 'dataset/kaiyuan-wav'
    agent_root = data_root / 'data/nemotron-tooluse35k'
    mapping = {}
    for line in (agent_root / 'audio_mapping.jsonl').open():
        row = json.loads(line)
        key = (row['id'], row['request_id'])
        path = PurePosixPath(row['path'])
        if key in mapping or path.is_absolute() or '..' in path.parts or not str(path).startswith('agent/wavs/'):
            raise ValueError('Duplicate or unsafe audio mapping')
        mapping[key] = str(path)
    kaiyuan = read_kaiyuan(kai_root)
    heldout = heldout_audio(kai_root)
    source_counts = {'kaiyuan_rows': len(kaiyuan), 'heldout_question_audio': len(heldout)}
    unique = {}
    duplicate_count = 0
    for row in kaiyuan:
        key = kaiyuan_relative(row.get('audio') or row['question_audio'])
        if key in unique:
            duplicate_count += 1
            if row.get('answer_text', row.get('answer')) != unique[key].get('answer_text', unique[key].get('answer')):
                raise ValueError(f'Conflicting duplicate Kaiyuan question: {key}')
        elif key not in heldout:
            unique[key] = row
    source_counts['duplicate_kaiyuan_questions'] = duplicate_count
    kaiyuan = [unique[key] for key in sorted(unique, key=lambda key: source_order(args.seed, key))]
    del unique
    agent_path = agent_root / 'native_turn_train.jsonl'
    agent_index = []
    agent_stats = Counter()
    ids = set()
    with agent_path.open('rb') as handle:
        while True:
            offset = handle.tell()
            line = handle.readline()
            if not line:
                break
            row = json.loads(line)
            if row['id'] in ids:
                raise ValueError('Duplicate agent ID')
            ids.add(row['id'])
            agent_index.append((row['id'], offset))
            agent_stats['rows'] += 1
            for turn in row['turns']:
                agent_stats['input_audio_turns'] += bool(turn.get('audio_in'))
                agent_stats['output_audio_turns'] += bool(turn.get('speech_out'))
                agent_stats['assistant_text_turns'] += turn['role'] == 'assistant' and bool(turn.get('text'))
                agent_stats['tool_calls'] += len(turn.get('tool_calls') or [])
    agent_index.sort(key=lambda item: source_order(args.seed, item[0]))
    source_counts['agent'] = dict(agent_stats)
    report = {'format': FORMAT, 'seed': args.seed, 'source_counts': source_counts,
        'tokenizer': args.tokenizer, 'max_seq_length': args.max_seq_length,
        'max_talker_tokens': args.max_talker_tokens, 'text_tokens_per_unit': 8,
        'speech_tokens_per_unit': 50, 'sources': {}, 'heldout_policy': 'exclude bundled diffusion/test questions',
        's3_status': 'not_extracted', 'timing': 'synthetic_sequential_not_observed_overlap'}

    def convert(job):
        kind, value = job
        sample_id = value[0] if kind == 'agent' else f"{value['_source_file']}:{value['_source_row']}"
        try:
            if kind == 'agent':
                with agent_path.open('rb') as handle:
                    handle.seek(value[1])
                    row = json.loads(handle.readline())
                sample = convert_agent(row, data_root, mapping, tokenizer)
            else:
                sample = convert_kaiyuan(value, kai_root, tokenizer, max_talker=args.max_talker_tokens)
            audit = serialized_audit(sample, tokenizer, args.max_seq_length)
            sample.meta['preparation_audit'] = audit
            return sample, audit, None
        except (InvalidSample, OSError) as error:
            return None, None, {'id': sample_id, 'reason': str(error), 'type': type(error).__name__}

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for kind, candidates, target, filename in [
            ('kaiyuan', kaiyuan, args.kaiyuan_count, 'kaiyuan_40k.jsonl'),
            ('agent', agent_index, args.agent_count, 'agent_30k.jsonl'),
        ]:
            accepted = 0
            rejected = Counter()
            maximum = 0
            total_tokens = 0
            partial = output / (filename + '.partial')
            with partial.open('w') as handle, (output / f'{kind}_rejected.jsonl').open('w') as rejects:
                iterator = iter(candidates)
                while accepted < target:
                    batch = list(itertools.islice(iterator, min(64, target - accepted)))
                    if not batch:
                        raise RuntimeError(f'Only {accepted} eligible {kind} samples, need {target}')
                    for sample, audit, error in pool.map(convert, ((kind, row) for row in batch)):
                        if error:
                            rejects.write(json.dumps(error, ensure_ascii=False) + '\n')
                            rejected[error['reason']] += 1
                            continue
                        handle.write(json.dumps(sample.to_dict(), ensure_ascii=False, separators=(',', ':')) + '\n')
                        accepted += 1
                        maximum = max(maximum, audit['tokens'])
                        total_tokens += audit['tokens']
                    if accepted % 1024 < 64:
                        print(json.dumps({'source': kind, 'accepted': accepted, 'target': target,
                            'rejected': sum(rejected.values()), 'max_tokens': maximum}), flush=True)
            partial.replace(output / filename)
            report['sources'][kind] = {'manifest': filename, 'rows': accepted, 'max_tokens': maximum,
                'mean_tokens': total_tokens / accepted, 'rejections': dict(rejected),
                'sha256': sha256(output / filename)}
    report['status'] = 'prepared_requires_s3_extraction_and_final_verify'
    write_json(output / 'PREPARED.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def readiness_contract(project):
    document = project.to_dict()
    data, talker = document['data'], document['talker']
    # Newly optional turn-training switches must not invalidate older Phase 1
    # readiness receipts when their behavior remains at the old default.
    if not data.get('truncate_in_model'):
        data.pop('truncate_in_model', None)
    if data.get('turn_boundary_protocol') == 'legacy_messages':
        data.pop('turn_boundary_protocol', None)
    if not data.get('mixed_fixed_rank'):
        for key in ('mixed_fixed_rank', 'mixed_rank_modes', 'mixed_loss_weights', 'mixed_turn_overrides'):
            data.pop(key, None)
    for key, default in [('loss_micro_batch_size', 0), ('checkpoint_loss', False),
                         ('truncate_in_model', False)]:
        if talker.get(key) == default:
            talker.pop(key, None)
    return {'model': project.model.model_name_or_path, 'data': data,
            'talker': talker, 'mode': project.train.mode,
            'audio_loss_weight': project.train.audio_loss_weight}


def check_readiness(project):
    path = project.launch.readiness_file
    if not path or not Path(path).is_file():
        raise RuntimeError('Training data verification is required; TRAINING_READY.json is missing')
    report = json.loads(Path(path).read_text())
    if report.get('status') != 'ready' or report.get('contract') != readiness_contract(project):
        raise RuntimeError('Training readiness report does not match the resolved configuration')
    for path, expected in report['manifest_sha256'].items():
        if sha256(path) != expected:
            raise RuntimeError(f'Training manifest changed since verification: {path}')
    if project.path.enable_t2s or project.train.audio_loss_weight > 0:
        from mcpmft.data.s3_target import require_complete_s3_cache
        require_complete_s3_cache(project.data.s3_cache_dir, manifest_paths=project.data.manifest_paths,
                                  release_root=project.data.release_root)
    return report


def verify(args):
    from mcpmft.data.collator import OmniCollator
    from mcpmft.data.s3_target import S3TokenCache, require_complete_s3_cache
    from mcpmft.train.main import validate_project_config

    config = ProjectConfig.from_dict(load_project_document(args.config))
    validate_project_config(config)
    if not config.launch.readiness_file:
        raise ValueError('launch.readiness_file is required')
    # A failed re-audit must never leave an older successful readiness marker active.
    Path(config.launch.readiness_file).unlink(missing_ok=True)
    prepared = json.loads((Path(config.data.release_root) / 'PREPARED.json').read_text())
    expected_contract = {
        'format': FORMAT, 'max_seq_length': config.data.max_seq_length,
        'max_talker_tokens': config.talker.max_talker_tokens,
        'text_tokens_per_unit': config.data.duplex_text_tokens_per_unit,
        'speech_tokens_per_unit': config.data.duplex_speech_tokens_per_unit,
    }
    if any(prepared.get(key) != value for key, value in expected_contract.items()):
        raise ValueError('Preparation and training token/timeline contracts differ; prepare again')
    for source, path, count in zip(('kaiyuan', 'agent'), config.data.manifest_paths,
                                  config.data.manifest_row_counts):
        receipt = prepared['sources'][source]
        if receipt['rows'] != count or receipt['sha256'] != sha256(path):
            raise ValueError(f'Prepared manifest changed: {path}')
    require_complete_s3_cache(config.data.s3_cache_dir, manifest_paths=config.data.manifest_paths,
                              release_root=config.data.release_root)
    tokenizer = load_tokenizer(config.model.model_name_or_path)
    collator = OmniCollator(tokenizer=tokenizer, paradigm='frontbrain',
        s3_cache=S3TokenCache(config.data.s3_cache_dir), strict_no_truncation=True,
        max_seq_length=config.data.max_seq_length, frontbrain_tool_protocol='none',
        frontbrain_use_sample_pinned_context=True, frontbrain_pinned_context_requires_marker=True,
        duplex_text_tokens_per_unit=config.data.duplex_text_tokens_per_unit,
        duplex_speech_tokens_per_unit=config.data.duplex_speech_tokens_per_unit)
    counts = []
    speech_targets = 0
    max_talker = 0
    cache_digest = hashlib.sha256()
    ids = set()
    for path in config.data.manifest_paths:
        count = 0
        for line in Path(path).open():
            sample = OmniSample.from_dict(json.loads(line))
            if sample.id in ids:
                raise ValueError(f'Duplicate sample: {sample.id}')
            ids.add(sample.id)
            for turn in sample.turns:
                for ref in (turn.audio_in, turn.speech_out):
                    if ref and not Path(ref.path).is_file():
                        raise FileNotFoundError(ref.path)
            item = collator._serialize(sample)
            if len(item.input_ids) > config.data.max_seq_length:
                raise ValueError(f'Thinker sequence overflows: {sample.id}')
            grouped = {}
            for segment in item.speech_segments:
                grouped.setdefault(segment.turn_group, []).append(segment)
            for segments in grouped.values():
                codes = [code for segment in segments for code in segment.s3_codes]
                if not codes or any(isinstance(code, bool) or not isinstance(code, int)
                                    or not 0 <= code < 6561 for code in codes):
                    raise ValueError(f'Invalid or empty S3 codes: {sample.id}')
                packed = sum(len(s.text_token_ids) + 1 + len(s.s3_codes) for s in segments)
                if packed > config.talker.max_talker_tokens:
                    raise ValueError(f'Talker sequence overflows: {sample.id}: {packed}')
                max_talker = max(max_talker, packed)
                cache_digest.update(json.dumps([sample.id, codes], separators=(',', ':')).encode())
                speech_targets += 1
            count += 1
            if count % 1000 == 0:
                print(json.dumps({'manifest': path, 'verified': count}), flush=True)
        counts.append(count)
    if counts != config.data.manifest_row_counts or counts != config.data.manifest_sample_counts:
        raise ValueError(f'Incorrect exact epoch sample counts: {counts}')
    if speech_targets != counts[0]:
        raise ValueError('Expected exactly one Kaiyuan speech target per Kaiyuan row')
    report = {'status': 'ready', 'contract': readiness_contract(config), 'rows': counts,
        'speech_targets': speech_targets, 'max_packed_talker_tokens': max_talker,
        's3_content_digest': cache_digest.hexdigest(),
        'manifest_sha256': {p: sha256(p) for p in config.data.manifest_paths},
        'checked_at': time.time()}
    write_json(config.launch.readiness_file, report)
    print(json.dumps({k: v for k, v in report.items() if k != 'contract'}, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prepare_cmd = commands.add_parser('prepare')
    prepare_cmd.add_argument('--data-root', default=str(DEFAULT_DATA))
    prepare_cmd.add_argument('--output', required=True)
    prepare_cmd.add_argument('--tokenizer', default=DEFAULT_TOKENIZER)
    prepare_cmd.add_argument('--gander-root', default='/cpfs_intern/users/user.lyz/checkpoint/Gander')
    prepare_cmd.add_argument('--kaiyuan-count', type=int, default=40000)
    prepare_cmd.add_argument('--agent-count', type=int, default=30000)
    prepare_cmd.add_argument('--seed', type=int, default=42)
    prepare_cmd.add_argument('--max-seq-length', type=int, default=32768)
    prepare_cmd.add_argument('--max-talker-tokens', type=int, default=4096)
    prepare_cmd.add_argument('--workers', type=int, default=8)
    verify_cmd = commands.add_parser('verify')
    verify_cmd.add_argument('--config', required=True, action='append')
    args = parser.parse_args(argv)
    if args.command == 'prepare':
        if min(args.kaiyuan_count, args.agent_count, args.workers) < 1:
            parser.error('counts and workers must be positive')
        prepare(args)
    else:
        verify(args)


if __name__ == '__main__':
    main()
