"""Full real trajectories: all frontbrain actions supervised; no data truncation.

prepare is CPU-only and independent of pending TTS. s3 and verify run after audio
completion. None of these commands trains a model or removes source artifacts.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import time
import wave

from mcpmft.args import ProjectConfig, load_project_document
from mcpmft.data.sample import AudioRef, OmniSample
from mcpmft.data.serialize_turn import serialize_turn_sample
from mcpmft.data.turn_prefix_limits import complete_speech_before_limit
from mcpmft.phase1_data import compose_gander_base, load_tokenizer, readiness_contract, sha256, write_json

WORK = Path('/cpfs_intern/users/user.lyz')
SOURCE_ROOT = WORK/'Omni-Interaction-Agent/gander_training_30k/sft_multiturn_20261104'
SOURCE = SOURCE_ROOT/'episodes.pending_audio.jsonl'
AUDIO = SOURCE_ROOT.parent/'audio'
REPO = WORK/'benchmark/CVPR-2027/Omni-Interaction-Agent'
OUTPUT = REPO/'train/gander_multiturn_turn_20261106'
GANDER = WORK/'checkpoint/Gander'
S3_MODEL = GANDER/'talker/assets/token2wav/speech_tokenizer_v2_25hz.onnx'
SCHEMA = 'gander_turn_all_frontbrain_outputs_v2'


def rows(path):
    with Path(path).open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def convert_episode(source):
    result = copy.deepcopy(source)
    counts = Counter()
    interval = -1
    kind = None
    actions = 0
    for turn in result['turns']:
        meta = turn.setdefault('meta', {})
        role = turn['role']
        if role == 'system':
            meta['supervise'] = False
            continue
        if role in {'user', 'tool'}:
            interval += 1
            kind = 'user' if role == 'user' else 'backend'
            if role == 'user' and (not turn.get('audio_in') or turn.get('text')):
                raise ValueError('User input must be audio without a leaked transcript')
            counts[kind+'_inputs'] += 1
            meta['supervise'] = False
            meta['input_subtype'] = ('user_speech' if role == 'user' else
                                     'tool_receipt' if meta.get('synchronous_receipt') else 'backend_result')
        elif role == 'assistant':
            if interval < 0:
                raise ValueError('Frontbrain action precedes the first input')
            if meta.get('supervise') is False:
                counts['restored_previously_masked_actions'] += 1
            meta['supervise'] = True
            meta['frontend_action_index'] = actions
            actions += 1
            if turn.get('text'):
                if not turn.get('speech_out'):
                    raise ValueError('Public frontbrain reply is missing its TTS reference')
                counts[kind+'_speech'] += 1
                meta['target_kind'] = 'spoken_reply'
            if turn.get('tool_calls'):
                if turn.get('speech_out'):
                    raise ValueError('Tool-call text must not be synthesized as speech')
                counts[kind+'_tool_calls'] += len(turn['tool_calls'])
                meta['target_kind'] = 'tool_call'
            if not turn.get('text') and not turn.get('tool_calls'):
                raise ValueError('Empty frontbrain action')
        else:
            raise ValueError(f'Unexpected frontend-visible role: {role}')
        meta.update(input_group=interval, input_kind=kind)
    result['meta'].update(schema_version=SCHEMA, paradigm='turn', input_groups=interval+1,
                          previous_target_counts=result['meta'].get('target_counts'),
                          target_counts=dict(counts), frontend_actions=actions,
                          supervision='Every recorded frontbrain speech reply and tool call after any input; inputs masked',
                          length_policy='complete source and loader; right truncate only inside training forward',
                          complete_history=True)
    return result


def prepare(source=SOURCE, output=OUTPUT):
    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    marker = output/'PREPARED.json'
    source_hash = sha256(source)
    if marker.exists():
        previous = json.loads(marker.read_text())
        if previous['source_sha256'] != source_hash or previous['schema'] != SCHEMA:
            raise ValueError('Existing preparation differs; use a new output directory')
        if sha256(output/'episodes.all_outputs.jsonl') != previous['manifest_sha256']:
            raise ValueError('Prepared manifest changed')
        return previous
    base = output/'gander_joint_base'
    if not base.exists():
        compose_gander_base(GANDER, base)
    composition = json.loads((base/'composition.json').read_text())
    if composition['thinker'] != str(GANDER/'thinker') or composition['talker'] != str(GANDER/'talker/model.safetensors'):
        raise ValueError('Base must be the original materialized Gander release')
    counts = Counter()
    ids, refs = set(), {}
    destination = output/'episodes.all_outputs.jsonl'
    with destination.open('x') as stream:
        for row in rows(source):
            if row['id'] in ids:
                raise ValueError('Duplicate logical trajectory')
            ids.add(row['id'])
            record = convert_episode(row)
            # Visible content and order are immutable; only supervision metadata changes.
            for before, after in zip(row['turns'], record['turns']):
                assert {k:v for k,v in before.items() if k != 'meta'} == {k:v for k,v in after.items() if k != 'meta'}
            stream.write(json.dumps(record, ensure_ascii=False, separators=(',', ':'))+'\n')
            counts.update(record['meta']['target_counts'])
            for turn in record['turns']:
                if turn.get('speech_out'):
                    ref = AudioRef(**turn['speech_out'])
                    refs[ref.id()] = turn['speech_out']
    with (output/'speech_targets.jsonl').open('x') as stream:
        for identity in sorted(refs):
            stream.write(json.dumps({'audio_ref_id':identity, 'audio_ref':refs[identity]})+'\n')
    if len(ids) < 15000:
        raise ValueError('Fewer than the required 15,000 complete trajectories')
    report = dict(schema=SCHEMA, source=str(source), source_sha256=source_hash,
                  manifest_sha256=sha256(destination), speech_targets_sha256=sha256(output/'speech_targets.jsonl'),
                  logical_episodes=len(ids), unique_speech_targets=len(refs), counts=dict(counts),
                  base=composition, prepared_at=time.time(), training_ready=False,
                  truncation='none in preparation or loader; model forward only')
    write_json(marker, report)
    return report


def audio_status(output=OUTPUT):
    """Use the existing full-signal validation ledger; never resynthesize audio."""
    validated = {r['utterance_id']:r for r in rows(AUDIO/'validated_audio.jsonl') if r.get('valid')}
    required = set()
    for row in rows(Path(output)/'episodes.all_outputs.jsonl'):
        for turn in row['turns']:
            for key in ('audio_in', 'speech_out'):
                if turn.get(key):
                    required.add(Path(turn[key]['path']).stem)
    missing = sorted(required - validated.keys())
    return {'required':len(required), 'validated':len(required)-len(missing),
            'missing':len(missing), 'missing_examples':missing[:20], 'complete':not missing}


def extract_s3(args):
    import numpy as np
    import torch
    from mcpmft.data.s3_target import S3TokenCache, S3TokenizerExtractor

    output = Path(args.output)
    torch.set_num_threads(2)
    cache = S3TokenCache(output/'s3_cache')
    extractor = S3TokenizerExtractor(str(S3_MODEL), device=args.device)
    counts = Counter()
    pending = []

    def flush():
        if not pending:
            return
        values = extractor.extract_many(pending, audio_workers=2)
        for ref, codes in zip(pending, values):
            if not codes or any(not 0 <= c < 6561 for c in codes):
                raise ValueError(f'Invalid S3 target: {ref.id()}')
            path = cache.path_for(ref)
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(f'{path.name}.partial.{os.getpid()}')
            with temporary.open('wb') as stream:
                np.save(stream, np.asarray(codes, dtype=np.int16), allow_pickle=False)
            os.replace(temporary, path)
            counts['extracted'] += 1
        pending.clear()

    for row in rows(output/'speech_targets.jsonl'):
        bucket = int(hashlib.sha256(row['audio_ref_id'].encode()).hexdigest(),16) % args.shards
        if bucket != args.shard:
            continue
        ref = AudioRef(**row['audio_ref'])
        counts['assigned'] += 1
        if cache.contains(ref):
            counts['cached'] += 1
            continue
        pending.append(ref)
        if len(pending) >= args.batch_size:
            flush()
            if counts['extracted'] % 128 < args.batch_size:
                print(json.dumps(dict(shard=args.shard, **counts)), flush=True)
    flush()
    report = dict(status='complete', shard=args.shard, shards=args.shards, counts=dict(counts),
                  source_sha256=sha256(output/'speech_targets.jsonl'), model=str(S3_MODEL), time=time.time())
    write_json(output/f'S3_SHARD_{args.shard:02d}.json', report)
    return report


def verify(config_paths, *, limit=0, require_s3=True):
    from mcpmft.data.s3_target import S3TokenCache, manifest_identities
    from mcpmft.train.main import validate_project_config

    config = ProjectConfig.from_dict(load_project_document(config_paths))
    validate_project_config(config)
    output = Path(config.data.release_root)
    prepared = json.loads((output/'PREPARED.json').read_text())
    manifest = Path(config.data.manifest_paths[0])
    if sha256(manifest) != prepared['manifest_sha256']:
        raise ValueError('Manifest changed since preparation')
    if not limit:
        status = audio_status(output)
        if not status['complete']:
            raise RuntimeError(f'Audio validation incomplete: {status}')
    tokenizer = load_tokenizer(config.model.processor_name_or_path)
    cache = S3TokenCache(config.data.s3_cache_dir)
    validated = {r['utterance_id']:r for r in rows(AUDIO/'validated_audio.jsonl') if r.get('valid')}
    checked, counts = {}, Counter()
    for record in rows(manifest):
        needed = [t[k]['path'] for t in record['turns'] for k in ('audio_in','speech_out') if t.get(k)]
        if limit and any(Path(p).stem not in validated for p in needed):
            continue
        sample = OmniSample.from_dict(record)
        for turn in sample.turns:
            for ref in (turn.audio_in, turn.speech_out):
                if ref is None:
                    continue
                if ref.path not in checked:
                    receipt = validated[Path(ref.path).stem]
                    stat = Path(ref.path).stat()
                    if stat.st_size != receipt['bytes'] or stat.st_mtime_ns != receipt['mtime_ns']:
                        raise ValueError(f'Audio changed after validation: {ref.path}')
                    with wave.open(ref.path) as wav:
                        if (wav.getnchannels(),wav.getsampwidth(),wav.getframerate(),wav.getnframes()) != (1,2,24000,receipt['frames']):
                            raise ValueError(f'Audio header differs from validation: {ref.path}')
                    checked[ref.path] = math.ceil(receipt['frames']*16000/24000)
                # Ephemeral geometry for auditing only. Stored records stay unchanged.
                ref.meta = {'num_samples':checked[ref.path]}
        item = serialize_turn_sample(sample, tokenizer, max_seq_length=10**12)
        counts['episodes'] += 1
        counts['input_tokens'] += len(item.input_ids)
        counts['max_input_tokens'] = max(counts['max_input_tokens'],len(item.input_ids))
        counts['over_thinker_limit'] += len(item.input_ids)>config.data.max_seq_length
        counts['text_labels_total'] += sum(v != -100 for v in item.labels)
        counts['text_labels_within_forward_limit'] += sum(v != -100 for v in item.labels[:config.data.max_seq_length])
        retained = complete_speech_before_limit([s.__dict__ for s in item.speech_segments], config.data.max_seq_length)
        counts['speech_targets_total'] += len(item.speech_segments)
        counts['speech_targets_within_thinker_limit'] += len(retained)
        for segment in retained:
            codes = cache.get_by_id(segment['audio_ref_id'])
            if codes is None:
                if require_s3:
                    raise ValueError(f"S3 target missing: {segment['audio_ref_id']}")
                continue
            if not codes or any(not 0 <= c < 6561 for c in codes):
                raise ValueError('Invalid S3 target codes')
            packed = len(segment['text_token_ids']) + 1 + len(codes)
            counts['over_talker_limit'] += packed>config.talker.max_talker_tokens
        if counts['episodes'] % 1000 == 0:
            print(json.dumps(dict(counts)), flush=True)
        if limit and counts['episodes']>=limit:
            break
    if not counts['episodes']:
        raise RuntimeError('No audio-complete trajectory available for verification')
    report = dict(schema=SCHEMA, counts=dict(counts), audited_at=time.time(),
                  limited=bool(limit), s3_required=require_s3, source_records_unchanged=True)
    if not limit and require_s3:
        if [counts['episodes']] != config.data.manifest_row_counts or counts['episodes'] != prepared['logical_episodes']:
            raise ValueError('Logical episode count differs from training configuration')
        # Audit every original speech target, including targets beyond the forward limit.
        for row in rows(output/'speech_targets.jsonl'):
            codes = cache.get_by_id(row['audio_ref_id'])
            if not codes or any(not 0 <= c < 6561 for c in codes):
                raise ValueError(f"Incomplete S3 cache: {row['audio_ref_id']}")
        write_json(output/'s3_cache/READY.json', {'status':'ready',
                   'schema_version':'mcpmft_s3_cache_v1',
                   'manifests':manifest_identities(config.data.manifest_paths,config.data.release_root),
                   'source_sha256':prepared['speech_targets_sha256']})
        report.update(status='ready', contract=readiness_contract(config),
                      manifest_sha256={str(manifest):prepared['manifest_sha256']},
                      rows=[counts['episodes']])
        write_json(config.launch.readiness_file, report)
    else:
        write_json(output/'CPU_SAMPLE_AUDIT.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare'); p.add_argument('--source',default=str(SOURCE)); p.add_argument('--output',default=str(OUTPUT))
    p = sub.add_parser('s3'); p.add_argument('--output',default=str(OUTPUT))
    p.add_argument('--shards',type=int,default=16); p.add_argument('--shard',type=int,required=True)
    p.add_argument('--device',default='cuda'); p.add_argument('--batch-size',type=int,default=8)
    p = sub.add_parser('verify'); p.add_argument('--config',action='append',required=True)
    p.add_argument('--limit',type=int,default=0); p.add_argument('--allow-missing-s3',action='store_true')
    args = parser.parse_args()
    if args.command == 'prepare': result = prepare(args.source,args.output)
    elif args.command == 's3':
        if args.shards<1 or not 0<=args.shard<args.shards or args.batch_size<1: parser.error('Invalid S3 shard/batch')
        result=extract_s3(args)
    else: result=verify(args.config,limit=args.limit,require_s3=not args.allow_missing_s3)
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)


if __name__ == '__main__':
    main()
