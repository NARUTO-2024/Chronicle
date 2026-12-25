"""Pinned turn policy. Native-token sampling and frozen-Talker synthesis.

No models, devices or sockets are touched until an explicit serve command.
Sampling uses full-softmax temperature sampling; PPO uses the same distribution.
"""
from __future__ import annotations

import argparse
import copy
import io
import json
import math
from pathlib import Path
import threading

from .contracts import canonical_hash, prefix_fingerprint
from .io import install_sft_path, read, sha256_file, write_new
from .render import benchmark_output_from_tokens, bind_sampled_action_ids, output_from_tokens, render_prefix


def sampling_boundary_contract():
    """Frozen single-turn boundary contract; RL exploration remains explicit."""
    source = (Path(__file__).resolve().parents[3] /
              'benchmark/CVPR-2027/scripts/gander_boundary1087_single_16ppu_20261107')
    tool_protocol = (Path(__file__).resolve().parents[3] /
                     'benchmark/CVPR-2027/Omni-Interaction-Agent/minicpm_ft/mcpmft/tool_protocol.py')
    sources = [source / name for name in ('runtime.py', 'protocol.py', 'worker.py')] + [tool_protocol]
    return {'protocol': 'benchmark_boundary1087_single_turn_v1',
            'source_sha256': {str(path): sha256_file(path) for path in sources},
            'normal_stop_token': '<|im_end|>', 'max_new_tokens': 2048,
            'max_seq_length': 40960, 'history_truncated': False,
            'require_full_generation_budget': True, 'partial_output_eligible': False,
            'external_role_boundary_truncation': False,
            'benchmark_decode': 'greedy', 'rl_decode': 'full_softmax_temperature_sampling'}


def talker_condition(tts, hidden, token_ids, positions, *, mode='sft_turn_v1'):
    """Use the exact checkpoint-2174 conditioning layout and hidden positions.

    The actual SFT loss packs text conditions followed by audio_bos, without
    text_eos. The original model's nonstreaming inference helper uses text_eos;
    keep that alternate layout explicit rather than silently mixing the two.
    """
    import torch
    import torch.nn.functional as F
    if tts.condition_type != 'hidden_text_merge':
        raise ValueError('This checkpoint requires hidden_text_merge Talker conditioning')
    if mode not in {'sft_turn_v1', 'native_nonstreaming'}:
        raise ValueError(f'Unknown Talker conditioning mode: {mode}')
    positions = torch.as_tensor(positions, device=hidden.device, dtype=torch.long)
    ids = torch.as_tensor(token_ids, device=hidden.device, dtype=torch.long)
    if not len(ids) or len(ids) != len(positions):
        raise ValueError('Talker text token IDs and hidden positions must align')
    semantic = tts.projector_semantic(hidden.index_select(0, positions))
    if tts.config.normalize_projected_hidden:
        semantic = F.normalize(semantic, dim=-1)
    text = tts.emb_text(ids) + semantic
    control_ids = [tts.audio_bos_token_id]
    if mode == 'native_nonstreaming':
        control_ids.insert(0, tts.config.text_eos_token_id)
    controls = tts.emb_text(torch.tensor(control_ids, device=hidden.device, dtype=torch.long))
    return torch.cat([text, controls], dim=0)[None]


def talker_generation_budget(tts, condition_length, requested=2048):
    maximum = int(tts.config.max_position_embeddings)
    # Generation's first code uses the last condition state, subsequent codes
    # occupy one additional position each. Conservative remaining-context cap.
    budget = min(int(requested), maximum - int(condition_length))
    if budget <= 0:
        raise ValueError(f'Talker condition exhausts its context: {condition_length}/{maximum}')
    return budget


def move(value, device):
    import torch
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {k: move(v, device) for k, v in value.items()}
    if isinstance(value, list):
        return [move(v, device) for v in value]
    return value


class TurnPolicy:
    def __init__(self, config, *, checkpoint, policy_version, device='cuda:0'):
        install_sft_path(config['sft_project'])
        import torch
        from mcpmft.args import ModelArguments
        from mcpmft.modeling.load import (load_composed_minicpmo_model,
                                         load_tokenizer_and_processor, load_partial_state_dict)
        from mcpmft.modeling.omni_forward import OmniTrainWrapper
        from .training import NativeTokenCollator, disable_policy_dropout
        self.config, self.policy_version = config, policy_version
        self.device = torch.device(device)
        self.sampling = copy.deepcopy(config['sampling'])
        top_p = self.sampling.get('top_p', 1.0)
        if not (0.0 < float(top_p) <= 1.0) or self.sampling.get('top_k', 0) != 0:
            raise ValueError('This rollout path supports temperature + top_p nucleus sampling only')
        if self.sampling.get('repetition_penalty', 1.0) != 1:
            raise ValueError('History-dependent probability penalties are not supported')
        temperature = self.sampling.get('temperature', 1.0)
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError('Policy temperature must be finite and positive')
        if type(self.sampling.get('max_new_tokens')) is not int or self.sampling['max_new_tokens'] <= 0:
            raise ValueError('max_new_tokens must be a positive integer')
        args = ModelArguments(**config['model'])
        self.generate_speech = config['speech']['delivery_mode'] == 'audio_asr'
        self.tokenizer, self.processor = load_tokenizer_and_processor(
            args, tokenizer_path=config['initial_checkpoint'])
        # Keep SFT-trained frozen weights even after a Thinker-only RL update.
        self.model = load_composed_minicpmo_model(
            args, config['initial_checkpoint'], tokenizer_size=len(self.tokenizer),
            init_token2wav=self.generate_speech).to(self.device).eval()
        if Path(checkpoint).resolve() != Path(config['initial_checkpoint']).resolve():
            receipt = read(Path(checkpoint) / 'rl_checkpoint.json')
            if Path(receipt['frozen_checkpoint']).resolve() != Path(config['initial_checkpoint']).resolve():
                raise ValueError('RL frozen SFT checkpoint differs from rollout configuration')
            missing, unexpected = load_partial_state_dict(self.model, checkpoint, strict=False)
            train_names = {n for n, _ in self.model.named_parameters()
                           if n.startswith(('llm.', 'audio_projection_layer.', 'audio_avg_pooler.'))}
            if unexpected or train_names.intersection(missing):
                raise ValueError('RL policy checkpoint misses Thinker parameters')
        self.model.config.stream_input = config.get('active_mode') == 'duplex'
        self.processor.tokenizer = self.tokenizer
        self.model.processor = self.processor
        disable_policy_dropout(self.model)
        self.model.requires_grad_(False)
        if self.generate_speech and not callable(getattr(self.model.tts, 'audio_tokenizer', None)):
            raise ValueError('Frozen Talker speech requires model.token2wav_dir and initialized Token2wav assets')
        self.wrapper = OmniTrainWrapper(self.model, tokenizer=self.tokenizer,
                                       audio_chunk_length=1, audio_loss_weight=0).eval()
        self.collator = NativeTokenCollator(self.tokenizer, self.processor,
            paradigm='frontbrain' if config.get('active_mode') == 'duplex' else 'turn')
        self.im_end = self.tokenizer.convert_tokens_to_ids('<|im_end|>')
        self.im_start = self.tokenizer.convert_tokens_to_ids('<|im_start|>')
        if (self.im_end is None or self.im_start is None or self.im_end < 0 or self.im_start < 0
                or self.im_end == self.im_start):
            raise ValueError('The checkpoint tokenizer must expose distinct native chat boundary tokens')

    def batch(self, prefix, tokens=()):
        n = len(tokens)
        row = {'id': 'rollout', 'prefix': prefix, 'token_ids': list(tokens),
               'old_logprobs': [0.0] * n, 'advantages': [0.0] * n, 'loss_mask': [False] * n}
        return move(self.collator([row]), self.device)

    def prefix(self, request):
        prefix, digest = render_prefix(request['sample'], self.tokenizer, context=request.get('context'))
        return {'prefix': prefix, 'prefix_hash': digest, 'policy_version': self.policy_version}

    def _generate(self, prefix, seed, limit):
        """Backend-only decoding; prefix and response contracts live in sample()."""
        import torch
        generator = torch.Generator(device=self.device).manual_seed(int(seed))
        tokens, logprobs = [], []
        stop_reason = 'max_new_tokens'
        with torch.inference_mode():
            batch = self.batch(prefix)
            embeds = self.wrapper._build_inputs_embeds(batch)
            output = self.model.llm(inputs_embeds=embeds, attention_mask=batch['attention_mask'],
                                    position_ids=batch['position_ids'],
                                    use_cache=True, return_dict=True, logits_to_keep=1)
            for _ in range(limit):
                logits = output.logits[0, -1].float() / self.sampling['temperature']
                probabilities = logits.softmax(-1)
                token = int(torch.multinomial(probabilities, 1, generator=generator).item())
                tokens.append(token)
                logprobs.append(float(logits.log_softmax(-1)[token].item()))
                cache = output.past_key_values
                if token == self.im_end:
                    stop_reason = 'assistant_end'
                    break
                if len(tokens) == limit:
                    break
                output = self.model.llm(input_ids=torch.tensor([[token]], device=self.device),
                                        past_key_values=cache, use_cache=True,
                                        position_ids=torch.tensor([[len(prefix['input_ids']) + len(tokens) - 1]], device=self.device),
                                        attention_mask=torch.ones((1, len(prefix['input_ids']) + len(tokens)),
                                                                  device=self.device, dtype=torch.long),
                                        return_dict=True, logits_to_keep=1)
        return tokens, logprobs, stop_reason

    def sample(self, request):
        if request['policy_version'] != self.policy_version:
            raise ValueError('Policy version changed inside a rollout batch')
        prefix = request['prefix']
        if prefix_fingerprint(prefix, verify_media=True) != request['prefix_hash']:
            raise ValueError('Prefix hash does not reproduce the original input')
        if canonical_hash(request.get('sampling', self.sampling)) != canonical_hash(self.sampling):
            raise ValueError('Candidate sampling configuration differs from pinned behavior policy')
        # Match the published boundary-1087 single-turn runner: reserve the
        # complete generation allowance, never truncate retained history or
        # silently shorten a response to the remaining context space.
        limit = self.sampling['max_new_tokens']
        if len(prefix['input_ids']) + limit > self.config['max_seq_length']:
            return {'status': 'context_exhausted', 'policy_version': self.policy_version,
                    'prefix_hash': request['prefix_hash'], 'candidate_id': request['candidate_id'],
                    'decision_id': request['decision_id'], 'index': request['index'],
                    'stop_reason': 'insufficient_full_generation_budget',
                    'prefix_tokens': len(prefix['input_ids']), 'required_generation_tokens': limit,
                    'max_seq_length': self.config['max_seq_length'], 'token_ids': [], 'old_logprobs': [],
                    'generation_complete': False, 'delivered': False}
        tokens, logprobs, stop_reason = self._generate(prefix, request['seed'], limit)
        if not tokens:
            raise ValueError('Policy sampled no frontbrain action tokens')
        if stop_reason != 'assistant_end':
            # Return raw evidence so the controller can persist the failed
            # attempt before retrying. Partial calls/replies are never delivered
            # or judged as a successfully completed response.
            return {'status': 'incomplete_generation', 'candidate_id': request['candidate_id'],
                    'index': request['index'], 'decision_id': request['decision_id'],
                    'seed': request['seed'], 'prefix_hash': request['prefix_hash'],
                    'policy_version': self.policy_version, 'sampling': copy.deepcopy(self.sampling),
                    'sampling_config_hash': canonical_hash(self.sampling), 'token_ids': tokens,
                    'old_logprobs': logprobs, 'stop_reason': stop_reason,
                    'generation_complete': False, 'ended_with_im_end': False, 'delivered': False}
        native_output, spans = output_from_tokens(tokens, self.tokenizer)
        # Stable IDs are identities only, never inserted into sampled tool tokens.
        bind_sampled_action_ids(request['candidate_id'], native_output, spans)
        raw_text = self.tokenizer.decode(tokens, skip_special_tokens=False)
        if raw_text.endswith('<|im_end|>'):
            raw_text = raw_text[:-len('<|im_end|>')]
        return {'status': 'ok', 'candidate_id': request['candidate_id'], 'index': request['index'],
                'decision_id': request['decision_id'], 'seed': request['seed'],
                'prefix_hash': request['prefix_hash'], 'policy_version': self.policy_version,
                'sampling': copy.deepcopy(self.sampling),
                'sampling_config_hash': canonical_hash(self.sampling), 'token_ids': tokens,
                'old_logprobs': logprobs, 'spans': spans, 'output': native_output,
                'raw_text': raw_text,
                'benchmark_output': benchmark_output_from_tokens(tokens, self.tokenizer),
                'stop_reason': stop_reason, 'generation_complete': True,
                'ended_with_im_end': True, 'delivered': False}

    def teacher_edit(self, request):
        if not self.config.get('predicate_sibling') or request['policy_version']!=self.policy_version:
            raise ValueError('Teacher edit requires the active frozen predicate policy')
        from .predicate_episode import encode_teacher_edit
        return encode_teacher_edit(self.tokenizer, request['decision'], request['edit'])

    def speak(self, request):
        """Generate actual public audio with the frozen SFT Talker, using policy states."""
        if not self.generate_speech:
            raise ValueError('Talker is disabled: this RL run delivers model text directly')
        import torch
        import soundfile as sf
        import numpy as np
        candidate, prefix = request['candidate'], request['prefix']
        if candidate['policy_version'] != self.policy_version:
            raise ValueError('Speech must use the same policy hidden states as the sampled answer')
        if prefix_fingerprint(prefix, verify_media=True) != candidate['prefix_hash']:
            raise ValueError('Speech prefix mismatch')
        output_dir = Path(request['output_dir']).resolve()
        allowed = Path(self.config['run_root']).resolve()
        if not output_dir.is_relative_to(allowed):
            raise ValueError('Speech output must remain in this RL run directory')
        part_index = int(request['part_index'])
        if not 0 <= part_index < len(candidate['output']):
            raise ValueError('Public output part index is outside the candidate')
        part = candidate['output'][part_index]
        if part.get('type') != 'message':
            raise ValueError('Only a public output message can be synthesized')
        identifier = candidate['candidate_id']
        if not identifier or Path(identifier).name != identifier or identifier in {'.', '..'}:
            raise ValueError('Candidate identity must be a safe filename component')
        path = output_dir / (identifier + '-p' + str(part_index) + '.wav')
        if path.exists():
            cached_audio, cached_rate = sf.read(path)
            if not len(cached_audio) or not np.isfinite(cached_audio).all():
                raise ValueError(f'Existing public audio is incomplete; preserving it for inspection: {path}')
            return {'path': str(path), 'sha256': sha256_file(path), 'sample_rate': cached_rate, 'cached': True}
        tokens = candidate['token_ids']
        if not 0 <= part['start'] < part['end'] <= len(tokens):
            raise ValueError('Public speech token interval is outside the sampled answer')
        if len(prefix['input_ids']) + len(tokens) > self.config['max_seq_length']:
            raise ValueError('Speech replay exceeds the sampled Thinker context limit')
        # Assistant text and tool calls are separate regions in the native IDs.
        positions = [i for i in range(part['start'], part['end'])
                     if tokens[i] not in self.tokenizer.all_special_ids]
        if not positions:
            return {'status': 'no_public_speech'}
        with torch.inference_mode():
            batch = self.batch(prefix, tokens)
            embeds = self.wrapper._build_inputs_embeds(batch)
            hidden = self.model.llm.model(inputs_embeds=embeds, attention_mask=batch['attention_mask'],
                                          position_ids=batch['position_ids'], output_hidden_states=False,
                                          use_cache=False, return_dict=True).last_hidden_state[0]
            locations = [len(prefix['input_ids']) + i for i in positions]
            ids = [tokens[i] for i in positions]
            detached = getattr(self, 'gander_talker', None)
            if detached is not None:
                from .gander_talker import receipt_seed
                speech_seed = receipt_seed(candidate, part_index)
                audio, rate = detached.waveform(ids, hidden[locations], speech_seed)
                conditioning_mode = 'gander_detached_unit8'
                talker_checkpoint = str(detached.checkpoint)
                audio_budget = None
            else:
                talker_checkpoint = self.config['initial_checkpoint']
                tts = self.model.tts
                conditioning_mode = self.config['speech'].get('talker_conditioning', 'sft_turn_v1')
                condition = talker_condition(tts, hidden, ids, locations, mode=conditioning_mode)
                audio_budget = talker_generation_budget(tts, condition.shape[1],
                                                        self.config['speech'].get('max_audio_tokens', 2048))
                native_module = __import__(type(self.model).__module__, fromlist=['TTSSamplingParams'])
                # Freeze randomness for this public part independently of concurrent
                # candidate generation and prior requests handled by this worker.
                speech_seed = int(canonical_hash([candidate['seed'], part_index, 'talker'])[:16], 16) % (2**63 - 1)
                devices = [self.device.index or 0] if self.device.type == 'cuda' else []
                with torch.random.fork_rng(devices=devices):
                    torch.manual_seed(speech_seed)
                    result = tts.generate(inputs_embeds=condition,
                                         sampling_params=native_module.TTSSamplingParams(),
                                         max_new_token=audio_budget, min_new_token=min(50, audio_budget - 1),
                                         show_tqdm=False,
                                         eos_token=torch.tensor([tts.config.num_audio_tokens - 1], device=self.device))
                codes = result.new_ids.squeeze(-1).squeeze(0).tolist()
                wav_bytes = tts.audio_tokenizer(codes, self.config['speech']['reference_audio'])
                audio, rate = sf.read(io.BytesIO(wav_bytes))
            if not len(audio) or not np.isfinite(audio).all():
                raise ValueError('Talker returned empty or non-finite public audio')
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as stream:
            sf.write(stream, audio, rate, format='WAV', subtype='PCM_16')
        return {'path': str(path), 'sha256': sha256_file(path), 'sample_rate': rate,
                'talker_conditioning': conditioning_mode, 'speech_seed': speech_seed,
                'audio_token_budget': audio_budget,
                'talker_checkpoint': talker_checkpoint}


def serve(config, *, checkpoint, policy_version, host, port, device):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    policy = TurnPolicy(config, checkpoint=checkpoint, policy_version=policy_version, device=device)
    lock = threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            data = json.dumps({'status': 'ready', 'policy_version': policy_version}).encode()
            self.send_response(200); self.send_header('Content-Length', str(len(data)))
            self.end_headers(); self.wfile.write(data)

        def do_POST(self):
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 64 * 1024 * 1024:
                    raise ValueError('Invalid request size')
                value = json.loads(self.rfile.read(length))
                if self.path not in {'/prefix', '/sample', '/speak', '/teacher_edit'}:
                    raise ValueError('Unknown policy operation')
                with lock:
                    result = getattr(policy, self.path[1:])(value)
                data, status = json.dumps(result, ensure_ascii=False, allow_nan=False).encode(), 200
            except Exception as error:
                data, status = json.dumps({'error_type': type(error).__name__, 'error': str(error)}).encode(), 400
            self.send_response(status); self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data))); self.end_headers(); self.wfile.write(data)
    ThreadingHTTPServer((host, port), Handler).serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint')
    parser.add_argument('--policy-version', required=True)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=18960)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args(); config = read(args.config)
    serve(config, checkpoint=args.checkpoint or config['initial_checkpoint'],
          policy_version=args.policy_version, host=args.host, port=args.port, device=args.device)


if __name__ == '__main__':
    main()
