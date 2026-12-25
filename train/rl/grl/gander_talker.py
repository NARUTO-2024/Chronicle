"""The released detached Gander Talker running on the policy replica's GPU."""
from copy import deepcopy
import importlib
import json
from pathlib import Path
import threading

from .contracts import canonical_hash


COLOCATED_COSYVOICE = 'gander_talker_and_cosyvoice_per_policy_gpu'


def uses_gander_talker(speech):
    return speech.get('placement') in {
        'gander_talker_per_policy_gpu_external_user_cosyvoice', COLOCATED_COSYVOICE}


class GanderTalker:
    def __init__(self, thinker, checkpoint, reference, device):
        import torch
        from mcpmft.infer.detached_talker import DetachedTalkerConfig, DetachedTalkerRuntime
        from mcpmft.modeling.load import load_prefixed_submodule_state_dict
        from stepaudio2 import Token2wav

        self.checkpoint = Path(checkpoint).resolve()
        spec = json.loads((self.checkpoint / 'talker_config.json').read_text())
        if not spec.get('weights_are_complete') or spec['weights_prefix'] != 'tts.':
            raise ValueError('The released materialized Gander Talker is required')
        unit = spec['unit_contract']
        self.unit = int(unit['text_tokens_per_speak_unit'])
        self.rate = int(unit['speech_sample_rate_hz'])
        self.speech_tokens = int(unit['speech_tokens_per_speak_unit'])
        module = importlib.import_module(type(thinker).__module__)
        cfg = deepcopy(thinker.config.tts_config)
        cfg.attn_implementation = 'eager'
        dtype = next(thinker.parameters()).dtype
        with torch.cuda.device(device):
            tts = module.MiniCPMTTS(config=cfg, audio_tokenizer=None).to(device=device, dtype=dtype)
            self.tensor_count = load_prefixed_submodule_state_dict(tts, self.checkpoint, prefix='tts.', strict=True)
            tts.eval().requires_grad_(False)
            tts.config.audio_tokenizer_type = 's3tokenizer_step_audio'
            tts.audio_tokenizer = Token2wav(str(self.checkpoint/'assets/token2wav'), float16=False, n_timesteps=10)
            # Each text unit also consumes one audio BOS in the Talker KV context.
            self.units_per_context = cfg.max_position_embeddings // (self.unit + 1 + self.speech_tokens)
            if self.units_per_context < 1:
                raise ValueError('A full released speech unit must fit in the Talker context')
            self.runtime = DetachedTalkerRuntime(tts=tts, model_module=module, device=str(device),
                prompt_wav_path=str(reference), config=DetachedTalkerConfig(
                    speech_tokens_per_unit=self.speech_tokens, final_speech_tokens_max=self.speech_tokens,
                    emit_speech_tokens=cfg.s3_stream_chunk_size, sample_rate=self.rate))
        self.lock = threading.Lock()

    def waveform(self, ids, hidden, seed):
        import numpy as np
        import torch
        from mcpmft.infer.detached_talker import SpeechSynthesisRequest
        chunks = []
        cancel = threading.Event()
        with self.lock, torch.random.fork_rng(devices=[hidden.device]):
            torch.manual_seed(seed)
            self.runtime.reset()
            try:
                for start in range(0, len(ids), self.unit):
                    end = min(start + self.unit, len(ids))
                    # Flush the tail of a public message, or a full native Talker context.
                    # The next unit can then continue with the same speaker and fresh KV state.
                    final = end == len(ids) or (start//self.unit + 1) % self.units_per_context == 0
                    req = SpeechSynthesisRequest(generation_id=0, unit_id=start//self.unit, current_time=None,
                        token_ids=tuple(ids[start:end]), hidden_states=hidden[start:end], end_of_turn=final)
                    self.runtime.synthesize(req, cancel, lambda chunk: chunks.append(chunk.waveform.copy()))
            finally:
                self.runtime.reset()
        if not chunks:
            raise RuntimeError('Empty Gander Talker response')
        return np.concatenate(chunks).reshape(-1), self.rate


def receipt_seed(candidate, part_index):
    return int(canonical_hash([candidate['seed'], part_index, 'talker'])[:16], 16) % (2**63 - 1)
