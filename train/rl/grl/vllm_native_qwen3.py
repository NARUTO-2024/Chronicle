"""Inference-only Qwen3 weight adapter; imported lazily inside vLLM workers."""
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM

from .vllm_native_plugin import map_llm_weights


class GanderRLQwen3ForCausalLM(Qwen3ForCausalLM):
    def load_weights(self, weights):
        return super().load_weights(map_llm_weights(weights))
