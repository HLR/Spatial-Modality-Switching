"""Per-model configuration for the StepGame switching runner.

The five original ``run_switchstep_<model>.py`` drivers differed only in these
fields (model name, vLLM endpoint, token caps, output dir, default thresholds).
They now collapse into one table; pick a row with ``--model``.

vLLM endpoint / model id / temperature / token caps can all be overridden with
the same environment variables the original drivers honoured
(``VLLM_BASE_URL``, ``VLLM_MODEL``, ``VLLM_TEMPERATURE``,
``VLLM_MAX_TOKENS_THINK``, ``VLLM_MAX_TOKENS_NOTHINK``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from common.llm import VLLMConfig


@dataclass
class ModelConfig:
    key: str
    display_name: str
    vllm_model: str
    base_url: str = "http://localhost:8016/v1"
    temperature: float = 0.7
    max_tokens_think: int = 6000
    max_tokens_nothink: int = 1200
    gpt_model: str = "gpt-5-mini"
    # Operating point: if None, thresholds are selected on validation at run time.
    default_thresholds: Optional[Tuple[float, float]] = None
    uses_gpt_reasoner: bool = False  # True for the gpt51 self-reasoning variant
    supports_thinking: bool = True    # False for Llama-3.1 (no thinking mode)

    def vllm_config(self) -> VLLMConfig:
        return VLLMConfig(
            base_url=os.environ.get("VLLM_BASE_URL", self.base_url),
            model=os.environ.get("VLLM_MODEL", self.vllm_model),
            temperature=float(os.environ.get("VLLM_TEMPERATURE", str(self.temperature))),
            max_tokens_think=int(os.environ.get("VLLM_MAX_TOKENS_THINK", str(self.max_tokens_think))),
            max_tokens_nothink=int(os.environ.get("VLLM_MAX_TOKENS_NOTHINK", str(self.max_tokens_nothink))),
            supports_thinking=self.supports_thinking,
        )


# Registry. default_thresholds match the paper's smaller-model settings; the
# main models (qwen32b, llama70b) select thresholds on validation.
MODELS: Dict[str, ModelConfig] = {
    "qwen8b": ModelConfig(
        key="qwen8b", display_name="Qwen3-8B-FP8", vllm_model="Qwen/Qwen3-8B-FP8",
        default_thresholds=(0.85, 0.45),
    ),
    "qwen14b": ModelConfig(
        key="qwen14b", display_name="Qwen3-14B-FP8", vllm_model="Qwen/Qwen3-14B-FP8",
        default_thresholds=(0.85, 0.45),
    ),
    "qwen32b": ModelConfig(
        key="qwen32b", display_name="Qwen3-32B-FP8", vllm_model="Qwen/Qwen3-32B-FP8",
        default_thresholds=None,
    ),
    "llama8b": ModelConfig(
        key="llama8b", display_name="Llama-3.1-8B-Instruct",
        vllm_model="meta-llama/Llama-3.1-8B-Instruct",
        max_tokens_think=1200, max_tokens_nothink=1200,
        default_thresholds=(0.75, 0.30), supports_thinking=False,
    ),
    "llama70b": ModelConfig(
        key="llama70b", display_name="Llama-3.1-70B-Instruct",
        vllm_model="meta-llama/Llama-3.1-70B-Instruct",
        max_tokens_think=1200, max_tokens_nothink=1200,
        default_thresholds=(0.75, 0.38), supports_thinking=False,
    ),
    "gpt51": ModelConfig(
        key="gpt51", display_name="GPT-5.1", vllm_model="gpt-5.1",
        gpt_model="gpt-5-mini", default_thresholds=None, uses_gpt_reasoner=True,
    ),
}


def get_model(key: str) -> ModelConfig:
    if key not in MODELS:
        raise SystemExit(f"unknown --model {key!r}; choose one of: {', '.join(MODELS)}")
    return MODELS[key]
