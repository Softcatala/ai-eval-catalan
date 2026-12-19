"""Shared inference parameters and small provider-specific conversions."""

from collections.abc import Callable
from pathlib import Path
import time
from typing import TypeVar

import yaml


T = TypeVar("T")

INFERENCE_CONFIG = yaml.safe_load(
    Path(__file__).with_name("inference.yaml").read_text(encoding="utf-8")
)


def call_with_retries(
    operation: Callable[[], T],
    description: str,
    retries: int = 3,
    delay_seconds: float = 2.0,
) -> T:
    """Run an inference request, retry failures, then re-raise the final error."""
    for attempt in range(retries + 1):
        try:
            return operation()
        except Exception as e:
            if attempt >= retries:
                print(
                    f"[error] {description} failed after {attempt + 1} attempts: {e}",
                    flush=True,
                )
                raise
            print(
                f"[warn] {description} failed "
                f"(attempt {attempt + 1}/{retries + 1}), retrying: {e}",
                flush=True,
            )
            time.sleep(delay_seconds)

    raise RuntimeError("unreachable retry state")


def inference_params(max_tokens=None, provider="llama", model_name=""):
    params = {**INFERENCE_CONFIG}
    if max_tokens is not None:
        params["max_tokens"] = max_tokens

    model_name = model_name.lower()
    if provider == "llama":
        # Request-level control so benchmark behavior does not depend on the
        # llama-server/server.sh launch configuration.
        params["reasoning_effort"] = "none"
        params["chat_template_kwargs"] = {"enable_thinking": False}
        if "muse-glimmer" in model_name:
            params["chat_template_kwargs"]["reasoning_strength"] = "low"
            # Muse emits its final answer only after an internal reasoning
            # segment.  Treating its control tokens as client-side stops cuts
            # the response off between reasoning and final content.  Keep
            # enough headroom for that segment and let llama.cpp parse the
            # model's native stop tokens itself.
            params["max_tokens"] = max(params["max_tokens"], 256)
        elif "nemochonk" in model_name:
            # Its chat template only accepts low/high/max (no "none"), so use
            # the lowest effort and leave room for the reasoning segment.
            params["reasoning_effort"] = "low"
            params["max_tokens"] = max(params["max_tokens"], 1024)
    elif provider == "gemini":
        if "gemini-3" in model_name:
            if params["reasoning_effort"] == "none":
                params["reasoning_effort"] = "low"
            params["max_tokens"] = max(params["max_tokens"], 1024)
        elif not model_name.startswith("gemini-"):
            params.pop("reasoning_effort")
    elif provider == "openai":
        if model_name.startswith(("gpt-5.", "gpt-6-")):
            params.pop("temperature")
            params["max_tokens"] = max(params["max_tokens"], 1024)
            if model_name.startswith("gpt-6-"):
                params["reasoning_effort"] = "low"
        else:
            params.pop("reasoning_effort")
    elif provider in ("openrouter", "hf"):
        params.pop("reasoning_effort")

    return params


def chat_completion_params(max_tokens=None, provider="llama", model_name=""):
    params = inference_params(max_tokens, provider, model_name)
    if provider != "llama":
        params["max_completion_tokens"] = params.pop("max_tokens")
    return params


def lm_eval_params(max_tokens, provider, model_name):
    params = inference_params(max_tokens, provider, model_name)
    if provider == "hf":
        params["max_gen_toks"] = params.pop("max_tokens")
    return params
