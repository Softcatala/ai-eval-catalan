# Plan: separate ASR speed benchmark (RTF)

## Problem

RTF is saved inside each evaluation JSON, so it comes from whatever machine ran
the evaluation (Tesla T4 or Ryzen AI MAX+ PRO 395). The values are not fully
comparable, yet they drive the "accuracy and speed" recommendation.

## Goal

Follow the LLM approach (`llm/benchmark.py` -> `llm/benchmark.json`):

- `hf-eval.py` measures quality (WER, CER).
- `benchmark.py` measures speed (RTF) for all local models on one machine.

## Design

**`asr/benchmark.py`**

- Reuses `load_model()` from `hf-eval.py`.
- Uses a fixed sample: 3 warmup clips, then the next 50 clips of FLEURS in
  manifest order.
- RTF = total inference time / total audio duration. This differs from the
  current mean of per-clip ratios.
- Runs one model at a time, each in its own process, on an idle machine.
- Skips models already in the output unless `--overwrite` is given.
- Writes after each model, so an interrupted run keeps its results.

**`asr/benchmark.json`**

```json
{
  "runs": [
    {
      "model": "whisper-small",
      "device": "cpu",
      "hardware": "AMD RYZEN AI MAX+ PRO 395 w/ Radeon 8060S",
      "n": 50,
      "audio_seconds": 0.0,
      "inference_seconds": 0.0,
      "rtf": 0.0,
      "timestamp": "..."
    }
  ]
}
```

**`asr/summarize_results.py`** takes RTF only from `benchmark.json`. A model with
no run there shows no RTF. No fallback to the old values, to avoid mixing
machines.

## Device

Start on **CPU**: it works with the current PyTorch install and all models fit in
RAM. The Radeon 8060S would need a ROCm build of PyTorch; if we switch later,
re-measure every model.

`Gemma4Wrapper` uses `device_map="auto"` and ignores `--device`. It must respect
the requested device before GPU results can be trusted.

## Steps

1. Add `benchmark.py`.
2. Trial with `whisper-small` and `bloodbare/gemma-4-12B-it-ca`; compare 20 and
   50 clips to check that the sample is large enough, and estimate the total time.
3. Run all local models and commit `benchmark.json`.
4. Update `summarize_results.py` and its tests.
5. Check how the "accuracy and speed" recommendation changes.
6. Document the command in `docs/asr.md`.

## Known gaps

- `omnilingual_asr` is not installed in `asr/.venv`, so the omniASR models cannot
  be measured until it is.
- CPU RTF will be much higher than T4 RTF. The website should state the hardware.
- Models load with different precisions on CPU (for example Whisper in float32,
  Gemma 4 in its stored type). RTF reflects each model as we run it.

## Out of scope

WER and CER results, cloud models, and PR #67.
