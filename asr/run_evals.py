"""
Orchestrator script: runs hf-eval.py for each ASR model, skipping those
whose output JSON already exists.

Usage:
  python run_evals.py
  python run_evals.py --device cuda
  python run_evals.py --device cuda --jobs 2
  python run_evals.py --overwrite
"""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, Queue

SCRIPT_DIR = Path(__file__).parent

MODELS = [
    {
        "label": "whisper-tiny",
        "vendor": "OpenAI",
        "args": ["whisper-tiny"],
        "output": "evals/whisper_tiny.json",
    },
    {
        "label": "whisper-base",
        "vendor": "OpenAI",
        "args": ["whisper-base"],
        "output": "evals/whisper_base.json",
    },
    {
        "label": "whisper-small",
        "vendor": "OpenAI",
        "args": ["whisper-small"],
        "output": "evals/whisper_small.json",
    },
    {
        "label": "whisper-medium",
        "vendor": "OpenAI",
        "args": ["whisper-medium"],
        "output": "evals/whisper_medium.json",
    },
    {
        "label": "whisper-large-v3",
        "vendor": "OpenAI",
        "args": ["whisper-large-v3"],
        "output": "evals/whisper_large_v3.json",
    },
    {
        "label": "whisper-large-v3-turbo",
        "vendor": "OpenAI",
        "args": ["whisper-large-v3-turbo"],
        "output": "evals/whisper_large_v3_turbo.json",
    },
    {
        "label": "whisper-large-v3-ca",
        "vendor": "BSC",
        "args": ["projecte-aina/whisper-large-v3-ca-3catparla"],
        "output": "evals/whisper_large_v3_ca.json",
    },
    {
        "label": "duhow/whisper-large-v3-turbo-cat",
        "args": ["duhow/whisper-large-v3-turbo-cat"],
        "output": "evals/duhow_whisper_large_v3_turbo_cat.json",
    },
    {
        "label": "LzByte/cohere-transcribe-2.0-ca-v2",
        "args": ["LzByte/cohere-transcribe-2.0-ca-v2"],
        "output": "evals/lzbyte_cohere_transcribe_2_0_ca_v2.json",
    },
    {
        "label": "projecte-aina/stt_ca-es_conformer_transducer_large",
        "vendor": "BSC",
        "args": ["projecte-aina/stt_ca-es_conformer_transducer_large"],
        "output": "evals/projecte_aina_stt_ca_es_conformer_transducer_large.json",
    },
    {
        "label": "softcatala/tinyasr-ca",
        "vendor": "Softcatalà",
        "args": ["softcatala/tinyasr-ca"],
        "output": "evals/softcatala_tinyasr_ca.json",
        "cpu_only": True,
    },
    {
        "label": "omniASR_CTC_300M",
        "vendor": "Meta",
        "args": ["omniASR_CTC_300M"],
        "output": "evals/omni_ctc_300m.json",
    },
    {
        "label": "omniASR_CTC_1B",
        "vendor": "Meta",
        "args": ["omniASR_CTC_1B"],
        "output": "evals/omni_ctc_1b.json",
    },
    {
        "label": "omniASR_CTC_3B",
        "vendor": "Meta",
        "args": ["omniASR_CTC_3B"],
        "output": "evals/omni_ctc_3b.json",
    },
    {
        "label": "omniASR_CTC_7B",
        "vendor": "Meta",
        "args": ["omniASR_CTC_7B"],
        "output": "evals/omni_ctc_7b.json",
    },
    {
        "label": "omniASR_LLM_300M",
        "vendor": "Meta",
        "args": ["omniASR_LLM_300M"],
        "output": "evals/omni_llm_300m.json",
    },
    {
        "label": "omniASR_LLM_1B",
        "vendor": "Meta",
        "args": ["omniASR_LLM_1B"],
        "output": "evals/omni_llm_1b.json",
    },
    {
        "label": "omniASR_LLM_3B",
        "vendor": "Meta",
        "args": ["omniASR_LLM_3B"],
        "output": "evals/omni_llm_3b.json",
    },
    {
        "label": "omniASR_LLM_7B",
        "vendor": "Meta",
        "args": ["omniASR_LLM_7B"],
        "output": "evals/omni_llm_7b.json",
    },
    {
        "label": "gemma-4-E4B",
        "vendor": "Google",
        "args": ["gemma-4-E4B"],
        "output": "evals/gemma4_e4b.json",
    },
    {
        "label": "gemma-4-E2B",
        "vendor": "Google",
        "args": ["gemma-4-E2B"],
        "output": "evals/gemma4_e2b.json",
    },
    {
        "label": "bloodbare/gemma-4-12B-it-ca",
        "vendor": "bloodbare",
        "args": ["bloodbare/gemma-4-12B-it-ca"],
        "output": "evals/bloodbare_gemma_4_12b_it_ca.json",
    },
    {
        "label": "gpt-transcribe",
        "vendor": "OpenAI",
        "script": "cloud-eval.py",
        "args": ["gpt-transcribe"],
        "output": "evals/gpt_transcribe.json",
        "needs_openai_api_key": True,
    },
    {
        "label": "gemini-3.8-flash",
        "vendor": "Google",
        "script": "cloud-eval.py",
        "args": ["gemini-3.8-flash"],
        "output": "evals/gemini_3_8_flash_asr.json",
        "needs_google_api_key": True,
    },
    {
        "label": "gemini-3.1-pro-preview",
        "vendor": "Google",
        "script": "cloud-eval.py",
        "args": ["gemini-3.1-pro-preview"],
        "output": "evals/gemini_3_pro_preview_asr.json",
        "needs_google_api_key": True,
    },
    {
        "label": "gemini-4-carbon",
        "vendor": "Google",
        "script": "cloud-eval.py",
        "args": ["gemini-4-carbon"],
        "output": "evals/gemini_4_carbon_asr.json",
        "needs_google_api_key": True,
    },
]


VENDORS = {m["args"][0]: m["vendor"] for m in MODELS if "vendor" in m}


def with_vendor(model_id):
    vendor = VENDORS.get(model_id)
    display_name = model_id.rsplit("/", 1)[-1]
    return f"{vendor} {display_name}" if vendor else display_name


def run_model(model, device, benchmark, gpu_id=None):
    output_path = SCRIPT_DIR / model["output"]
    script = model.get("script", "hf-eval.py")
    cmd = [sys.executable, "-u", script, *model["args"], "--benchmark", benchmark]
    env = os.environ.copy()

    if script == "hf-eval.py":
        cmd += ["--device", "cpu" if model.get("cpu_only") else device]
        if gpu_id is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    cmd += ["--output", model["output"]]
    location = f" on GPU {gpu_id}" if gpu_id is not None else ""
    print(f"\n[RUN]{location} {model['label']}: {' '.join(cmd)}\n{'=' * 60}")
    result = subprocess.run(cmd, cwd=SCRIPT_DIR, stdin=subprocess.DEVNULL, env=env)

    if result.returncode != 0:
        print(f"[ERROR] {model['label']} exited with code {result.returncode}")
        return

    print(f"[DONE] {model['label']} -> {output_path}")
    subprocess.run(
        [sys.executable, "-m", "asr.summarize_results"],
        cwd=SCRIPT_DIR.parent,
        stdin=subprocess.DEVNULL,
    )


def main():
    parser = argparse.ArgumentParser(description="Run ASR evals for all models")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument(
        "--benchmark",
        choices=["all", "fleurs", "openslr69"],
        default="all",
        help="Benchmark to run (default: all)",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=2,
        help="Maximum concurrent local evaluations (default: 2)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-run models whose result files already exist",
    )
    args = parser.parse_args()

    if args.jobs < 1:
        parser.error("--jobs must be at least 1")
    openai_api_key = os.environ.get("OPENAI_API_KEY")
    gemini_api_key = os.environ.get("GEMINI_API_KEY")
    local_models = []
    cloud_models = []

    required_benchmarks = {
        "all": {"fleurs_ca", "openslr69_ca"},
        "fleurs": {"fleurs_ca"},
        "openslr69": {"openslr69_ca"},
    }[args.benchmark]

    for model in MODELS:
        output_path = SCRIPT_DIR / model["output"]

        if output_path.exists() and not args.overwrite:
            try:
                completed = set(
                    json.loads(output_path.read_text()).get("benchmarks", {})
                )
            except (OSError, json.JSONDecodeError):
                completed = set()
            if required_benchmarks <= completed:
                print(f"[SKIP] {model['label']} — requested benchmarks already exist")
                continue

        if model.get("needs_openai_api_key") and not openai_api_key:
            print(
                f"[SKIP] {model['label']} — OPENAI_API_KEY env var required but not set"
            )
            continue

        if model.get("needs_google_api_key") and not gemini_api_key:
            print(
                f"[SKIP] {model['label']} — GEMINI_API_KEY env var required but not set"
            )
            continue

        if model.get("script", "hf-eval.py") == "cloud-eval.py":
            cloud_models.append(model)
        else:
            local_models.append(model)

    if args.device == "cuda":
        import torch

        gpu_count = torch.cuda.device_count()
        if not gpu_count:
            parser.error("--device cuda requested but no CUDA GPUs are available")
        local_workers = min(args.jobs, gpu_count)
        gpu_ids = range(local_workers)
    else:
        local_workers = args.jobs
        gpu_ids = [None] * local_workers

    local_queue = Queue()
    for model in local_models:
        local_queue.put(model)

    def run_local_queue(gpu_id):
        while True:
            try:
                model = local_queue.get_nowait()
            except Empty:
                return
            run_model(model, args.device, args.benchmark, gpu_id)

    def run_cloud_queue():
        for model in cloud_models:
            run_model(model, args.device, args.benchmark)

    with ThreadPoolExecutor(max_workers=local_workers + bool(cloud_models)) as executor:
        futures = [executor.submit(run_local_queue, gpu_id) for gpu_id in gpu_ids]
        if cloud_models:
            futures.append(executor.submit(run_cloud_queue))
        for future in futures:
            future.result()


if __name__ == "__main__":
    main()
