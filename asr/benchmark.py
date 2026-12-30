"""
Measures the RTF of every local ASR model on this machine (see benchmark.md).

Usage:
  python benchmark.py --check     # load each model and transcribe one clip
  python benchmark.py             # measure and write benchmark.json

Set OMNI_PYTHON to the interpreter that has omnilingual_asr installed.
"""

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from asr_eval_common import hardware_string, load_manifest
from result_io import write_json
from run_evals import MODELS

SCRIPT_DIR = Path(__file__).parent
OUTPUT = SCRIPT_DIR / "benchmark.json"
MANIFEST = SCRIPT_DIR / "benchmarks/fleurs_ca_test_400/manifest.json"
WARMUP = 3
CLIPS = 50


def local_models() -> list[str]:
    """Local models that already have published evaluation results."""
    return [
        m["args"][0]
        for m in MODELS
        if m.get("script", "hf-eval.py") == "hf-eval.py"
        and (SCRIPT_DIR / m["output"]).exists()
    ]


def measure(name: str, check: bool) -> None:
    import soundfile as sf
    import torch
    import torchaudio

    spec = importlib.util.spec_from_file_location("hf_eval", SCRIPT_DIR / "hf-eval.py")
    hf_eval = importlib.util.module_from_spec(spec)
    sys.modules["hf_eval"] = hf_eval
    spec.loader.exec_module(hf_eval)

    lang_key = "omni_lang" if name in hf_eval.OMNILINGUAL_MODELS else "whisper_lang"
    lang = hf_eval.LANGUAGE_CONFIG["ca"][lang_key]
    records = load_manifest(MANIFEST)["records"]
    records = records[:1] if check else records[: WARMUP + CLIPS]
    model = hf_eval.load_model(name, "cpu")

    times, durations = [], []
    for i, record in enumerate(records):
        audio, rate = sf.read(MANIFEST.parent / record["audio"], dtype="float32")
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        waveform = torch.tensor(audio)
        if rate != 16000:
            waveform = torchaudio.transforms.Resample(rate, 16000)(waveform)
        start = time.perf_counter()
        with torch.no_grad():
            text = model.transcribe(waveform, 16000, lang)
        elapsed = time.perf_counter() - start
        print(f"[{i + 1}/{len(records)}] {elapsed:.1f}s {text}", flush=True)
        if not str(text).strip():
            raise RuntimeError("empty transcription")
        if i >= WARMUP:
            times.append(elapsed)
            durations.append(len(audio) / rate)

    if check:
        return
    data = (
        json.loads(OUTPUT.read_text(encoding="utf-8"))
        if OUTPUT.exists()
        else {"runs": []}
    )
    data["runs"] = [r for r in data["runs"] if r["model"] != name]
    data["runs"].append(
        {
            "model": name,
            "device": "cpu",
            "hardware": hardware_string("cpu"),
            "n": len(times),
            "audio_seconds": round(sum(durations), 2),
            "inference_seconds": round(sum(times), 2),
            "rtf": round(sum(times) / sum(durations), 4),
            "rtf_first_20": round(sum(times[:20]) / sum(durations[:20]), 4),
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
    )
    write_json(OUTPUT, data)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", help="Default: all local models")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        measure(args.models[0], args.check)
        return 0

    done = set()
    if OUTPUT.exists() and not (args.overwrite or args.check):
        done = {r["model"] for r in json.loads(OUTPUT.read_text())["runs"]}
    failed = []
    for name in args.models or local_models():
        if name in done:
            continue
        python = sys.executable
        if name.startswith("omniASR_"):
            python = os.environ.get("OMNI_PYTHON", python)
        print(f"\n=== {name} {datetime.now():%H:%M:%S}", flush=True)
        cmd = [python, "-u", str(Path(__file__).resolve()), name, "--worker"]
        if args.check:
            cmd.append("--check")
        if subprocess.run(cmd, stdin=subprocess.DEVNULL).returncode:
            failed.append(name)
    print(f"\nFailed: {failed or 'none'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
