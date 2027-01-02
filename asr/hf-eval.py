#!/usr/bin/env python3
"""
WER Evaluation Script for a single ASR model.
Evaluates Word Error Rate on FLEURS and OpenSLR-69 Catalan datasets.
Writes results to a JSON file with the same structure as llm/model.py.

Usage:
    python hf-eval.py whisper-small --output evals/whisper_small.json
    python hf-eval.py omniASR_CTC_300M --device cuda --output evals/omni_ctc_300m.json
    python hf-eval.py --list-models
"""

import argparse
import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Protocol

import numpy as np
import soundfile as sf
import torch
import torchaudio
from jiwer import wer, cer
from asr_eval_common import (
    hardware_string,
    load_manifest,
    normalize_text,
    punctuation_casing_shares,
)
from result_io import write_json
from tqdm import tqdm


@dataclass
class EvalResult:
    language: str
    num_samples: int
    num_errors: int
    wer: float
    cer: float
    total_time: float
    avg_rtf: float  # Real-Time Factor (processing_time / audio_duration)
    punctuation_casing: dict[str, float]


DEFAULT_MANIFEST = Path(__file__).parent / "benchmarks/fleurs_ca_test_400/manifest.json"
OPENSLR69_MANIFEST = (
    Path(__file__).parent / "benchmarks/openslr69_ca_eval_400/manifest.json"
)
BENCHMARKS = {
    "fleurs": ("fleurs_ca", DEFAULT_MANIFEST),
    "openslr69": ("openslr69_ca", OPENSLR69_MANIFEST),
}


# Language configuration: FLEURS locale -> model lang codes
LANGUAGE_CONFIG = {
    "ca": {
        "name": "Catalan",
        "omni_lang": "cat_Latn",
        "whisper_lang": "catalan",
        "fleurs_locale": "ca_es",
    },
}

# Model configurations
OMNILINGUAL_MODELS = [
    "omniASR_CTC_300M",
    "omniASR_CTC_1B",
    "omniASR_CTC_3B",
    "omniASR_CTC_7B",
    "omniASR_LLM_300M",
    "omniASR_LLM_1B",
    "omniASR_LLM_3B",
    "omniASR_LLM_7B",
]

WHISPER_MODELS = [
    "whisper-tiny",
    "whisper-base",
    "whisper-small",
    "whisper-medium",
    "whisper-large",
    "whisper-large-v3",
    "whisper-large-v3-turbo",
    "projecte-aina/whisper-large-v3-ca-3catparla",
    "duhow/whisper-large-v3-turbo-cat",
]

GEMMA_MODELS = [
    "gemma-4-E4B",
    "gemma-4-E2B",
    "bloodbare/gemma-4-12B-it-ca",
]

COHERE_MODELS = [
    "LzByte/cohere-transcribe-2.0-ca-v2",
]

NEMO_MODELS = [
    "projecte-aina/stt_ca-es_conformer_transducer_large",
]

TINYASR_MODELS = [
    "softcatala/tinyasr-ca",
]

ALL_MODELS = (
    OMNILINGUAL_MODELS
    + WHISPER_MODELS
    + GEMMA_MODELS
    + COHERE_MODELS
    + NEMO_MODELS
    + TINYASR_MODELS
)


class ASRModel(Protocol):
    def transcribe(
        self, waveform: torch.Tensor, sample_rate: int, lang: str
    ) -> str: ...


class OmnilangualASRWrapper:
    def __init__(self, model_name: str, device: str):
        from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline

        self.pipeline = ASRInferencePipeline(model_card=model_name, device=device)
        self.model_name = model_name

    def transcribe(self, waveform: torch.Tensor, sample_rate: int, lang: str) -> str:
        audio_data = [{"waveform": waveform, "sample_rate": sample_rate}]
        result = self.pipeline.transcribe(audio_data, lang=[lang], batch_size=1)
        return result[0] if result else ""


class WhisperWrapper:
    def __init__(self, model_name: str, device: str):
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

        if "/" not in model_name:
            model_id = f"openai/{model_name}"
        else:
            model_id = model_name

        self.device = device
        torch_dtype = torch.float16 if device == "cuda" else torch.float32

        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_id,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            use_safetensors=True,
        )
        model.to(device)

        processor = AutoProcessor.from_pretrained(model_id)

        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=model,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
            torch_dtype=torch_dtype,
            device=device,
        )
        self.model_name = model_name

    def transcribe(self, waveform: torch.Tensor, sample_rate: int, lang: str) -> str:
        audio = waveform.numpy()
        result = self.pipe(
            {"array": audio, "sampling_rate": sample_rate},
            generate_kwargs={"language": lang},
        )
        return result["text"] if result else ""


class CohereTranscribeWrapper:
    def __init__(self, model_name: str, device: str):
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        torch_dtype = torch.float16 if device == "cuda" else torch.float32
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = (
            AutoModelForSpeechSeq2Seq.from_pretrained(model_name, dtype=torch_dtype)
            .to(device)
            .eval()
        )

    def transcribe(self, waveform: torch.Tensor, sample_rate: int, lang: str) -> str:
        # The model detects the language automatically.
        inputs = self.processor.apply_transcription_request(
            waveform.numpy(),
            sampling_rate=sample_rate,
            language=None,
            transcript_mode="clean",
        )
        inputs = inputs.to(self.model.device, dtype=self.model.dtype)
        with torch.no_grad():
            outputs = self.model.generate(**inputs, max_new_tokens=448)
        return self.processor.decode(
            outputs,
            skip_special_tokens=True,
            audio_chunk_index=inputs["audio_chunk_index"],
        )[0]


class NemoWrapper:
    def __init__(self, model_name: str, device: str):
        from nemo.collections.asr.models import ASRModel as NemoASRModel

        self.model = NemoASRModel.from_pretrained(model_name).to(device).eval()

    def transcribe(self, waveform: torch.Tensor, sample_rate: int, lang: str) -> str:
        import os
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            sf.write(tmp_path, waveform.numpy(), sample_rate)
            result = self.model.transcribe([tmp_path], verbose=False)
            if isinstance(result, tuple):
                result = result[0]
            text = result[0]
            return text.text if hasattr(text, "text") else text
        finally:
            os.unlink(tmp_path)


class TinyASRWrapper:
    def __init__(self, model_name: str, device: str):
        from huggingface_hub import hf_hub_download
        from tinyasr import Model

        if device != "cpu":
            raise ValueError("TinyASR only runs on CPU")
        pack = hf_hub_download(model_name, "models/ca.tzf.gz")
        self.model = Model(pack, threads=torch.get_num_threads())

    def transcribe(self, waveform: torch.Tensor, sample_rate: int, lang: str) -> str:
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
            sf.write(tmp.name, waveform.numpy(), sample_rate)
            return self.model.transcribe(tmp.name, language="ca").text


class Gemma4Wrapper:
    MAX_AUDIO_DURATION = 30.0

    def __init__(self, model_name: str, device: str):
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        model_id = model_name if "/" in model_name else f"google/{model_name}-it"
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForMultimodalLM.from_pretrained(
            model_id,
            dtype="auto",
            device_map="auto",
        )
        self.model_name = model_name

    def transcribe(self, waveform: torch.Tensor, sample_rate: int, lang: str) -> str:
        import os
        import tempfile

        import soundfile as sf

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            sf.write(tmp_path, waveform.numpy(), sample_rate)

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "audio", "audio": tmp_path},
                        {
                            "type": "text",
                            "text": (
                                f"Transcribe the following {lang} speech segment verbatim into {lang}. "
                                "Do not translate. Do not paraphrase. Do not add any commentary.\n"
                                "Formatting rules:\n"
                                "* Output only the transcription, nothing else, with no newlines.\n"
                                "* Do not add punctuation unless it was clearly spoken.\n"
                                "* Write numbers as digits (e.g. 3 not three, 1.7 not one point seven)."
                            ),
                        },
                    ],
                }
            ]

            inputs = self.processor.apply_chat_template(
                messages,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                add_generation_prompt=True,
            ).to(self.model.device)
            input_len = inputs["input_ids"].shape[-1]

            outputs = self.model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=False,
                temperature=1.0,
                repetition_penalty=1.0,
            )
            response = self.processor.decode(
                outputs[0][input_len:], skip_special_tokens=False
            )
            parsed = self.processor.parse_response(
                response, prefix=inputs["input_ids"][0][:input_len]
            )
            if isinstance(parsed, dict):
                return parsed.get("content", str(parsed))
            return parsed
        finally:
            os.unlink(tmp_path)


def load_model(model_name: str, device: str) -> ASRModel:
    if model_name in OMNILINGUAL_MODELS:
        print(f"Loading Omnilingual ASR model: {model_name}")
        return OmnilangualASRWrapper(model_name, device)
    elif model_name in WHISPER_MODELS:
        print(f"Loading Whisper model: {model_name}")
        return WhisperWrapper(model_name, device)
    elif model_name in GEMMA_MODELS:
        print(f"Loading Gemma 4 model: {model_name}")
        return Gemma4Wrapper(model_name, device)
    elif model_name in COHERE_MODELS:
        print(f"Loading Cohere Transcribe model: {model_name}")
        return CohereTranscribeWrapper(model_name, device)
    elif model_name in NEMO_MODELS:
        print(f"Loading NeMo model: {model_name}")
        return NemoWrapper(model_name, device)
    elif model_name in TINYASR_MODELS:
        print(f"Loading TinyASR model: {model_name}")
        return TinyASRWrapper(model_name, device)
    else:
        raise ValueError(f"Unknown model: {model_name}. Available: {ALL_MODELS}")


def evaluate_language(
    model: ASRModel,
    model_name: str,
    manifest_path: Path,
    warmup: int = 3,
) -> EvalResult:
    manifest = load_manifest(manifest_path)
    lang_config = LANGUAGE_CONFIG["ca"]

    if model_name in OMNILINGUAL_MODELS:
        model_lang = lang_config["omni_lang"]
    else:
        model_lang = lang_config["whisper_lang"]

    print(f"\n{'=' * 60}")
    print(
        f"Evaluating {lang_config['name']} (ca) on "
        f"{manifest.get('benchmark', {}).get('label', 'custom benchmark')}"
    )
    print(f"Model: {model_name} | Lang code: {model_lang}")
    print(f"Manifest: {manifest_path} ({manifest['sha256'][:12]})")
    print(f"{'=' * 60}")

    print(f"Evaluating {len(manifest['records'])} local samples...")

    references = []
    hypotheses = []
    raw_hypotheses = []
    rtfs = []
    skipped = 0
    processed = 0
    start_time = time.time()

    with torch.no_grad():
        for record in tqdm(
            manifest["records"], desc=f"Processing {lang_config['name']}"
        ):
            try:
                audio_path = manifest_path.parent / record["audio"]
                audio_array, sample_rate = sf.read(audio_path, dtype="float32")
                if audio_array.ndim == 2:
                    audio_array = audio_array.mean(axis=1)
                duration = len(audio_array) / sample_rate
                waveform = torch.tensor(audio_array, dtype=torch.float32)

                if sample_rate != 16000:
                    resampler = torchaudio.transforms.Resample(sample_rate, 16000)
                    waveform = resampler(waveform.unsqueeze(0)).squeeze(0)
                    sample_rate = 16000

                if (
                    torch.cuda.is_available()
                    and getattr(model, "device", None) == "cuda"
                ):
                    torch.cuda.synchronize()
                inference_start = time.perf_counter()
                hypothesis = model.transcribe(waveform, sample_rate, model_lang)
                if (
                    torch.cuda.is_available()
                    and getattr(model, "device", None) == "cuda"
                ):
                    torch.cuda.synchronize()
                inference_end = time.perf_counter()

                if processed >= warmup:
                    rtf = (inference_end - inference_start) / duration
                    rtfs.append(rtf)

                raw_hypotheses.append(hypothesis)
                ref_normalized = normalize_text(record["reference"])
                hyp_normalized = normalize_text(hypothesis)

                if ref_normalized:
                    references.append(ref_normalized)
                    hypotheses.append(hyp_normalized)

                processed += 1

                del waveform, audio_array

                if processed % 50 == 0 and torch.cuda.is_available():
                    torch.cuda.empty_cache()

            except Exception as e:
                print(f"\nError processing sample: {e}")
                skipped += 1
                continue

    total_time = time.time() - start_time

    if references:
        word_error_rate = wer(references, hypotheses)
        char_error_rate = cer(references, hypotheses)
    else:
        word_error_rate = 1.0
        char_error_rate = 1.0

    avg_rtf = float(np.mean(rtfs)) if rtfs else 0.0

    result = EvalResult(
        language=lang_config["name"],
        num_samples=len(references),
        num_errors=skipped,
        wer=word_error_rate,
        cer=char_error_rate,
        total_time=total_time,
        avg_rtf=avg_rtf,
        punctuation_casing=punctuation_casing_shares(raw_hypotheses),
    )

    print(f"\nResults for {lang_config['name']}:")
    print(f"  Samples: {result.num_samples} (skipped: {skipped})")
    print(f"  WER: {result.wer:.2%} | CER: {result.cer:.2%}")
    print(
        f"  RTF: {result.avg_rtf:.3f} ({1 / result.avg_rtf:.1f}x real-time)"
        if result.avg_rtf > 0
        else "  RTF: N/A"
    )

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a single ASR model on Catalan benchmarks and write a JSON results file"
    )
    parser.add_argument(
        "model",
        type=str,
        help=f"Model to evaluate. Options: {', '.join(ALL_MODELS)}",
        nargs="?",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
        help="Device to run inference on (default: cpu)",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Custom local manifest (cannot be combined with --benchmark)",
    )
    parser.add_argument(
        "--benchmark",
        choices=["all", *BENCHMARKS],
        default="all",
        help="Benchmark to run (default: all)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON file path (default: evals/<model>.json)",
    )
    parser.add_argument("--params-b", type=float)
    parser.add_argument("--memory-gb", type=float)
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List all available models and exit",
    )

    args = parser.parse_args()

    if args.list_models:
        print("Available models:")
        print("\nOmnilingual ASR:")
        for m in OMNILINGUAL_MODELS:
            print(f"  - {m}")
        print("\nWhisper:")
        for m in WHISPER_MODELS:
            print(f"  - {m}")
        print("\nGemma 4 (audio, max 30s):")
        for m in GEMMA_MODELS:
            print(f"  - {m}")
        print("\nCohere Transcribe:")
        for m in COHERE_MODELS:
            print(f"  - {m}")
        print("\nNeMo:")
        for m in NEMO_MODELS:
            print(f"  - {m}")
        print("\nTinyASR (CPU):")
        for m in TINYASR_MODELS:
            print(f"  - {m}")
        return

    if not args.model:
        parser.error("model argument is required (use --list-models to see options)")

    if args.model not in ALL_MODELS:
        parser.error(
            f"Unknown model '{args.model}'. Use --list-models to see available options."
        )

    if args.manifest and args.benchmark != "all":
        parser.error("--manifest cannot be combined with --benchmark")
    if args.manifest:
        manifests = [(None, args.manifest)]
    elif args.benchmark == "all":
        manifests = list(BENCHMARKS.values())
    else:
        manifests = [BENCHMARKS[args.benchmark]]
    for _, manifest_path in manifests:
        if not manifest_path.exists():
            parser.error(
                f"Missing manifest: {manifest_path}. Prepare that benchmark first."
            )

    output_path = Path(args.output) if args.output else None

    t_start = time.time()
    model = load_model(args.model, args.device)

    benchmark_results = {}
    for benchmark_key, manifest_path in manifests:
        result = evaluate_language(
            model=model,
            model_name=args.model,
            manifest_path=manifest_path,
        )
        if benchmark_key is None:
            benchmark_key = (
                load_manifest(manifest_path).get("benchmark", {}).get("key", "custom")
            )
        benchmark_results[benchmark_key] = {
            "wer": round(result.wer, 4),
            "cer": round(result.cer, 4),
            "n": result.num_samples + result.num_errors,
            **(result.punctuation_casing if benchmark_key == "fleurs_ca" else {}),
            **({"num_errors": result.num_errors} if result.num_errors else {}),
        }

    elapsed = time.time() - t_start
    elapsed_str = time.strftime("%H:%M:%S", time.gmtime(elapsed))

    results = {
        "model": args.model,
        "params_b": args.params_b,
        "memory_gb": args.memory_gb,
        "hardware": hardware_string(args.device),
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "benchmarks": benchmark_results,
    }

    if output_path:
        if output_path.exists():
            previous = json.loads(output_path.read_text(encoding="utf-8"))
            previous.update(
                {key: value for key, value in results.items() if key != "benchmarks"}
            )
            previous.setdefault("benchmarks", {}).update(benchmark_results)
            results = previous
        write_json(output_path, results)
        print(f"\nResults saved to: {output_path}")

    print(f"\n{'=' * 60}")
    print("  SUMMARY")
    print(f"{'=' * 60}")
    print(f"  Model      : {args.model}")
    for benchmark_key, metric in benchmark_results.items():
        print(f"  {benchmark_key} WER : {metric['wer']:.2%}")
        print(f"  {benchmark_key} CER : {metric['cer']:.2%}")
        print(f"  {benchmark_key} N   : {metric['n']}")
    print(f"  Total time : {elapsed_str}")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
