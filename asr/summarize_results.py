"""
Reads all ASR result JSONs and generates a summary table.

Usage:
  python summarize_results.py
  python summarize_results.py --results-dir evals
  python summarize_results.py --json-out asrs.json --table-out asrs_table.html
"""

import argparse
import json
from pathlib import Path

from jinja2 import Environment

from asr.result_io import load_rtfs
from asr.run_evals import VENDORS, with_vendor
from eval_common.model_urls import repo_url

SCRIPT_DIR = Path(__file__).parent


COLUMN_LABELS = {
    "model": "Model",
    "params_b": "Paràmetres (B)",
    "memory_gb": "Memòria (GB)",
    "weighted_wer": "WER combinat (%)",
    "wer": "WER Fleurs (%)",
    "cer": "CER Fleurs (%)",
    "openslr_wer": "WER OpenSLR (%)",
    "openslr_cer": "CER OpenSLR (%)",
    "speed": "Velocitat (× temps real)",
    "punctuation_casing": "Puntuació i majúscules",
}

METRICS = ["weighted_wer", "wer", "cer", "openslr_wer", "openslr_cer", "speed"]


def punctuation_casing_label(fleurs: dict) -> str | None:
    """Label from the shares the evaluators save for FLEURS."""
    if "punctuated" not in fleurs:
        return None
    capitals, punctuation = (fleurs[k] >= 0.8 for k in ("capitalized", "punctuated"))
    if capitals and punctuation:
        return "Sí"
    if capitals:
        return "Només majúscules"
    return "Només puntuació" if punctuation else "No"


def load_results(results_dir: Path) -> list[dict]:
    rows = []
    rtfs = load_rtfs(SCRIPT_DIR / "benchmark.json")
    for path in sorted(results_dir.glob("*.json")):
        try:
            with open(path) as f:
                data = json.load(f)
            fleurs = data.get("benchmarks", {}).get("fleurs_ca", {})
            openslr = data.get("benchmarks", {}).get("openslr69_ca", {})
            fleurs_wer, fleurs_n = fleurs.get("wer"), fleurs.get("n")
            openslr_wer, openslr_n = openslr.get("wer"), openslr.get("n")
            weighted_wer = None
            if None not in (fleurs_wer, fleurs_n, openslr_wer, openslr_n):
                weighted_wer = (fleurs_wer * fleurs_n + openslr_wer * openslr_n) / (
                    fleurs_n + openslr_n
                )
            model = data.get("model", path.stem)
            rows.append(
                {
                    "model": with_vendor(model),
                    "repo_url": repo_url(model),
                    "cloud": data.get("cloud", False),
                    "params_b": data.get("params_b"),
                    "memory_gb": data.get("memory_gb"),
                    "weighted_wer": weighted_wer,
                    "wer": fleurs_wer,
                    "cer": fleurs.get("cer"),
                    "openslr_wer": openslr_wer,
                    "openslr_cer": openslr.get("cer"),
                    "rtf": rtfs.get(model),
                    "speed": 1 / rtfs[model] if rtfs.get(model) else None,
                    "n": fleurs.get("n"),
                    # Temporary: our prompt told Google and Gemma models not to punctuate.
                    "punctuation_casing": "Sí"
                    if VENDORS.get(model) == "Google" or "gemma" in model
                    else punctuation_casing_label(fleurs),
                }
            )
        except Exception:
            pass
    return rows


def fmt(value, digits=4) -> str:
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def fmt_pct(value) -> str:
    if value is None:
        return "—"
    return f"{value * 100:.2f}%"


def main():
    parser = argparse.ArgumentParser(description="Summarize ASR eval results")
    parser.add_argument("--results-dir", default=SCRIPT_DIR / "evals")
    parser.add_argument("--json-out", default=SCRIPT_DIR / "asrs.json")
    args = parser.parse_args()

    rows = load_results(Path(args.results_dir))
    if not rows:
        print("No result files found.")
        return

    rows.sort(
        key=lambda r: r["weighted_wer"] if r["weighted_wer"] is not None else 9999
    )

    # ── Console table ─────────────────────────────────────────────────────────
    label_w = max(len(r["model"]) for r in rows) + 2
    header = (
        f"{'Model':<{label_w}}{'WER combinat':>14}{'WER Fleurs':>12}{'CER Fleurs':>12}"
        f"{'WER OpenSLR':>13}{'CER OpenSLR':>13}{'RTF':>10}{'Real-time':>12}{'N':>6}"
    )
    sep = "-" * len(header)

    print(f"\nASR Results — FLEURS Catalan ({len(rows)} model(s))")
    print(sep)
    print(header)
    print(sep)
    for r in rows:
        rt = f"{1 / r['rtf']:.1f}x" if r["rtf"] else "—"
        n = str(r["n"]) if r["n"] else "—"
        print(
            f"{r['model']:<{label_w}}{fmt_pct(r['weighted_wer']):>14}"
            f"{fmt_pct(r['wer']):>12}{fmt_pct(r['cer']):>12}"
            f"{fmt_pct(r['openslr_wer']):>13}{fmt_pct(r['openslr_cer']):>13}"
            f"{fmt(r['rtf']):>10}{rt:>12}{n:>6}"
        )
    print(sep)

    # ── JSON export ───────────────────────────────────────────────────────────
    json_text = {
        k: COLUMN_LABELS.get(k, k)
        for k in ["model", "params_b", "memory_gb"] + METRICS + ["punctuation_casing"]
    }
    json_metrics = {
        "wer": {
            "direction": "lower_is_better",
            "subtitle": "10% habilitat d'un humà",
            "label": "10% habilitat d'un humà",
            "caption": 'Línia discontínua al 10% ≈ "habilitat d\'un humà"',
            "success": {"max": 10, "color": "#388e3c"},
            "warning": {"max": 20, "color": "#f9a825"},
            "error": {"color": "#c62828"},
        },
        "speed": {
            "direction": "higher_is_better",
            "caption": "30× vol dir que transcriu 30 minuts d'àudio en 1 minut. "
            "Per sota d'1× és més lent que el temps real. "
            "Mesurat en CPU (AMD Ryzen AI Max+ PRO 395).",
        },
    }
    json_rows = [
        {
            "model": ("(*) " if r.get("cloud", False) else "") + r["model"],
            "repo_url": r["repo_url"],
            "cloud": r.get("cloud", False),
            "params_b": (
                round(r["params_b"], 1) if r.get("params_b") is not None else None
            ),
            "memory_gb": (
                round(r["memory_gb"], 1) if r.get("memory_gb") is not None else None
            ),
            **{
                k: (
                    None
                    if r.get(k) is None
                    else round(r[k], 1)
                    if k == "speed"
                    else round(r[k] * 100, 2)
                )
                for k in METRICS
            },
            "punctuation_casing": r["punctuation_casing"],
        }
        for r in rows
    ]
    json_path = Path(args.json_out)
    json_path.write_text(
        json.dumps(
            {"text": json_text, "metrics": json_metrics, "data": json_rows},
            indent=4,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"JSON saved to {json_path}")


if __name__ == "__main__":
    main()
