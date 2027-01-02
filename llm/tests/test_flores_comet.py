import json

import model


def test_comet_example_extracts_logged_flores_sample():
    sample = {
        "doc": {
            "sentence_eng_Latn": "The source sentence.",
            "sentence_cat_Latn": "La frase de referència.",
        },
        "target": "La frase de referència.",
        "filtered_resps": [["La traducció generada."]],
    }

    assert model._comet_example("catalan_bench_flores_en-ca", sample) == {
        "src": "The source sentence.",
        "ref": "La frase de referència.",
        "mt": "La traducció generada.",
    }


def test_comet_example_keeps_empty_translation():
    sample = {
        "doc": {"sentence_eng_Latn": "Source"},
        "target": "Referència",
        "filtered_resps": [[""]],
    }
    assert model._comet_example("catalan_bench_flores_en-ca", sample) == {
        "src": "Source",
        "ref": "Referència",
        "mt": "",
    }


def test_comet_example_rejects_incomplete_sample():
    assert (
        model._comet_example(
            "catalan_bench_flores_ca-es",
            {"doc": {"sentence_cat_Latn": "Origen"}, "target": "Referència"},
        )
        is None
    )


def test_comet_uses_only_usable_samples_for_count():
    task = "catalan_bench_flores_en-ca"
    results = {
        "results": {task: {"bleu,none": 42}},
        "samples": {
            task: [
                {
                    "doc": {"sentence_eng_Latn": "Source"},
                    "target": "Referència",
                    "filtered_resps": [["Traducció"]],
                },
                {"doc": {"sentence_eng_Latn": "Incomplete"}},
            ]
        },
    }

    class Comet:
        def predict(self, examples, **kwargs):
            assert len(examples) == 1
            return type("Prediction", (), {"system_score": 0.75})()

    score = model._score_flores_comet(results, [task], Comet())[task]

    assert score["n"] == 1
    assert score["comet"] == 0.75
    assert "bleu,none" not in score


def test_comet_error_is_limited_to_its_flores_direction():
    good_task = "catalan_bench_flores_en-ca"
    empty_task = "catalan_bench_flores_ca-en"
    results = {
        "results": {good_task: {}, empty_task: {}},
        "samples": {
            good_task: [
                {
                    "doc": {"sentence_eng_Latn": "Source"},
                    "target": "Referència",
                    "filtered_resps": [["Traducció"]],
                }
            ],
            empty_task: [],
        },
    }

    class Comet:
        def predict(self, examples, **kwargs):
            return type("Prediction", (), {"system_score": 0.75})()

    scores = model._score_flores_comet(results, [good_task, empty_task], Comet())

    assert scores[good_task]["comet"] == 0.75
    assert (
        scores[empty_task]["error"]
        == "lm-eval returned no usable translations for COMET"
    )


def test_merge_output_preserves_other_flores_directions_and_records_checkpoint(
    tmp_path, monkeypatch
):
    output = tmp_path / "results.json"
    existing = {
        "model": "org/model-GGUF:Q4_K_M",
        "benchmarks": {
            "sts_ca": {"pearson": 0.8, "n": 400},
            "flores": {
                "catalan_bench_flores_en-ca": {"comet": 0.88, "n": 400},
                "catalan_bench_flores_ca-en": {"comet": 0.90, "n": 400},
                "catalan_bench_flores_es-ca": {"comet": 0.86, "n": 400},
                "catalan_bench_flores_ca-es": {"error": "COMET failed"},
            },
        },
    }
    output.write_text(json.dumps(existing), encoding="utf-8")

    monkeypatch.setattr(
        model,
        "run_flores",
        lambda *args, **kwargs: {
            "catalan_bench_flores_ca-es": {"comet": 0.87, "n": 400}
        },
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "model.py",
            "--model",
            "org/model-GGUF:Q4_K_M",
            "--benchmarks",
            "flores",
            "--flores-tasks",
            "catalan_bench_flores_ca-es",
            "--output",
            str(output),
            "--merge-output",
        ],
    )

    model.main()

    merged = json.loads(output.read_text(encoding="utf-8"))
    assert merged["flores_comet_checkpoint"] == model.COMET_CHECKPOINT
    assert merged["benchmarks"]["sts_ca"] == {"pearson": 0.8, "n": 400}
    assert merged["benchmarks"]["flores"] == {
        "catalan_bench_flores_en-ca": {"comet": 0.88, "n": 400},
        "catalan_bench_flores_ca-en": {"comet": 0.90, "n": 400},
        "catalan_bench_flores_es-ca": {"comet": 0.86, "n": 400},
        "catalan_bench_flores_ca-es": {"comet": 0.87, "n": 400},
    }


def test_merge_output_replaces_top_level_flores_error_on_rerun(tmp_path, monkeypatch):
    output = tmp_path / "results.json"
    output.write_text(
        json.dumps(
            {
                "model": "org/model-GGUF:Q4_K_M",
                "benchmarks": {"flores": {"error": "timeout"}},
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        model,
        "run_flores",
        lambda *args, **kwargs: {
            "catalan_bench_flores_en-ca": {"comet": 0.85, "n": 400}
        },
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "model.py",
            "--model",
            "org/model-GGUF:Q4_K_M",
            "--benchmarks",
            "flores",
            "--flores-tasks",
            "catalan_bench_flores_en-ca",
            "--output",
            str(output),
            "--merge-output",
        ],
    )

    model.main()

    merged = json.loads(output.read_text(encoding="utf-8"))
    assert merged["flores_comet_checkpoint"] == model.COMET_CHECKPOINT
    assert merged["benchmarks"]["flores"] == {
        "catalan_bench_flores_en-ca": {"comet": 0.85, "n": 400}
    }


def test_merge_output_partial_flores_failure_keeps_other_directions(
    tmp_path, monkeypatch
):
    output = tmp_path / "results.json"
    output.write_text(
        json.dumps(
            {
                "model": "org/model-GGUF:Q4_K_M",
                "flores_comet_checkpoint": model.COMET_CHECKPOINT,
                "benchmarks": {
                    "flores": {
                        "catalan_bench_flores_en-ca": {"comet": 0.88, "n": 400},
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    def fail(*args, **kwargs):
        raise RuntimeError("server crashed")

    monkeypatch.setattr(model, "run_flores", fail)
    monkeypatch.setattr(
        "sys.argv",
        [
            "model.py",
            "--model",
            "org/model-GGUF:Q4_K_M",
            "--benchmarks",
            "flores",
            "--flores-tasks",
            "catalan_bench_flores_ca-es",
            "--output",
            str(output),
            "--merge-output",
        ],
    )

    model.main()

    merged = json.loads(output.read_text(encoding="utf-8"))
    assert merged["flores_comet_checkpoint"] == model.COMET_CHECKPOINT
    assert merged["benchmarks"]["flores"] == {
        "catalan_bench_flores_en-ca": {"comet": 0.88, "n": 400},
        "catalan_bench_flores_ca-es": {"error": "server crashed"},
    }


def test_merge_output_non_flores_rerun_keeps_existing_flores_and_checkpoint(
    tmp_path, monkeypatch
):
    output = tmp_path / "results.json"
    flores = {
        "catalan_bench_flores_en-ca": {"comet": 0.88, "n": 400},
        "catalan_bench_flores_ca-en": {"comet": 0.90, "n": 400},
    }
    output.write_text(
        json.dumps(
            {
                "model": "org/model-GGUF:Q4_K_M",
                "flores_comet_checkpoint": model.COMET_CHECKPOINT,
                "benchmarks": {"flores": flores},
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        model,
        "run_catcola",
        lambda *args, **kwargs: {"mcc": 0.5, "n": 400},
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "model.py",
            "--model",
            "org/model-GGUF:Q4_K_M",
            "--benchmarks",
            "catcola",
            "--output",
            str(output),
            "--merge-output",
        ],
    )

    model.main()

    merged = json.loads(output.read_text(encoding="utf-8"))
    assert merged["flores_comet_checkpoint"] == model.COMET_CHECKPOINT
    assert merged["benchmarks"]["flores"] == flores
    assert merged["benchmarks"]["catcola"] == {"mcc": 0.5, "n": 400}
