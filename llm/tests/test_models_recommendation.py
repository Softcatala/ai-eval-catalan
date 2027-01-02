import json
import subprocess
import sys

import pytest

from models_recommendation import (
    CATEGORIES,
    ROOT,
    evaluation_score,
    load_candidates,
    main,
    recommend,
    recommendations_json,
)


def candidate(name, memory, score):
    return {"model_id": name, "model": name, "memory_gb": memory, "score": score}


def test_memory_boundary_reserve_and_score_direction():
    candidates = {
        "llm": [candidate("large", 6.01, 90), candidate("fits", 6, 60)],
        "embeddings": [candidate("good", 2, 0.9), candidate("bad", 1, 0.8)],
        "asr": [candidate("good", 3, 0.05), candidate("bad", 1, 0.2)],
    }
    result = recommend(candidates, [8])[0]
    assert result["budget_gb"] == 6
    assert result["models"]["llm"]["model"] == "fits"
    assert result["models"]["embeddings"]["model"] == "good"
    assert result["models"]["asr"]["model"] == "good"
    assert recommendations_json(candidates, [8])["data"] == [
        {
            "capacity_gb": "8 GB",
            "recommended": "fits",
            "alternatives": None,
        }
    ]


def test_ties_prefer_smaller_model_and_empty_categories_are_explicit():
    candidates = {category: [] for category in CATEGORIES}
    candidates["llm"] = [candidate("large", 5, 60), candidate("small", 3, 60)]
    result = recommend(candidates, [8])[0]["models"]
    assert result["llm"]["model"] == "small"
    assert result["embeddings"] is None
    assert result["asr"] is None
    assert recommend(candidates, [1])[0]["models"]["llm"] is None
    assert recommend(candidates, [1])[0]["llm_alternatives"] == []


def test_llm_alternatives_use_strict_gap_from_best_and_fit_memory():
    candidates = {category: [] for category in CATEGORIES}
    candidates["llm"] = [
        candidate("touches_boundary", 4, 58),
        candidate("outside", 2, 57.99),
        candidate("best", 6, 60),
        candidate("over_budget", 6.01, 61),
        candidate("close", 5, 58.01),
        candidate("chained_overlap", 2, 57),
    ]
    config = recommend(candidates, [8])[0]
    assert config["models"]["llm"]["model"] == "close"
    alternatives = config["llm_alternatives"]
    assert [model["model"] for model in alternatives] == ["best"]
    assert [model["score_gap"] for model in alternatives] == pytest.approx([0])
    assert "score_gap" not in candidates["llm"][0]


def test_llm_uncertainty_is_configurable_and_zero_preserves_exact_ties():
    candidates = {category: [] for category in CATEGORIES}
    candidates["llm"] = [
        candidate("best", 3, 60),
        candidate("tied", 4, 60),
        candidate("near", 2, 58),
    ]
    strict = recommend(candidates, [8], llm_uncertainty=0)[0]
    assert [m["model"] for m in strict["llm_alternatives"]] == ["tied"]
    relaxed = recommend(candidates, [8], llm_uncertainty=3)[0]
    assert [m["model"] for m in relaxed["llm_alternatives"]] == ["best", "tied"]


@pytest.mark.parametrize("margin", [-1, float("nan"), float("inf")])
def test_invalid_llm_uncertainty(margin):
    with pytest.raises(ValueError, match="marge CLAM"):
        recommend({}, [8], llm_uncertainty=margin)


def test_table_shows_llm_alternatives_and_gap(capsys):
    main(["--memory", "16"])
    output = capsys.readouterr().out
    assert "(RAM)" in output
    assert "Reserva: 25%" in output
    assert "menys de 2 punts" in output
    assert "no concloents" in output
    assert "LLM (semblant)" in output
    assert "Δ CLAM" in output
    assert "gemma3-12b" in output


@pytest.mark.parametrize("capacity", [0, -8, float("nan"), float("inf")])
@pytest.mark.parametrize("generate", [recommend, recommendations_json])
def test_invalid_memory(capacity, generate):
    with pytest.raises(ValueError, match="capacitats"):
        generate({}, [capacity])


def test_asr_weights_samples_and_requires_both_benchmarks():
    data = {
        "benchmarks": {
            "fleurs_ca": {"wer": 0.1, "n": 100},
            "openslr69_ca": {"wer": 0.3, "n": 300},
        }
    }
    assert evaluation_score("asr", data) == pytest.approx(0.25)
    data["benchmarks"]["openslr69_ca"]["n"] = 0
    assert evaluation_score("asr", data) is None
    del data["benchmarks"]["openslr69_ca"]
    assert evaluation_score("asr", data) is None


@pytest.mark.parametrize("category", CATEGORIES)
def test_missing_benchmarks_are_not_ranked(category):
    assert evaluation_score(category, {"benchmarks": {}}) is None


def test_loader_uses_raw_evals_filters_cloud_and_reports_unknown_memory(tmp_path):
    for category in CATEGORIES:
        (tmp_path / category / "evals").mkdir(parents=True)
    data = {
        "model": "intfloat/multilingual-e5-large",
        "display_name": "local",
        "benchmarks": {
            "xquad_ca_retrieval": {"ndcg_at_10": 0.9},
            "sts_ca": {"spearman": 0.8},
            "tecla_classification": {"macro_f1": 0.7},
        },
    }
    directory = tmp_path / "embeddings" / "evals"
    (directory / "local.json").write_text(json.dumps(data))
    (directory / "cloud.json").write_text(json.dumps({**data, "cloud": True}))
    (directory / "unknown.json").write_text(
        json.dumps({**data, "model": "org/unknown", "display_name": "unknown"})
    )
    (tmp_path / "embeddings" / "embeddings.json").write_text("not used")
    candidates, skipped = load_candidates(tmp_path)
    assert len(candidates["embeddings"]) == 1
    model = candidates["embeddings"][0]
    assert model["score"] == pytest.approx(0.8)
    assert model["memory_gb"] == 2.24
    assert [row["model"] for row in skipped] == ["unknown"]


def test_cli_runs_from_another_directory_and_emits_json(tmp_path):
    result = subprocess.run(
        [sys.executable, str(ROOT / "models_recommendation.py"), "--format", "json"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(result.stdout)
    assert set(report) == {"text", "data"}
    assert [row["capacity_gb"] for row in report["data"]] == [
        "8 GB",
        "16 GB",
        "32 GB o més",
    ]


@pytest.mark.parametrize(
    "filename, flags",
    [
        ("gemma4_12b_q2.json", {}),
        ("gemma4_12b_q2.json", {"quantized_analysis_only": False}),
        ("custom_analysis.json", {"quantized_analysis_only": True}),
    ],
)
def test_loader_excludes_analysis_only_models(tmp_path, filename, flags):
    for category in CATEGORIES:
        (tmp_path / category / "evals").mkdir(parents=True)
    data = json.loads((ROOT / "llm/evals/gemma3_12b_q4.json").read_text())
    directory = tmp_path / "llm/evals"
    (directory / "gemma3_12b_q4.json").write_text(json.dumps(data))
    (directory / filename).write_text(
        json.dumps({**data, "display_name": "analysis-only", **flags})
    )
    candidates, _ = load_candidates(tmp_path)
    assert [m["model"] for m in candidates["llm"]] == [data["display_name"]]


def test_missing_evaluation_directory_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="directori"):
        load_candidates(tmp_path)


def test_json_output(tmp_path, capsys):
    args = ["--memory", "8", "16", "32", "--format", "json"]
    main(args)
    expected = json.loads(capsys.readouterr().out)
    output = tmp_path / "llms_recommendations.json"
    main([*args, "--output", str(output)])
    assert capsys.readouterr().out == ""
    table = json.loads(output.read_text())
    assert table == expected
    assert set(table) == {"text", "data"}
    assert list(table["text"].items()) == [
        ("capacity_gb", "Memòria de l’ordinador"),
        ("recommended", "Model recomanat"),
        ("alternatives", "Alternativa"),
    ]
    assert [row["capacity_gb"] for row in table["data"]] == [
        "8 GB",
        "16 GB",
        "32 GB o més",
    ]
    for row in table["data"]:
        assert set(row) == set(table["text"])
        assert all(isinstance(row[field], str) for field in table["text"])
        for field in ("recommended", "alternatives"):
            assert " · " in row[field]
            assert "CLAM" not in row[field]


@pytest.mark.parametrize(
    "dimension, score, expected",
    [
        (1023, 0.88, "balanced"),
        (384, 0.8799, None),
        (1024, 0.89, None),
        (2048, 0.89, None),
        (None, 0.89, None),
        (0, 0.89, None),
        (True, 0.89, None),
    ],
)
def test_embeddings_quality_and_dimension_thresholds(dimension, score, expected):
    candidates = {
        "llm": [candidate("unrelated", 1, 100)],
        "embeddings": [
            {**candidate("best", 100, 0.9), "embedding_dim": 1024},
            {**candidate("balanced", 1, score), "embedding_dim": dimension},
        ],
    }
    rows = recommendations_json(candidates, [1], category="embeddings")["data"]
    assert rows[0]["recommended"] == "best"
    assert rows[1]["recommended"] == expected
    assert [row["priority"] for row in rows] == [
        "Màxima qualitat",
        "Qualitat i vector més petit",
    ]
    if expected:
        assert "vector més petit" in rows[1]["description"]
        assert f"{dimension} dimensions" in rows[1]["description"]
        assert "ràpid" not in rows[1]["description"]
    else:
        assert rows[1]["description"] is None


def test_embeddings_balanced_prefers_quality_over_smallest_dimension():
    models = [
        {**candidate("best", 2, 0.9), "embedding_dim": 1024},
        {**candidate("compact", 1, 0.899), "embedding_dim": 768},
        {**candidate("smallest", 0.5, 0.88), "embedding_dim": 384},
    ]
    rows = recommendations_json({"embeddings": models}, category="embeddings")["data"]
    assert rows[1]["recommended"] == "compact"


def test_embeddings_missing_best_dimension_or_candidates():
    for candidates in (
        [],
        [candidate("best", 2, 0.9)],
    ):
        rows = recommendations_json({"embeddings": candidates}, category="embeddings")[
            "data"
        ]
        assert rows[1]["recommended"] is None
        if not candidates:
            assert rows[0]["recommended"] is None


def test_embeddings_cli_json_output(tmp_path):
    output = tmp_path / "embeddings_recommendations.json"
    main(["--category", "embeddings", "--format", "json", "--output", str(output)])
    candidates, skipped = load_candidates(ROOT)
    assert json.loads(output.read_text()) == recommendations_json(
        candidates, category="embeddings"
    )
    assert all(
        " · " not in row["recommended"]
        for row in json.loads(output.read_text())["data"]
        if row["recommended"]
    )
    assert any(
        model["model_id"] == "google/embeddinggemma-2"
        and model["memory_gb"] == 1.49
        and model["precision"] == "BF16"
        for model in candidates["embeddings"]
    )
    assert not any(row["model"] == "embeddinggemma-2" for row in skipped)


def test_json_alternative_is_second_best_eligible_llm_regardless_of_gap():
    models = [
        candidate("over_budget", 6.01, 100),
        candidate("third", 2, 49),
        candidate("second", 3, 50),
        candidate("best", 6, 60),
    ]
    models[-1]["precision"] = "Q4_K_M"
    assert recommendations_json({"llm": models}, [8])["data"] == [
        {
            "capacity_gb": "8 GB",
            "recommended": "best · Q4_K_M",
            "alternatives": "second",
        }
    ]


def test_json_uses_all_models_that_fit_each_sorted_memory_budget():
    models = [
        candidate("small", 6, 100),
        candidate("medium", 12, 60),
        candidate("medium_alt", 6.01, 50),
        candidate("large", 24, 45),
        candidate("large_alt", 12.01, 30),
        candidate("too_large", 48.01, 110),
    ]
    rows = recommendations_json({"llm": models}, [32, 8, 1, 16, 8, 64])["data"]
    assert [(r["capacity_gb"], r["recommended"], r["alternatives"]) for r in rows] == [
        ("1 GB", None, None),
        ("8 GB", "small", None),
        ("16 GB", "small", "medium"),
        ("32 GB o més", "small", "medium"),
        ("64 GB", "small", "medium"),
    ]


def test_json_alternative_breaks_score_ties_by_memory_then_model_id():
    models = [
        candidate("larger", 4, 60),
        candidate("b", 3, 60),
        candidate("a", 3, 60),
    ]
    assert recommendations_json({"llm": models}, [8])["data"] == [
        {
            "capacity_gb": "8 GB",
            "recommended": "a",
            "alternatives": "b",
        }
    ]


def test_qwen_recommendation_prefers_9b_for_8_and_16_gb():
    candidates = {
        "llm": [
            {**candidate("qwen3.5-9b", 5.1, 58.4), "precision": "Q4_K_M"},
            {**candidate("qwen3-14b", 7.9, 59.0), "precision": "Q4_K_M"},
        ]
    }
    rows = recommendations_json(candidates, [8, 16])["data"]
    assert all(row["recommended"] == "Alibaba qwen3.5-9b · Q4_K_M" for row in rows)
    assert rows[1]["alternatives"] == "Alibaba qwen3-14b · Q4_K_M"


@pytest.mark.parametrize(
    "rtf, score, expected",
    [
        (0.2, 0.07, "balanced"),
        (0.2001, 0.07, None),
        (0.2, 0.0701, None),
        (None, 0.06, None),
        (0, 0.06, None),
    ],
)
def test_asr_accuracy_and_speed_thresholds(rtf, score, expected):
    candidates = {
        "asr": [
            {**candidate("best", 100, 0.05), "rtf": 0.4},
            {**candidate("balanced", 100, score), "rtf": rtf},
            {**candidate("faster_but_worse", 1, 0.071), "rtf": 0.01},
        ]
    }
    report = recommendations_json(candidates, category="asr")
    best, balanced = report["data"]
    assert best == {
        "priority": "Màxima precisió",
        "recommended": "best",
        "description": "Model amb la millor qualitat, 5,0% WER",
    }
    assert balanced["priority"] == "Precisió i velocitat"
    assert balanced["recommended"] == expected
    assert balanced["description"] == (
        "Model amb qualitat 7,0% WER i 100,0% més ràpid que el primer"
        if expected
        else None
    )


def test_asr_cli_json_output(tmp_path):
    output = tmp_path / "asrs_recommendations.json"
    main(["--category", "asr", "--format", "json", "--output", str(output)])
    candidates, _ = load_candidates(ROOT)
    assert json.loads(output.read_text()) == recommendations_json(
        candidates, category="asr"
    )


@pytest.mark.parametrize(
    "model, expected, repo",
    [
        (
            "duhow/whisper-large-v3-turbo-cat",
            "duhow whisper-large-v3-turbo-cat",
            "duhow/whisper-large-v3-turbo-cat",
        ),
        ("whisper-base", "OpenAI whisper-base", "openai/whisper-base"),
        ("omniASR_CTC_1B", "Meta omniASR_CTC_1B", "facebook/omniASR-CTC-1B"),
        ("gemma-4-E2B", "Google gemma-4-E2B", "google/gemma-4-E2B-it"),
        (
            "projecte-aina/whisper-large-v3-ca-3catparla",
            "BSC whisper-large-v3-ca-3catparla",
            "projecte-aina/whisper-large-v3-ca-3catparla",
        ),
    ],
)
def test_asr_export_vendor_and_repository_url(
    tmp_path, monkeypatch, model, expected, repo
):
    (tmp_path / "model.json").write_text(json.dumps({"model": model}))
    output = tmp_path / "asrs.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "summarize_results",
            "--results-dir",
            str(tmp_path),
            "--json-out",
            str(output),
        ],
    )

    from asr.summarize_results import main as summarize_asr

    summarize_asr()

    row = json.loads(output.read_text())["data"][0]
    assert row["model"] == expected
    assert row["repo_url"] == f"https://huggingface.co/{repo}"
