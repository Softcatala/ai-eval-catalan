from unittest.mock import patch

import model
from mantinc import dataset_path


def test_mantinc_dependency_bundles_dataset():
    path = dataset_path()

    assert path.is_file()
    assert len(path.read_text(encoding="utf-8").splitlines()) == 300


def test_run_catalan_drift_uses_packaged_task(tmp_path):
    with (
        patch.object(
            model, "mantinc_task_path", return_value=tmp_path / "lm_eval_tasks"
        ),
        patch.object(model, "run_ifeval", return_value={}) as run_ifeval,
    ):
        model.run_catalan_drift("model", n_samples=100)

    assert run_ifeval.call_args.kwargs["task"] == model.MANTINC_TASK_NAME
    assert run_ifeval.call_args.kwargs["include_path"] == tmp_path / "lm_eval_tasks"


def test_muse_ifeval_uses_native_adapter_and_saves_samples(tmp_path):
    import json

    samples = {"ifeval_ca": [{"doc_id": 0, "resps": [["Resposta"]]}]}
    with (
        patch.object(model, "_MuseNativeChatCompletion") as adapter,
        patch.object(
            model.lm_eval,
            "simple_evaluate",
            return_value={
                "results": {"ifeval_ca": {}},
                "samples": samples,
            },
        ) as evaluate,
    ):
        path = tmp_path / "samples.json"
        model.run_ifeval(
            "Muse-Glimmer-1.5-30B-Q4_K_M",
            base_url="http://localhost:9090/v1",
            n_samples=400,
            samples_path=path,
        )
    assert adapter.call_args.kwargs["base_url"].endswith("/v1/chat/completions")
    assert adapter.call_args.kwargs["generation_log_path"] == path.with_suffix(
        ".requests.jsonl"
    )
    assert evaluate.call_args.kwargs["model"] is adapter.return_value
    assert evaluate.call_args.kwargs["log_samples"] is True
    params = evaluate.call_args.kwargs["gen_kwargs"]
    assert params["reasoning_effort"] == "low"
    assert params["reasoning_format"] == "deepseek"
    assert "chat_template_kwargs" not in params
    assert json.loads(path.read_text()) == samples


def test_native_generation_logs_usage_finish_reason_and_final_content(tmp_path):
    import json

    adapter = object.__new__(model._MuseNativeChatCompletion)
    adapter.generation_log_path = tmp_path / "requests.jsonl"
    messages = [{"role": "user", "content": "Pregunta"}]
    response = {
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {
                    "content": "Resposta",
                    "reasoning_content": "Separate channel",
                },
            }
        ],
        "usage": {"completion_tokens": 30},
    }
    with (
        patch.object(
            model._lm_oai.LocalChatCompletion, "model_call", return_value=response
        ),
        patch.object(adapter, "create_message", return_value=messages),
    ):
        result = adapter.model_call(messages)
    log = json.loads(adapter.generation_log_path.read_text())
    assert result is response
    assert log["choices"][0]["content"] == "Resposta"
    assert log["choices"][0]["finish_reason"] == "stop"
    assert log["usage"]["completion_tokens"] == 30
    assert log["elapsed_seconds"] >= 0
    assert "reasoning_content" not in log["choices"][0]
