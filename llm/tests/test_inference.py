from inference import inference_params
import model


def test_muse_defaults_to_native_low_reasoning():
    params = inference_params(64, model_name="Muse-Glimmer-1.5-30B-Q4_K_M")
    assert params["reasoning_effort"] == "low"
    assert params["reasoning_format"] == "deepseek"
    assert params["max_tokens"] == 2048
    assert "chat_template_kwargs" not in params
    assert inference_params(model_name="other-model")["reasoning_effort"] == "none"


def test_native_muse_payload_preserves_messages_and_uses_one_token_limit():
    adapter = object.__new__(model._MuseNativeChatCompletion)
    adapter.model = "Muse-Glimmer-1.5-30B-Q4_K_M"
    adapter._max_gen_toks = 2048
    messages = [
        {"role": "system", "content": "System instruction"},
        {"role": "user", "content": "Example"},
        {"role": "assistant", "content": "Example answer"},
        {"role": "user", "content": "Question"},
    ]
    payload = adapter._create_payload(
        messages,
        generate=True,
        gen_kwargs={
            **inference_params(2048, model_name=adapter.model),
            "max_gen_toks": 1280,
        },
    )
    assert payload["messages"] == messages
    assert payload["max_tokens"] == 2048
    assert "max_gen_toks" not in payload
    assert payload["reasoning_effort"] == "low"
    assert payload["reasoning_format"] == "deepseek"
    assert payload["stop"] == []


def test_gpt_6_uses_supported_reasoning_effort():
    params = inference_params(provider="openai", model_name="gpt-6-astra")

    assert params["reasoning_effort"] == "low"
    assert "temperature" not in params
    assert params["max_tokens"] >= 1024


def test_lm_eval_gpt_6_payload_omits_unsupported_parameters():
    adapter = object.__new__(model._lm_oai.OpenAIChatCompletion)
    adapter.model = "gpt-6-astra"
    adapter.base_url = "https://api.openai.com/v1/chat/completions"
    adapter._max_gen_toks = 256

    payload = adapter._create_payload(
        [{"role": "user", "content": "Hola"}],
        gen_kwargs={"max_tokens": 16, "reasoning_effort": "low"},
    )

    assert "stop" not in payload
    assert "temperature" not in payload
