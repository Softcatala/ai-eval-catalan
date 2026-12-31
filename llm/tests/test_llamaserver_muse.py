import unittest

from llamaserver import LlamaServerModel


class MuseRequestTest(unittest.TestCase):
    def test_request_uses_native_chat_and_returns_only_final_content(self):
        model = LlamaServerModel(
            "unsloth/Muse-Glimmer-30B-GGUF:UD-Q4_K_XL",
            "http://127.0.0.1:9090/v1",
            request_model="Muse-Glimmer-30B-UD-Q4_K_XL",
        )
        request = {}

        def fake_post(path, payload):
            request.update(path=path, payload=payload)
            return {
                "choices": [
                    {
                        "message": {
                            "content": "answer",
                            "reasoning_content": "Separate channel",
                        }
                    }
                ]
            }

        model._post_json = fake_post

        self.assertEqual(model.generate("question", max_new_tokens=64), "answer")
        self.assertEqual(request["path"], "/chat/completions")
        self.assertEqual(
            request["payload"]["messages"], [{"role": "user", "content": "question"}]
        )
        self.assertEqual(request["payload"]["reasoning_effort"], "low")
        self.assertEqual(request["payload"]["reasoning_format"], "deepseek")
        self.assertNotIn("chat_template_kwargs", request["payload"])
        self.assertNotIn("stop", request["payload"])
        self.assertEqual(request["payload"]["model"], "Muse-Glimmer-30B-UD-Q4_K_XL")


if __name__ == "__main__":
    unittest.main()
