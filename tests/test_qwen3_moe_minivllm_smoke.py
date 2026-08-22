import unittest

from scripts.run_qwen3_moe_minivllm_smoke import (
    DEFAULT_CASES,
    _encode_cases,
)


class FakeTokenizer:
    def __init__(self, encoded):
        self.encoded = encoded
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return self.encoded


class Qwen3MoeMiniVllmSmokeTest(unittest.TestCase):
    def test_encode_cases_extracts_batch_encoding_input_ids(self):
        tokenizer = FakeTokenizer(
            {
                "input_ids": [11, 12, 13],
                "attention_mask": [1, 1, 1],
            }
        )

        actual = _encode_cases(tokenizer, thinking=False)

        self.assertEqual(actual, [[11, 12, 13]] * len(DEFAULT_CASES))
        self.assertTrue(
            all(
                call[1]["enable_thinking"] is False
                for call in tokenizer.calls
            )
        )

    def test_encode_cases_accepts_legacy_token_list(self):
        tokenizer = FakeTokenizer([21, 22])

        actual = _encode_cases(tokenizer, thinking=True)

        self.assertEqual(actual, [[21, 22]] * len(DEFAULT_CASES))
        self.assertTrue(
            all(
                call[1]["enable_thinking"] is True
                for call in tokenizer.calls
            )
        )


if __name__ == "__main__":
    unittest.main()
