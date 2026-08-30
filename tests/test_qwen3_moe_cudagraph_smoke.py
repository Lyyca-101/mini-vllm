import unittest
from types import SimpleNamespace

from scripts.run_qwen3_moe_cudagraph_smoke import (
    DEFAULT_BATCH_SIZES,
    PREFIX_TOKENS,
    _decode_requests,
    _execution_record,
    _validate_args,
    parse_args,
)


class Qwen3MoeCudaGraphSmokeTest(unittest.TestCase):
    def test_cli_defaults_cover_captured_decode_shapes(self):
        args = parse_args(["/model"])

        self.assertEqual(tuple(args.batch_sizes), DEFAULT_BATCH_SIZES)
        self.assertEqual(args.max_model_len, 64)
        self.assertEqual(args.logits_atol, 1e-3)
        self.assertEqual(args.logits_rtol, 1e-4)
        self.assertEqual(args.split_extend_tokens, 3)
        _validate_args(args)

    def test_validation_rejects_ambiguous_or_invalid_inputs(self):
        duplicate = parse_args([
            "/model", "--batch-sizes", "1", "1",
        ])
        with self.assertRaisesRegex(ValueError, "duplicates"):
            _validate_args(duplicate)

        short_context = parse_args([
            "/model", "--max-model-len", str(PREFIX_TOKENS),
        ])
        with self.assertRaisesRegex(ValueError, "must exceed"):
            _validate_args(short_context)

        negative_tolerance = parse_args([
            "/model", "--logits-atol", "-1",
        ])
        with self.assertRaisesRegex(ValueError, "non-negative"):
            _validate_args(negative_tolerance)

        invalid_extend = parse_args([
            "/model", "--split-extend-tokens", "1",
        ])
        with self.assertRaisesRegex(ValueError, "at least 2"):
            _validate_args(invalid_extend)

    def test_decode_request_changes_only_the_scheduled_token(self):
        base_tokens = list(range(PREFIX_TOKENS + 1))

        request = _decode_requests(
            [base_tokens],
            [9],
            request_id_base=100,
            variant=1,
            vocab_size=1000,
        )[0]

        self.assertEqual(request.request_id, 100)
        self.assertEqual(request.num_computed_tokens, PREFIX_TOKENS)
        self.assertEqual(request.num_scheduled_tokens, 1)
        self.assertEqual(request.block_table, (9,))
        self.assertEqual(
            request.token_ids[:-1], tuple(base_tokens[:-1])
        )
        self.assertEqual(request.token_ids[-1], base_tokens[-1] + 1)

    def test_execution_record_preserves_dispatcher_metrics(self):
        runner = SimpleNamespace(
            last_execution_plan=SimpleNamespace(
                execution_mode="cuda_graph",
                decision_reason="decode_graph",
                graph_batch_size=4,
            ),
            last_execution_metrics=SimpleNamespace(
                model_forward_count=1,
                graph_replay_decode_tokens=4,
                eager_decode_tokens=0,
                eager_extend_tokens=0,
                fallback_reason=None,
            ),
        )

        actual = _execution_record(runner)

        self.assertEqual(actual["execution_mode"], "cuda_graph")
        self.assertEqual(actual["decision_reason"], "decode_graph")
        self.assertEqual(actual["graph_batch_size"], 4)
        self.assertEqual(actual["graph_replay_decode_tokens"], 4)
        self.assertEqual(actual["model_forward_count"], 1)
        self.assertIsNone(actual["fallback_reason"])


if __name__ == "__main__":
    unittest.main()
