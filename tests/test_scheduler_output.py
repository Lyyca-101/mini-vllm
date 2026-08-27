import pickle
import unittest

from nanovllm.engine.scheduler_output import (
    ExecutionMetrics,
    ModelRunnerOutput,
    ScheduledRequest,
    SchedulerOutput,
)


class TestSchedulerOutput(unittest.TestCase):

    @staticmethod
    def make_request():
        return ScheduledRequest(
            request_id=7,
            num_prompt_tokens=4,
            num_computed_tokens=2,
            num_scheduled_tokens=2,
            token_ids=(11, 12, 13, 14),
            block_table=(3,),
            reservation_id=19,
            needs_sampling=True,
            temperature=0.7,
        )

    def test_round_trip(self):
        request = self.make_request()
        output = SchedulerOutput(
            step_id=5,
            scheduled_requests=(request,),
            num_scheduled_tokens={7: 2},
            total_num_scheduled_tokens=2,
        )
        self.assertEqual(pickle.loads(pickle.dumps(output)), output)

    def test_rejects_mismatched_token_map(self):
        with self.assertRaises(ValueError):
            SchedulerOutput(
                step_id=5,
                scheduled_requests=(self.make_request(),),
                num_scheduled_tokens={7: 1},
                total_num_scheduled_tokens=1,
            )

    def test_rejects_duplicate_request_ids(self):
        request = self.make_request()
        with self.assertRaises(ValueError):
            SchedulerOutput(
                step_id=5,
                scheduled_requests=(request, request),
                num_scheduled_tokens={7: 2},
                total_num_scheduled_tokens=4,
            )

    def test_rejects_scheduled_range_beyond_target(self):
        with self.assertRaises(ValueError):
            ScheduledRequest(
                request_id=1,
                num_prompt_tokens=2,
                num_computed_tokens=1,
                num_scheduled_tokens=2,
                token_ids=(1, 2),
                block_table=(0,),
                reservation_id=1,
                needs_sampling=False,
                temperature=1.0,
            )

    def test_model_runner_output_round_trip(self):
        metrics = ExecutionMetrics(
            batch_shape="heterogeneous",
            execution_mode="eager",
            decision_reason="eager_enforced",
            model_forward_count=1,
            graph_replay_decode_tokens=0,
            eager_decode_tokens=2,
            eager_extend_tokens=8,
            fallback_reason="eager_enforced",
        )
        output = ModelRunnerOutput(
            step_id=8,
            sampled_token_ids={7: 42},
            executed_request_ids=(7,),
            execution_metrics=metrics,
        )
        self.assertEqual(pickle.loads(pickle.dumps(output)), output)


if __name__ == "__main__":
    unittest.main()
