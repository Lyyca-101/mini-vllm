import unittest
from types import SimpleNamespace

from bench import (
    BenchmarkConfig,
    install_scheduler_policy,
    make_workload,
    run_benchmark,
    workload_arrival_step,
)
from nanovllm.engine.prefill_first_scheduler import PrefillFirstScheduler
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.scheduler_output import ExecutionMetrics, ModelRunnerOutput
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams


class FakeTokenizer:

    vocab_size = 100
    all_special_ids = []
    eos_token_id = 0

    def encode(self, text, add_special_tokens=False):
        del text, add_special_tokens
        return [11, 12, 13]


def make_engine_config():
    return SimpleNamespace(
        max_num_seqs=8,
        max_num_batched_tokens=128,
        eos=0,
        num_kvcache_blocks=16,
        kvcache_block_size=256,
    )


class FakeLLM:

    def __init__(self):
        config = make_engine_config()
        config.hf_config = SimpleNamespace(vocab_size=100)
        self.tokenizer = FakeTokenizer()
        self.scheduler = Scheduler(config)
        self.model_runner = SimpleNamespace(config=config)
        self.last_execution_metrics = None

    def add_request(self, prompt, sampling_params: SamplingParams):
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)
        return seq.seq_id

    def is_finished(self):
        return self.scheduler.is_finished()

    def execute_step(self):
        output = self.scheduler.schedule()
        seqs = self.scheduler.get_pending_sequences(output.step_id)
        runner_output = ModelRunnerOutput(
            step_id=output.step_id,
            sampled_token_ids={
                request.request_id: 99
                for request in output.scheduled_requests
                if request.needs_sampling
            },
            executed_request_ids=tuple(
                request.request_id
                for request in output.scheduled_requests
            ),
        )
        self.scheduler.commit_step(output, runner_output)
        extend_tokens = sum(
            request.num_scheduled_tokens
            for request in output.scheduled_requests
            if request.num_scheduled_tokens > 1
        )
        single_tokens = sum(
            request.num_scheduled_tokens == 1
            for request in output.scheduled_requests
        )
        shape = (
            "heterogeneous"
            if extend_tokens and single_tokens
            else "extend" if extend_tokens else "single"
        )
        self.last_execution_metrics = ExecutionMetrics(
            batch_shape=shape,
            execution_mode="eager",
            decision_reason="eager_enforced",
            model_forward_count=1,
            graph_replay_decode_tokens=0,
            eager_decode_tokens=single_tokens,
            eager_extend_tokens=extend_tokens,
            fallback_reason="eager_enforced",
        )
        return seqs, output


class TestBenchmarkSchedulerAB(unittest.TestCase):

    def test_text_workload_has_exact_deterministic_lengths(self):
        config = BenchmarkConfig(
            num_seqs=3,
            input_len=7,
            output_len=2,
            prompt_source="text",
        )

        workload = make_workload(
            config,
            vocab_size=100,
            special_ids=set(),
            tokenizer=FakeTokenizer(),
        )

        self.assertEqual(
            workload,
            [([11, 12, 13, 11, 12, 13, 11], 2)] * 3,
        )

    def test_late_arrivals_use_one_deterministic_scheduler_step(self):
        config = BenchmarkConfig(
            num_seqs=4,
            initial_num_seqs=2,
            late_arrival_step=3,
        )

        self.assertEqual(
            [workload_arrival_step(config, i) for i in range(4)],
            [0, 0, 3, 3],
        )

    def test_invalid_initial_request_count_is_rejected(self):
        config = BenchmarkConfig(num_seqs=4, initial_num_seqs=0)

        with self.assertRaisesRegex(ValueError, "initial_num_seqs"):
            workload_arrival_step(config, 0)

    def test_policy_installer_switches_only_finished_scheduler(self):
        engine_config = make_engine_config()
        llm = SimpleNamespace(
            scheduler=Scheduler(engine_config),
            model_runner=SimpleNamespace(config=engine_config),
        )

        install_scheduler_policy(llm, "prefill_first")
        self.assertIs(type(llm.scheduler), PrefillFirstScheduler)
        install_scheduler_policy(llm, "unified")
        self.assertIs(type(llm.scheduler), Scheduler)

    def test_online_trace_distinguishes_unified_from_prefill_first(self):
        common = dict(
            num_seqs=4,
            input_len=3,
            output_len=3,
            initial_num_seqs=2,
            late_arrival_step=2,
            warmup=False,
            sync_step_timing=False,
        )

        baseline = run_benchmark(
            BenchmarkConfig(**common, scheduler_policy="prefill_first"),
            llm=FakeLLM(),
        )
        unified = run_benchmark(
            BenchmarkConfig(**common, scheduler_policy="unified"),
            llm=FakeLLM(),
        )

        baseline_arrival = next(
            step for step in baseline["steps"]
            if step["arrived_request_count"] == 2
            and step["step_index"] == 2
        )
        unified_arrival = next(
            step for step in unified["steps"]
            if step["arrived_request_count"] == 2
            and step["step_index"] == 2
        )
        self.assertEqual(baseline_arrival["execution_shape"], "extend")
        self.assertEqual(
            unified_arrival["execution_shape"], "heterogeneous"
        )
        self.assertEqual(
            baseline["metrics"]["scheduler"]["heterogeneous_steps"], 0
        )
        self.assertGreater(
            unified["metrics"]["scheduler"]["heterogeneous_steps"], 0
        )


if __name__ == "__main__":
    unittest.main()
