import unittest
from types import SimpleNamespace

from nanovllm.engine.llm_engine import LLMEngine


class FakeScheduler:

    def __init__(self, commit_error=None):
        self.output = SimpleNamespace(step_id=7)
        self.seqs = ("seq",)
        self.pending = True
        self.commit_error = commit_error
        self.rollback_ids = []

    def schedule(self):
        return self.output

    def get_pending_sequences(self, step_id):
        self.assert_step(step_id)
        return self.seqs

    def commit_step(self, scheduler_output, runner_output):
        self.assert_step(scheduler_output.step_id)
        if self.commit_error is not None:
            raise self.commit_error
        self.pending = False

    def has_pending_step(self, step_id):
        self.assert_step(step_id)
        return self.pending

    def rollback_step(self, step_id):
        self.assert_step(step_id)
        self.rollback_ids.append(step_id)
        self.pending = False

    def assert_step(self, step_id):
        if step_id != self.output.step_id:
            raise AssertionError(f"unexpected step {step_id}")


class FakeRunner:

    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error

    def call(self, method_name, scheduler_output):
        if method_name != "run":
            raise AssertionError(f"unexpected method {method_name}")
        if self.error is not None:
            raise self.error
        return self.result


def make_engine(scheduler, runner):
    engine = object.__new__(LLMEngine)
    engine.scheduler = scheduler
    engine.model_runner = runner
    return engine


class TestLLMEngineUnifiedTransaction(unittest.TestCase):

    def test_success_commits_without_rollback(self):
        scheduler = FakeScheduler()
        runner_output = SimpleNamespace(execution_metrics="metrics")
        engine = make_engine(scheduler, FakeRunner(result=runner_output))

        seqs, output = engine.execute_step()

        self.assertEqual(seqs, ("seq",))
        self.assertIs(output, scheduler.output)
        self.assertFalse(scheduler.pending)
        self.assertEqual(scheduler.rollback_ids, [])

        self.assertEqual(engine.last_execution_metrics, "metrics")

    def test_runner_failure_rolls_back(self):
        scheduler = FakeScheduler()
        engine = make_engine(
            scheduler, FakeRunner(error=RuntimeError("runner failed"))
        )

        with self.assertRaisesRegex(RuntimeError, "runner failed"):
            engine.execute_step()

        self.assertEqual(scheduler.rollback_ids, [7])
        self.assertFalse(scheduler.pending)

    def test_commit_validation_failure_rolls_back(self):
        scheduler = FakeScheduler(
            commit_error=ValueError("invalid runner output")
        )
        engine = make_engine(scheduler, FakeRunner(result=object()))

        with self.assertRaisesRegex(ValueError, "invalid runner output"):
            engine.execute_step()

        self.assertEqual(scheduler.rollback_ids, [7])
        self.assertFalse(scheduler.pending)


if __name__ == "__main__":
    unittest.main()
