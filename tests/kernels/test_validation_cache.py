import unittest

import torch

from kernels.validation_cache import (
    clear_validation_cache,
    run_validation_once,
)


class ValidationCacheTest(unittest.TestCase):
    def setUp(self):
        clear_validation_cache()

    def tearDown(self):
        clear_validation_cache()

    def _counter_validator(self):
        calls = [0]

        def validate(tensor: torch.Tensor) -> None:
            calls[0] += 1
            if int(tensor.sum()) < 0:
                raise ValueError("negative sum")

        return validate, calls

    def test_validator_runs_once_per_tensor(self):
        tensor = torch.zeros(4)
        validate, calls = self._counter_validator()
        for _ in range(5):
            run_validation_once(tensor, validate, namespace="t")
        self.assertEqual(calls[0], 1)

    def test_inplace_mutation_revalidates(self):
        tensor = torch.zeros(4)
        validate, calls = self._counter_validator()
        run_validation_once(tensor, validate, namespace="t")
        tensor.add_(1)  # bumps the version counter
        run_validation_once(tensor, validate, namespace="t")
        self.assertEqual(calls[0], 2)

    def test_distinct_tensors_each_validate(self):
        validate, calls = self._counter_validator()
        run_validation_once(torch.zeros(4), validate, namespace="t")
        run_validation_once(torch.zeros(4), validate, namespace="t")
        self.assertEqual(calls[0], 2)

    def test_rejection_propagates_and_is_not_cached(self):
        tensor = torch.tensor([-1, 0])
        validate, calls = self._counter_validator()
        with self.assertRaisesRegex(ValueError, "negative sum"):
            run_validation_once(tensor, validate, namespace="t")
        with self.assertRaisesRegex(ValueError, "negative sum"):
            run_validation_once(tensor, validate, namespace="t")
        self.assertEqual(calls[0], 2)

    def test_identity_not_address_gates_the_cache(self):
        # Two distinct live tensors must each validate even if the caching
        # allocator hands them the same address after a delete.
        validate, calls = self._counter_validator()
        first = torch.zeros(4)
        run_validation_once(first, validate, namespace="t")
        ptr = first.data_ptr()
        del first
        second = torch.zeros(4)
        run_validation_once(second, validate, namespace="t")
        self.assertEqual(calls[0], 2)
        if second.data_ptr() == ptr:
            # The interesting case actually reproduced: same address, still
            # validated because the weakref does not resolve to `second`.
            pass

    def test_namespaces_are_independent(self):
        # A passing range scan must not satisfy a canonical check over the
        # same tensor: this exact cross-talk let a non-canonical g_idx
        # through before namespaces existed.
        tensor = torch.zeros(4)
        range_calls = [0]
        canonical_calls = [0]

        def range_check(t):
            range_calls[0] += 1

        def canonical_check(t):
            canonical_calls[0] += 1

        run_validation_once(tensor, range_check, namespace="range")
        run_validation_once(tensor, canonical_check, namespace="canonical")
        run_validation_once(tensor, range_check, namespace="range")
        run_validation_once(tensor, canonical_check, namespace="canonical")
        self.assertEqual(range_calls[0], 1)
        self.assertEqual(canonical_calls[0], 1)


if __name__ == "__main__":
    unittest.main()
