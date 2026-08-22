import unittest

import torch

from nanovllm.layers.sampler import Sampler


class SamplerInferenceTensorTest(unittest.TestCase):
    def test_sampling_does_not_mutate_inference_logits(self):
        with torch.inference_mode():
            logits = torch.tensor(
                [[0.0, 10.0], [8.0, -1.0]],
                dtype=torch.float32,
            )
        temperatures = torch.full((2,), 1e-4)

        actual = Sampler()(logits, temperatures)

        self.assertEqual(actual.tolist(), [1, 0])
        torch.testing.assert_close(
            logits,
            torch.tensor([[0.0, 10.0], [8.0, -1.0]]),
        )


if __name__ == "__main__":
    unittest.main()
