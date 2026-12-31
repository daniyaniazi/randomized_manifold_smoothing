import unittest
import torch
from src.experiments.certify.runtime_inference import TimedClassifier


class InferenceTimingTest(unittest.TestCase):
    def test_outputs_counts_and_reset(self):
        model = torch.nn.Linear(3, 1).eval()
        timed = TimedClassifier(model, "cpu").eval()
        x = torch.ones(4, 3)
        torch.testing.assert_close(timed(x), model(x))
        torch.testing.assert_close(timed(x[:2]), model(x[:2]))
        self.assertEqual(timed.forward_calls, 2)
        self.assertEqual(timed.images_classified, 6)
        self.assertGreater(timed.inference_seconds, 0)
        timed.reset_timing()
        self.assertEqual((timed.forward_calls, timed.images_classified, timed.inference_seconds), (0, 0, 0))


if __name__ == "__main__":
    unittest.main()
