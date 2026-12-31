"""Forward-only wall-clock instrumentation without changing classifier outputs."""
from time import perf_counter

import torch


class TimedClassifier(torch.nn.Module):
    def __init__(self, classifier, device):
        super().__init__()
        self.classifier = classifier
        self.device = torch.device(device)
        self.reset_timing()

    def reset_timing(self):
        self.inference_seconds = 0.0
        self.forward_calls = 0
        self.images_classified = 0

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def forward(self, images):
        # Inputs have already been prepared/transferred by the certification path.
        self._sync()
        start = perf_counter()
        result = self.classifier(images)
        self._sync()
        self.inference_seconds += perf_counter() - start
        self.forward_calls += 1
        self.images_classified += len(images)
        return result
