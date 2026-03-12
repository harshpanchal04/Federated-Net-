"""FedNet — Global Model Evaluator.

This module provides :class:`GlobalEvaluator`, which measures the
classification performance of the global model on the held-out MNIST
**test** set (10 000 images) after each communication round.

The evaluator computes two metrics:

1. **Average cross-entropy loss** — the mean of
   :class:`~torch.nn.CrossEntropyLoss` over all test mini-batches.  This
   is the primary optimisation target and should decrease monotonically
   across rounds in a well-configured simulation.

2. **Top-1 accuracy** — the fraction of test images for which the
   predicted class (``argmax`` of the logits) matches the ground-truth
   label.

Both metrics are computed under :func:`torch.no_grad` to disable
autograd tracking and reduce memory / compute overhead.

Design Notes
------------
* The evaluator is **read-only** with respect to the model — no gradient
  computation or weight update occurs.
* All tensor operations are device-agnostic; the class auto-selects
  CUDA when available.
"""

from __future__ import annotations

import logging
from typing import Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

logger: logging.Logger = logging.getLogger(__name__)


class GlobalEvaluator:
    """Evaluate a PyTorch model on a held-out test set.

    Parameters
    ----------
    model : nn.Module
        The global model to evaluate (e.g. :class:`~core.model.SimpleCNN`).
        The same object is reused across rounds — callers should load the
        latest aggregated weights via :meth:`~nn.Module.load_state_dict`
        *before* each call to :meth:`evaluate`.
    test_dataloader : DataLoader
        A :class:`~torch.utils.data.DataLoader` over the MNIST test split
        (10 000 samples).  Should be obtained via
        :func:`~core.data_loader.get_test_dataloader`.

    Attributes
    ----------
    model : nn.Module
        Reference to the supplied model.
    test_dataloader : DataLoader
        Reference to the test-set loader.
    criterion : nn.CrossEntropyLoss
        Loss function used to compute the average test loss.
    device : torch.device
        Automatically selected compute device.

    Examples
    --------
    >>> from core.model import SimpleCNN
    >>> from core.data_loader import get_test_dataloader
    >>> model = SimpleCNN()
    >>> evaluator = GlobalEvaluator(model, get_test_dataloader(batch_size=256))
    >>> accuracy, avg_loss = evaluator.evaluate()
    >>> 0.0 <= accuracy <= 1.0
    True
    """

    def __init__(
        self,
        model: nn.Module,
        test_dataloader: DataLoader,
    ) -> None:
        self.device: torch.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model: nn.Module = model.to(self.device)
        self.test_dataloader: DataLoader = test_dataloader
        self.criterion: nn.CrossEntropyLoss = nn.CrossEntropyLoss()

    # --------------------------------------------------------------------- #
    #  Evaluation loop                                                       #
    # --------------------------------------------------------------------- #
    def evaluate(self) -> Tuple[float, float]:
        """Run a full evaluation pass and return accuracy and loss.

        The model is set to ``eval()`` mode, disabling dropout and using
        running statistics for batch normalisation (if present).  All
        computations occur inside a :func:`torch.no_grad` context.

        Returns
        -------
        Tuple[float, float]
            A 2-tuple ``(accuracy, avg_loss)`` where:

            * **accuracy** ∈ [0, 1] — fraction of correctly classified
              test samples.
            * **avg_loss** — mean cross-entropy loss across all
              mini-batches.

        Notes
        -----
        Results are logged at ``INFO`` level for observability during
        multi-round simulations.
        """
        self.model.eval()

        total_loss: float = 0.0
        correct: int = 0
        total_samples: int = 0

        with torch.no_grad():
            for images, labels in self.test_dataloader:
                images: torch.Tensor = images.to(self.device)
                labels: torch.Tensor = labels.to(self.device)

                logits: torch.Tensor = self.model(images)
                loss: torch.Tensor = self.criterion(logits, labels)

                total_loss += loss.item() * labels.size(0)

                # Top-1 prediction
                predictions: torch.Tensor = logits.argmax(dim=1)
                correct += (predictions == labels).sum().item()
                total_samples += labels.size(0)

        avg_loss: float = total_loss / max(total_samples, 1)
        accuracy: float = correct / max(total_samples, 1)

        logger.info(
            "Global eval — accuracy: %.4f, avg loss: %.4f",
            accuracy,
            avg_loss,
        )

        return accuracy, avg_loss
