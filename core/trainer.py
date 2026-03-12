"""FedNet — Local Client Training Loop.

This module encapsulates the per-client training procedure used in each
round of a federated learning protocol (e.g. FedAvg [McMahan et al., 2017]).

A :class:`LocalTrainer` object binds together:

* A PyTorch model (typically :class:`~core.model.SimpleCNN`),
* A client-specific :class:`~torch.utils.data.DataLoader`,
* Hyper-parameters — learning rate η and local epoch count *E*.

Calling :meth:`LocalTrainer.train` executes *E* full passes through the
client's data shard, minimising the **cross-entropy loss**

.. math::

    \\mathcal{L}(\\theta) =
        -\\frac{1}{|\\mathcal{D}_k|}
        \\sum_{(x, y) \\in \\mathcal{D}_k}
        \\log \\hat{p}_{\\theta}(y \\mid x)

via **Stochastic Gradient Descent** (SGD) with the specified learning rate
and no momentum.  After training completes, the updated model weights are
extracted as a ``state_dict`` and returned for upstream aggregation.

Design Notes
------------
* The class intentionally does **not** mutate or retain references to the
  original model weights; callers are responsible for loading the
  aggregated global model before each round.
* No networking, serialization, or communication logic is included — this
  module is a pure local-compute primitive.
"""

from __future__ import annotations

import copy
import logging
from typing import Dict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

logger: logging.Logger = logging.getLogger(__name__)


class LocalTrainer:
    """Encapsulates one client's local SGD training loop.

    Parameters
    ----------
    model : nn.Module
        The global model whose weights will be fine-tuned on the client's
        local data.  A **deep copy** is created internally so the caller's
        reference is never mutated.
    dataloader : DataLoader
        PyTorch ``DataLoader`` supplying ``(images, labels)`` mini-batches
        from the client's data shard.
    lr : float
        Learning rate (η) for the SGD optimiser.  Typical federated
        settings use values in ``[0.01, 0.1]``.
    epochs : int
        Number of full passes (*E*) over the local dataset.

    Attributes
    ----------
    model : nn.Module
        Internal deep copy of the supplied model.
    dataloader : DataLoader
        Reference to the client's data loader.
    lr : float
        Learning rate.
    epochs : int
        Local epoch count.
    criterion : nn.CrossEntropyLoss
        Loss function.
    optimizer : torch.optim.SGD
        SGD optimiser bound to ``self.model.parameters()``.
    device : torch.device
        Automatically selected device (CUDA if available, else CPU).

    Raises
    ------
    ValueError
        If ``lr`` is not positive or ``epochs`` is not a positive integer.

    Examples
    --------
    >>> from core.model import SimpleCNN
    >>> from core.data_loader import get_federated_dataloaders
    >>> model = SimpleCNN()
    >>> loaders = get_federated_dataloaders(num_clients=2, batch_size=32)
    >>> trainer = LocalTrainer(model, loaders[0], lr=0.01, epochs=1)
    >>> updated_weights = trainer.train()
    >>> isinstance(updated_weights, dict)
    True
    """

    def __init__(
        self,
        model: nn.Module,
        dataloader: DataLoader,
        lr: float,
        epochs: int,
    ) -> None:
        # ---- Validation ----------------------------------------------------
        if lr <= 0.0:
            raise ValueError(f"`lr` must be positive, got {lr!r}.")
        if not isinstance(epochs, int) or epochs <= 0:
            raise ValueError(
                f"`epochs` must be a positive integer, got {epochs!r}."
            )

        # ---- Device selection ----------------------------------------------
        self.device: torch.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # ---- Deep-copy model so the caller's reference stays untouched -----
        self.model: nn.Module = copy.deepcopy(model).to(self.device)
        self.dataloader: DataLoader = dataloader
        self.lr: float = lr
        self.epochs: int = epochs

        # ---- Loss & optimiser ---------------------------------------------
        self.criterion: nn.CrossEntropyLoss = nn.CrossEntropyLoss()
        self.optimizer: torch.optim.SGD = torch.optim.SGD(
            self.model.parameters(), lr=self.lr
        )

    # --------------------------------------------------------------------- #
    #  Training loop                                                         #
    # --------------------------------------------------------------------- #
    def train(self) -> Dict[str, torch.Tensor]:
        """Execute *E* local epochs of SGD and return the updated weights.

        The training loop iterates over every mini-batch in the client's
        data loader for ``self.epochs`` passes, performing the standard
        forward → loss → backward → step cycle.

        Returns
        -------
        Dict[str, torch.Tensor]
            A copy of the model's ``state_dict`` after training.  All
            tensors are moved to **CPU** so the result is device-agnostic
            and safe for serialization / aggregation.

        Notes
        -----
        Per-epoch average loss is logged at ``INFO`` level for observability
        during federated simulations.
        """
        self.model.train()

        for epoch in range(1, self.epochs + 1):
            epoch_loss: float = 0.0
            num_batches: int = 0

            for images, labels in self.dataloader:
                images: torch.Tensor = images.to(self.device)
                labels: torch.Tensor = labels.to(self.device)

                # Forward pass
                logits: torch.Tensor = self.model(images)
                loss: torch.Tensor = self.criterion(logits, labels)

                # Backward pass & weight update
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                epoch_loss += loss.item()
                num_batches += 1

            avg_loss: float = epoch_loss / max(num_batches, 1)
            logger.info(
                "Epoch %d/%d — avg loss: %.4f", epoch, self.epochs, avg_loss
            )

        # ---- Extract updated weights (on CPU) ------------------------------
        updated_state: Dict[str, torch.Tensor] = {
            key: tensor.detach().cpu().clone()
            for key, tensor in self.model.state_dict().items()
        }
        return updated_state
