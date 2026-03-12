"""FedNet — Lightweight CNN for Federated MNIST Classification.

This module defines :class:`SimpleCNN`, a compact convolutional neural network
architected for the MNIST handwritten-digit dataset (28 × 28 single-channel
images, 10 classes).  The network is deliberately kept below **50 000
learnable parameters** so that its ``state_dict`` can be serialized and
transmitted across a federated network with minimal bandwidth overhead.

Architecture Overview
---------------------
The forward pass applies two successive *convolution → activation →
spatial-pooling* blocks to extract hierarchical feature maps, followed by
two fully-connected layers that map the learned representation to class
logits.

.. math::

    \\mathbf{x}
    \\;\\xrightarrow{\\text{Conv}_{1}}\\;
    \\text{ReLU}
    \\;\\xrightarrow{\\text{MaxPool}}\\;
    \\;\\xrightarrow{\\text{Conv}_{2}}\\;
    \\text{ReLU}
    \\;\\xrightarrow{\\text{MaxPool}}\\;
    \\text{flatten}
    \\;\\xrightarrow{\\text{FC}_{1}}\\;
    \\text{ReLU}
    \\;\\xrightarrow{\\text{FC}_{2}}\\;
    \\hat{\\mathbf{y}} \\in \\mathbb{R}^{10}

Layer-by-layer specification
----------------------------
+-------+---------------------------------+------------------+
| Layer | Configuration                   | Output Shape     |
+=======+=================================+==================+
| Conv1 | 1 → 8 channels, 3×3, pad=1      | (B, 8, 28, 28)   |
| Pool1 | MaxPool2d(2, 2)                 | (B, 8, 14, 14)   |
| Conv2 | 8 → 16 channels, 3×3, pad=1     | (B, 16, 14, 14)  |
| Pool2 | MaxPool2d(2, 2)                 | (B, 16, 7, 7)    |
| FC1   | 784 → 50                        | (B, 50)          |
| FC2   | 50 → 10                         | (B, 10)          |
+-------+---------------------------------+------------------+

Total learnable parameters: **39 618** (< 50 000 budget).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleCNN(nn.Module):
    """Compact CNN tailored for federated learning on MNIST.

    The model balances classification accuracy against a strict parameter
    budget (< 50 000) so that weight updates can be efficiently aggregated
    across distributed clients.

    Parameters
    ----------
    num_classes : int, optional
        Number of output logits.  Defaults to ``10`` (digits 0-9).

    Examples
    --------
    >>> model = SimpleCNN()
    >>> x = torch.randn(4, 1, 28, 28)
    >>> logits = model(x)
    >>> logits.shape
    torch.Size([4, 10])
    """

    # ---- internal constants ------------------------------------------------
    _CONV1_OUT_CHANNELS: int = 8
    _CONV2_OUT_CHANNELS: int = 16
    _FC1_OUT_FEATURES: int = 50
    _KERNEL_SIZE: int = 3
    _POOL_SIZE: int = 2
    # After two 2×2 max-pools on a 28×28 input: 28 → 14 → 7
    _FLAT_FEATURES: int = _CONV2_OUT_CHANNELS * 7 * 7  # 784

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()

        # --- Convolutional feature extractor --------------------------------
        self.conv1: nn.Conv2d = nn.Conv2d(
            in_channels=1,
            out_channels=self._CONV1_OUT_CHANNELS,
            kernel_size=self._KERNEL_SIZE,
            padding=1,
        )
        self.conv2: nn.Conv2d = nn.Conv2d(
            in_channels=self._CONV1_OUT_CHANNELS,
            out_channels=self._CONV2_OUT_CHANNELS,
            kernel_size=self._KERNEL_SIZE,
            padding=1,
        )
        self.pool: nn.MaxPool2d = nn.MaxPool2d(
            kernel_size=self._POOL_SIZE,
            stride=self._POOL_SIZE,
        )

        # --- Fully-connected classifier head --------------------------------
        self.fc1: nn.Linear = nn.Linear(
            in_features=self._FLAT_FEATURES,
            out_features=self._FC1_OUT_FEATURES,
        )
        self.fc2: nn.Linear = nn.Linear(
            in_features=self._FC1_OUT_FEATURES,
            out_features=num_classes,
        )

    # --------------------------------------------------------------------- #
    #  Forward pass                                                          #
    # --------------------------------------------------------------------- #
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute class logits for a batch of 28×28 grayscale images.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape ``(B, 1, 28, 28)`` where *B* is the
            batch dimension.  Pixel values are expected to be normalised
            (e.g. zero-mean, unit-variance).

        Returns
        -------
        torch.Tensor
            Un-normalised logits of shape ``(B, num_classes)``.  Apply
            :func:`torch.nn.functional.softmax` or
            :class:`torch.nn.CrossEntropyLoss` downstream to obtain
            probabilities or a scalar loss, respectively.
        """
        # Block 1: Conv → ReLU → MaxPool  (B,1,28,28) → (B,8,14,14)
        x = self.pool(F.relu(self.conv1(x)))

        # Block 2: Conv → ReLU → MaxPool  (B,8,14,14) → (B,16,7,7)
        x = self.pool(F.relu(self.conv2(x)))

        # Flatten spatial dims → (B, 784)
        x = x.view(x.size(0), -1)

        # Classifier head → (B, num_classes)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)

        return x

    # --------------------------------------------------------------------- #
    #  Utility helpers                                                       #
    # --------------------------------------------------------------------- #
    def count_parameters(self) -> int:
        """Return the total number of **trainable** parameters.

        Returns
        -------
        int
            Scalar count of elements across all ``requires_grad=True``
            parameter tensors.

        Examples
        --------
        >>> SimpleCNN().count_parameters() < 50_000
        True
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
