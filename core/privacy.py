"""FedNet — Differential Privacy (DP) Utility.

This module implements local Differential Privacy by applying random
perturbations to the client's model updates before transmission to the
central aggregator.

We use the standard **Gaussian Mechanism**:

.. math::

    \\tilde{\\theta} = \\theta + \\mathcal{N}(0, \\sigma^2 I)

where :math:`\\sigma` is controlled by the ``noise_multiplier``.  Adding
noise locally obscures the exact contribution of any single training
sample, thereby defending against membership-inference and model-inversion
attacks.

Design Assumptions
------------------
* **Immutability:** The utility deep-copies the input dictionary so the
  caller's original weights remain pristine.
* **Type Safety:** Batch Normalization running stats
  (e.g., ``num_batches_tracked``) are integer types.  Adding floating-point
  noise causes PyTorch dtype errors.  Therefore, this utility strictly
  filters for ``is_floating_point()``.
* **Device Preservation:** Random noise is sampled natively on the device
  where the subject tensor currently resides.

Warning
-------
True $(\\epsilon, \\delta)$-DP requires precise clipping of per-sample
gradients *during* training (e.g., using Opacus).  This module implements
a lightweight output-perturbation mechanism suitable for evaluating the
empirical Privacy vs. Utility trade-off in the PoC environment.
"""

from __future__ import annotations

import copy
import logging
from typing import Dict

import torch

logger: logging.Logger = logging.getLogger(__name__)


def apply_gaussian_noise(
    state_dict: Dict[str, torch.Tensor],
    noise_multiplier: float = 0.01,
) -> Dict[str, torch.Tensor]:
    """Inject Gaussian noise into a model's floating-point parameters.

    Iterates through the provided state dictionary and adds zero-mean
    Gaussian noise to every continuous (floating-point) tensor.  The
    variance of the noise is proportional to ``noise_multiplier``.

    Parameters
    ----------
    state_dict : Dict[str, torch.Tensor]
        The set of updated model weights extracted after local SGD.
    noise_multiplier : float, optional
        Standard deviation (σ) of the Gaussian distribution.
        Larger values increase privacy but destroy model utility.
        A value of ``0.0`` returns an exact copy of the input.
        Defaults to ``0.01``.

    Returns
    -------
    Dict[str, torch.Tensor]
        A **new** dictionary containing the perturbed weights.

    Raises
    ------
    ValueError
        If ``noise_multiplier`` is less than zero.

    Examples
    --------
    >>> import torch
    >>> sd = {"weight": torch.ones(2, 2)}
    >>> noisy_sd = apply_gaussian_noise(sd, noise_multiplier=0.1)
    >>> torch.equal(sd["weight"], noisy_sd["weight"])
    False
    """
    if noise_multiplier < 0.0:
        raise ValueError(
            f"`noise_multiplier` must be non-negative, got {noise_multiplier}"
        )

    # 1. Enforce immutability
    noisy_state: Dict[str, torch.Tensor] = copy.deepcopy(state_dict)

    # 2. Fast-path exit if no privacy requested
    if noise_multiplier == 0.0:
        return noisy_state

    # 3. Apply element-wise noise
    for name, tensor in noisy_state.items():
        # Only inject noise into continuous parameters.
        # Integer tracking buffers (like batch-norm counts) must stay clean.
        if tensor.is_floating_point():
            # Generate N(0, 1) matching the exact shape and device
            noise: torch.Tensor = torch.randn_like(tensor)

            # Scale to N(0, σ^2) and add in-place
            tensor.add_(noise, alpha=noise_multiplier)

    return noisy_state
