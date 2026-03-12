"""FedNet — Federated Averaging (FedAvg) Aggregator.

This module implements the server-side weight-aggregation step of the
**FedAvg** algorithm introduced by McMahan et al. (2017) [1]_.

Given *K* client state dictionaries — each produced by one round of local
SGD — the aggregator computes a new global model by taking the
**element-wise arithmetic mean** of every parameter tensor:

.. math::

    \\theta^{(t+1)} =
        \\frac{1}{K} \\sum_{k=1}^{K} \\theta_k^{(t)}

This is the simplest (and most widely-used) aggregation strategy.  It
assumes **equal weighting** across clients, which is appropriate when
every client holds the same number of training samples — the IID
partitioning scheme enforced by :mod:`core.data_loader`.

Design Notes
------------
* All tensors are cast to ``float32`` before averaging.  This prevents
  silent integer-division bugs on non-floating-point entries such as
  ``num_batches_tracked`` in batch-normalisation layers.
* The function is **pure** — it neither mutates the input dictionaries
  nor holds references to them after returning.

References
----------
.. [1] McMahan, H. B., Moore, E., Ramage, D., Hampson, S., & y Arcas,
       B. A. (2017). *Communication-Efficient Learning of Deep Networks
       from Decentralized Data*. AISTATS.
"""

from __future__ import annotations

from typing import Dict, List

import torch


def federated_average(
    client_state_dicts: List[Dict[str, torch.Tensor]],
) -> Dict[str, torch.Tensor]:
    """Compute the element-wise mean of multiple model state dictionaries.

    Parameters
    ----------
    client_state_dicts : List[Dict[str, torch.Tensor]]
        A list of ``K ≥ 1`` state dictionaries, each returned by a
        :meth:`LocalTrainer.train` call.  All dictionaries **must** share
        the same set of keys and compatible tensor shapes.

    Returns
    -------
    Dict[str, torch.Tensor]
        A new state dictionary whose values are the per-parameter
        arithmetic means across all *K* clients.  All tensors reside on
        **CPU** and are of dtype ``float32``.

    Raises
    ------
    ValueError
        If ``client_state_dicts`` is empty.

    Examples
    --------
    >>> import torch
    >>> sd_a = {"w": torch.tensor([1.0, 2.0]), "b": torch.tensor([0.0])}
    >>> sd_b = {"w": torch.tensor([3.0, 4.0]), "b": torch.tensor([2.0])}
    >>> avg = federated_average([sd_a, sd_b])
    >>> avg["w"]
    tensor([2., 3.])
    >>> avg["b"]
    tensor([1.])
    """
    # ---- Input validation ---------------------------------------------------
    if not client_state_dicts:
        raise ValueError(
            "`client_state_dicts` must be a non-empty list of state "
            "dictionaries."
        )

    num_clients: int = len(client_state_dicts)
    averaged_state: Dict[str, torch.Tensor] = {}

    # Use the first client's keys as the reference set.
    reference_keys = client_state_dicts[0].keys()

    for key in reference_keys:
        # Stack tensors from all clients along a new 0-th dimension.
        # Cast to float32 to avoid integer-division issues (e.g. on
        # batch-norm `num_batches_tracked` which is int64).
        stacked: torch.Tensor = torch.stack(
            [
                client_sd[key].detach().cpu().float()
                for client_sd in client_state_dicts
            ],
            dim=0,
        )

        # Element-wise mean across the client dimension.
        averaged_state[key] = torch.mean(stacked, dim=0)

    return averaged_state
