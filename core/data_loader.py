"""FedNet — IID Data Sharding for Federated MNIST Training.

This module provides utilities to partition the canonical MNIST training set
into *N* disjoint, IID (Independent and Identically Distributed) subsets —
one per simulated federated client.

IID Sharding Strategy
---------------------
1. The full 60 000-sample MNIST training set is downloaded (if not already
   cached) via :mod:`torchvision.datasets`.
2. A global index array ``[0, 1, …, 59 999]`` is randomly permuted using a
   **fixed seed** (``42``) so that the partition is deterministically
   reproducible across runs and machines.
3. The permuted index array is split into *num_clients* equal-length
   contiguous slices.  Each slice defines a :class:`torch.utils.data.Subset`
   over the original dataset.
4. Each ``Subset`` is wrapped in a :class:`~torch.utils.data.DataLoader` with
   the requested ``batch_size`` and ``shuffle=True`` for local SGD.

Because every client draws from the same globally-shuffled pool, the
resulting per-client distributions approximate the overall population
distribution — hence *IID*.

.. note::

   If ``60 000`` is not evenly divisible by ``num_clients``, the residual
   samples are silently dropped to guarantee perfectly equal shard sizes.
   For typical client counts (2, 5, 10, 20, 50, 100) this is a non-issue.
"""

from __future__ import annotations

import os
from typing import List, Tuple

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


# ---- Module-level constants ------------------------------------------------
_MNIST_MEAN: float = 0.1307
_MNIST_STD: float = 0.3081
_SEED: int = 42
_TRAIN_SET_SIZE: int = 60_000


def _get_mnist_transform() -> transforms.Compose:
    """Return the canonical MNIST pre-processing pipeline.

    The pipeline converts PIL images to tensors and normalises pixel values
    to zero mean / unit variance using the dataset-wide statistics:

    .. math::

        x_{\\text{norm}} = \\frac{x - \\mu}{\\sigma},
        \\quad \\mu = 0.1307,\\; \\sigma = 0.3081

    Returns
    -------
    transforms.Compose
        A composable transform suitable for ``torchvision.datasets.MNIST``.
    """
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((_MNIST_MEAN,), (_MNIST_STD,)),
    ])


def get_federated_dataloaders(
    num_clients: int,
    batch_size: int,
    data_dir: str = "./data",
) -> List[DataLoader]:
    """Partition MNIST into IID client shards and return per-client loaders.

    Parameters
    ----------
    num_clients : int
        Number of federated clients.  Must be a positive integer that does
        not exceed ``60 000``.
    batch_size : int
        Mini-batch size used by each client's local :class:`DataLoader`.
    data_dir : str, optional
        Filesystem path where MNIST will be downloaded / cached.
        Defaults to ``"./data"``.

    Returns
    -------
    List[DataLoader]
        A list of length ``num_clients``.  Each element is a
        :class:`~torch.utils.data.DataLoader` backed by a disjoint
        :class:`~torch.utils.data.Subset` of the MNIST training set.

    Raises
    ------
    ValueError
        If ``num_clients`` is not a positive integer or exceeds the
        training-set size.

    Examples
    --------
    >>> loaders = get_federated_dataloaders(num_clients=10, batch_size=32)
    >>> len(loaders)
    10
    >>> sum(len(loader.dataset) for loader in loaders)
    60000
    """
    # ---- Input validation ---------------------------------------------------
    if not isinstance(num_clients, int) or num_clients <= 0:
        raise ValueError(
            f"`num_clients` must be a positive integer, got {num_clients!r}."
        )
    if num_clients > _TRAIN_SET_SIZE:
        raise ValueError(
            f"`num_clients` ({num_clients}) exceeds the MNIST training-set "
            f"size ({_TRAIN_SET_SIZE})."
        )

    # ---- Download / load dataset -------------------------------------------
    transform: transforms.Compose = _get_mnist_transform()
    train_dataset: datasets.MNIST = datasets.MNIST(
        root=data_dir,
        train=True,
        download=True,
        transform=transform,
    )

    # ---- Deterministic global shuffle --------------------------------------
    generator: torch.Generator = torch.Generator()
    generator.manual_seed(_SEED)
    shuffled_indices: torch.Tensor = torch.randperm(
        _TRAIN_SET_SIZE, generator=generator
    )

    # ---- Equal-size partitioning -------------------------------------------
    shard_size: int = _TRAIN_SET_SIZE // num_clients
    client_loaders: List[DataLoader] = []

    for client_id in range(num_clients):
        start: int = client_id * shard_size
        end: int = start + shard_size
        client_indices: List[int] = shuffled_indices[start:end].tolist()

        subset: Subset = Subset(train_dataset, client_indices)
        loader: DataLoader = DataLoader(
            subset,
            batch_size=batch_size,
            shuffle=True,
        )
        client_loaders.append(loader)

    return client_loaders


def get_test_dataloader(
    batch_size: int,
    data_dir: str = "./data",
) -> DataLoader:
    """Return a :class:`DataLoader` over the MNIST **test** set.

    This is provided as a convenience for global model evaluation
    after federated aggregation rounds.

    Parameters
    ----------
    batch_size : int
        Mini-batch size for iteration.
    data_dir : str, optional
        Filesystem path where MNIST will be downloaded / cached.
        Defaults to ``"./data"``.

    Returns
    -------
    DataLoader
        A non-shuffled loader over the 10 000-sample MNIST test split.
    """
    transform: transforms.Compose = _get_mnist_transform()
    test_dataset: datasets.MNIST = datasets.MNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=transform,
    )
    return DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
