"""Verification suite for FedNet Module 1: ML Engine & Data Sharding.

Tests cover:
1. Model output shape and parameter budget.
2. IID data sharding correctness and reproducibility.
3. LocalTrainer end-to-end training loop and weight extraction.

Run with:
    python -m pytest tests/test_module1.py -v
"""

from __future__ import annotations

import copy
from typing import Dict, List

import pytest
import torch
from torch.utils.data import DataLoader

from core.data_loader import get_federated_dataloaders
from core.model import SimpleCNN
from core.trainer import LocalTrainer


# ═══════════════════════════════════════════════════════════════════════════ #
#  1. MODEL TESTS                                                           #
# ═══════════════════════════════════════════════════════════════════════════ #

class TestSimpleCNN:
    """Validate SimpleCNN architecture and constraints."""

    def test_forward_output_shape(self) -> None:
        """A single forward pass must produce (B, 10) logits."""
        model = SimpleCNN()
        x = torch.randn(4, 1, 28, 28)
        logits = model(x)
        assert logits.shape == (4, 10), (
            f"Expected output shape (4, 10), got {logits.shape}"
        )

    def test_single_sample_forward(self) -> None:
        """Ensure the network handles a batch-size of 1."""
        model = SimpleCNN()
        x = torch.randn(1, 1, 28, 28)
        logits = model(x)
        assert logits.shape == (1, 10)

    def test_parameter_count_under_budget(self) -> None:
        """Total trainable parameters must be strictly below 50 000."""
        model = SimpleCNN()
        count = model.count_parameters()
        assert count < 50_000, (
            f"Parameter count {count} exceeds the 50 000 budget"
        )

    def test_parameter_count_reasonable(self) -> None:
        """Sanity check: model should have a non-trivial number of params."""
        model = SimpleCNN()
        assert model.count_parameters() > 1_000


# ═══════════════════════════════════════════════════════════════════════════ #
#  2. DATA SHARDING TESTS                                                   #
# ═══════════════════════════════════════════════════════════════════════════ #

class TestDataSharding:
    """Validate IID partitioning of MNIST."""

    def test_correct_number_of_loaders(self) -> None:
        """get_federated_dataloaders must return exactly num_clients loaders."""
        num_clients = 5
        loaders: List[DataLoader] = get_federated_dataloaders(
            num_clients=num_clients, batch_size=64
        )
        assert len(loaders) == num_clients

    def test_total_samples_preserved(self) -> None:
        """The union of all shards must cover exactly 60 000 samples."""
        loaders: List[DataLoader] = get_federated_dataloaders(
            num_clients=10, batch_size=64
        )
        total = sum(len(loader.dataset) for loader in loaders)
        assert total == 60_000, f"Expected 60 000 total samples, got {total}"

    def test_equal_shard_sizes(self) -> None:
        """Every client should receive exactly 60 000 / num_clients samples."""
        num_clients = 5
        loaders = get_federated_dataloaders(
            num_clients=num_clients, batch_size=64
        )
        expected = 60_000 // num_clients
        for i, loader in enumerate(loaders):
            assert len(loader.dataset) == expected, (
                f"Client {i} has {len(loader.dataset)} samples, "
                f"expected {expected}"
            )

    def test_sharding_reproducibility(self) -> None:
        """Two calls with the same args must produce identical index sets."""
        loaders_a = get_federated_dataloaders(num_clients=3, batch_size=32)
        loaders_b = get_federated_dataloaders(num_clients=3, batch_size=32)
        for a, b in zip(loaders_a, loaders_b):
            assert a.dataset.indices == b.dataset.indices  # type: ignore[attr-defined]

    def test_invalid_num_clients_raises(self) -> None:
        """Non-positive or excessive num_clients must raise ValueError."""
        with pytest.raises(ValueError):
            get_federated_dataloaders(num_clients=0, batch_size=32)
        with pytest.raises(ValueError):
            get_federated_dataloaders(num_clients=-1, batch_size=32)


# ═══════════════════════════════════════════════════════════════════════════ #
#  3. TRAINER TESTS                                                         #
# ═══════════════════════════════════════════════════════════════════════════ #

class TestLocalTrainer:
    """Validate the local training loop."""

    @pytest.fixture()
    def _setup(self):
        """Provide a model and a small DataLoader for training tests."""
        model = SimpleCNN()
        loaders = get_federated_dataloaders(num_clients=10, batch_size=64)
        return model, loaders[0]

    def test_returns_state_dict(self, _setup) -> None:
        """train() must return a Dict[str, Tensor]."""
        model, loader = _setup
        trainer = LocalTrainer(model, loader, lr=0.01, epochs=1)
        result: Dict[str, torch.Tensor] = trainer.train()
        assert isinstance(result, dict)
        for key, val in result.items():
            assert isinstance(key, str)
            assert isinstance(val, torch.Tensor)

    def test_state_dict_keys_match_model(self, _setup) -> None:
        """Returned keys must exactly match the model's state_dict keys."""
        model, loader = _setup
        expected_keys = set(model.state_dict().keys())
        trainer = LocalTrainer(model, loader, lr=0.01, epochs=1)
        returned_keys = set(trainer.train().keys())
        assert returned_keys == expected_keys

    def test_weights_change_after_training(self, _setup) -> None:
        """At least some weights must differ after one epoch of training."""
        model, loader = _setup
        initial_state = copy.deepcopy(model.state_dict())
        trainer = LocalTrainer(model, loader, lr=0.01, epochs=1)
        updated_state = trainer.train()

        changed = any(
            not torch.equal(initial_state[k], updated_state[k])
            for k in initial_state
        )
        assert changed, "No weights changed — training loop may be broken"

    def test_original_model_unchanged(self, _setup) -> None:
        """The caller's model reference must NOT be mutated."""
        model, loader = _setup
        original_state = copy.deepcopy(model.state_dict())
        trainer = LocalTrainer(model, loader, lr=0.01, epochs=1)
        _ = trainer.train()

        for key in original_state:
            assert torch.equal(model.state_dict()[key], original_state[key]), (
                f"Caller's model was mutated at key '{key}'"
            )

    def test_invalid_lr_raises(self) -> None:
        """Non-positive learning rate must raise ValueError."""
        model = SimpleCNN()
        loaders = get_federated_dataloaders(num_clients=2, batch_size=32)
        with pytest.raises(ValueError):
            LocalTrainer(model, loaders[0], lr=-0.01, epochs=1)

    def test_invalid_epochs_raises(self) -> None:
        """Non-positive or non-integer epochs must raise ValueError."""
        model = SimpleCNN()
        loaders = get_federated_dataloaders(num_clients=2, batch_size=32)
        with pytest.raises(ValueError):
            LocalTrainer(model, loaders[0], lr=0.01, epochs=0)
