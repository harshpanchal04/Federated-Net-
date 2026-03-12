"""Verification suite for FedNet Module 2: Local FedAvg Simulator.

Tests cover:
1. Aggregator — identity averaging, arithmetic-mean correctness.
2. Evaluator — return types and value ranges.
3. simulate_poc.py — end-to-end subprocess execution.

Run with:
    python -m pytest tests/test_module2.py -v
"""

from __future__ import annotations

import copy
import subprocess
import sys
from typing import Dict, List, Tuple

import pytest
import torch

from core.aggregator import federated_average
from core.data_loader import get_federated_dataloaders, get_test_dataloader
from core.evaluator import GlobalEvaluator
from core.model import SimpleCNN


# ═══════════════════════════════════════════════════════════════════════════ #
#  1. AGGREGATOR TESTS                                                      #
# ═══════════════════════════════════════════════════════════════════════════ #

class TestFederatedAverage:
    """Validate the FedAvg aggregation function."""

    def test_identity_averaging(self) -> None:
        """Averaging a single state dict must return an identical copy."""
        model: SimpleCNN = SimpleCNN()
        sd: Dict[str, torch.Tensor] = model.state_dict()
        averaged: Dict[str, torch.Tensor] = federated_average([sd])
        for key in sd:
            assert torch.allclose(averaged[key].float(), sd[key].float()), (
                f"Key '{key}' differs after identity averaging"
            )

    def test_duplicate_averaging(self) -> None:
        """Averaging N copies of the same dict must return the same dict."""
        model: SimpleCNN = SimpleCNN()
        sd: Dict[str, torch.Tensor] = model.state_dict()
        copies: List[Dict[str, torch.Tensor]] = [
            copy.deepcopy(sd) for _ in range(5)
        ]
        averaged: Dict[str, torch.Tensor] = federated_average(copies)
        for key in sd:
            assert torch.allclose(averaged[key].float(), sd[key].float()), (
                f"Key '{key}' differs after duplicate averaging"
            )

    def test_arithmetic_mean(self) -> None:
        """Averaging two known dicts must return element-wise means."""
        sd_a: Dict[str, torch.Tensor] = {
            "w": torch.tensor([1.0, 2.0, 3.0]),
            "b": torch.tensor([10.0]),
        }
        sd_b: Dict[str, torch.Tensor] = {
            "w": torch.tensor([5.0, 6.0, 7.0]),
            "b": torch.tensor([20.0]),
        }
        averaged: Dict[str, torch.Tensor] = federated_average([sd_a, sd_b])
        assert torch.allclose(averaged["w"], torch.tensor([3.0, 4.0, 5.0]))
        assert torch.allclose(averaged["b"], torch.tensor([15.0]))

    def test_returns_correct_keys(self) -> None:
        """Returned dict must have the same keys as the inputs."""
        model: SimpleCNN = SimpleCNN()
        sd: Dict[str, torch.Tensor] = model.state_dict()
        averaged: Dict[str, torch.Tensor] = federated_average([sd, sd])
        assert set(averaged.keys()) == set(sd.keys())

    def test_empty_input_raises(self) -> None:
        """An empty list must raise ValueError."""
        with pytest.raises(ValueError):
            federated_average([])


# ═══════════════════════════════════════════════════════════════════════════ #
#  2. EVALUATOR TESTS                                                       #
# ═══════════════════════════════════════════════════════════════════════════ #

class TestGlobalEvaluator:
    """Validate the global evaluation loop."""

    @pytest.fixture()
    def evaluator(self) -> GlobalEvaluator:
        """Return an evaluator bound to a fresh model and the test set."""
        model: SimpleCNN = SimpleCNN()
        test_loader = get_test_dataloader(batch_size=256)
        return GlobalEvaluator(model, test_loader)

    def test_return_types(self, evaluator: GlobalEvaluator) -> None:
        """evaluate() must return a (float, float) tuple."""
        result: Tuple[float, float] = evaluator.evaluate()
        assert isinstance(result, tuple) and len(result) == 2
        accuracy, avg_loss = result
        assert isinstance(accuracy, float)
        assert isinstance(avg_loss, float)

    def test_accuracy_range(self, evaluator: GlobalEvaluator) -> None:
        """Accuracy must lie in [0, 1]."""
        accuracy, _ = evaluator.evaluate()
        assert 0.0 <= accuracy <= 1.0

    def test_loss_non_negative(self, evaluator: GlobalEvaluator) -> None:
        """Average cross-entropy loss must be non-negative."""
        _, avg_loss = evaluator.evaluate()
        assert avg_loss >= 0.0


# ═══════════════════════════════════════════════════════════════════════════ #
#  3. END-TO-END SIMULATION TEST                                            #
# ═══════════════════════════════════════════════════════════════════════════ #

class TestSimulatePoc:
    """Validate the PoC simulation script runs successfully."""

    def test_script_exits_zero(self) -> None:
        """simulate_poc.py must exit with code 0 and print accuracy."""
        result = subprocess.run(
            [sys.executable, "scripts/simulate_poc.py"],
            capture_output=True,
            text=True,
            timeout=600,  # generous timeout for CPU-only training
        )
        assert result.returncode == 0, (
            f"Script failed with:\nSTDERR: {result.stderr[-500:]}"
        )
        # The summary table should contain "Accuracy" header
        assert "Accuracy" in result.stdout or "accuracy" in result.stderr.lower(), (
            "Expected accuracy output not found in script output"
        )
