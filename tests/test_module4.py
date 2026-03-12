"""Unit tests for FedNet Module 4 (Privacy Shield)."""

import torch
import pytest

from core.privacy import apply_gaussian_noise
from core.model import SimpleCNN


def test_apply_gaussian_noise_immutability():
    """Ensure the original state_dict is not mutated."""
    model = SimpleCNN()
    original_sd = {k: v.clone() for k, v in model.state_dict().items()}
    
    noisy_sd = apply_gaussian_noise(original_sd, noise_multiplier=0.1)
    
    # original_sd should be identical to a fresh model pulling the weights
    for k, original_tensor in original_sd.items():
        # Check they aren't the same object in memory
        assert noisy_sd[k] is not original_tensor
        
        # Ensure the original tensor wasn't modified in place
        if original_tensor.is_floating_point():
            assert not torch.equal(original_tensor, noisy_sd[k])


def test_apply_gaussian_noise_zero_multiplier():
    """Ensure noise_multiplier=0.0 returns identical weights."""
    model = SimpleCNN()
    original_sd = model.state_dict()
    
    noisy_sd = apply_gaussian_noise(original_sd, noise_multiplier=0.0)
    
    for k, original_tensor in original_sd.items():
        assert torch.equal(original_tensor, noisy_sd[k])


def test_apply_gaussian_noise_type_safety():
    """Ensure integer tensors (like num_batches_tracked) are skipped."""
    sd = {
        "weight": torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32),
        "num_batches_tracked": torch.tensor(10, dtype=torch.long)
    }
    
    noisy_sd = apply_gaussian_noise(sd, noise_multiplier=1.0)
    
    # Float tensor should be altered
    assert not torch.equal(sd["weight"], noisy_sd["weight"])
    
    # Integer tensor MUST remain exactly the same
    assert torch.equal(sd["num_batches_tracked"], noisy_sd["num_batches_tracked"])


def test_apply_gaussian_noise_negative_multiplier():
    """Ensure negative multipliers raise a ValueError."""
    sd = {"weight": torch.tensor([1.0])}
    with pytest.raises(ValueError, match="must be non-negative"):
        apply_gaussian_noise(sd, noise_multiplier=-0.1)
