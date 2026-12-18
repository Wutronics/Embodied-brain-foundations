"""Self-check test suite for M0 Task 1: m0_pytorch_basics/train_loop.py.

Run from repository root:
    uv run pytest m0_pytorch_basics/test_train_loop.py -v
"""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import pytest
import torch

# Allow importing train_loop whether pytest is run from repo root or this directory
sys.path.insert(0, str(Path(__file__).resolve().parent))

import train_loop  # noqa: E402


def _global_grad_l2_norm(model: torch.nn.Module) -> float:
    total_sq = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total_sq += p.grad.detach().float().pow(2).sum().item()
    return math.sqrt(total_sq)


def test_data_and_model_shapes() -> None:
    x1, y1 = train_loop.make_synthetic_data(num_samples=32, in_dim=7, out_dim=3, seed=123)
    x2, y2 = train_loop.make_synthetic_data(num_samples=32, in_dim=7, out_dim=3, seed=123)

    assert x1.shape == (32, 7), f"Expected x shape (32, 7), got {x1.shape}"
    assert y1.shape == (32, 3), f"Expected y shape (32, 3), got {y1.shape}"
    assert x1.dtype == torch.float32 and y1.dtype == torch.float32
    assert torch.equal(x1, x2) and torch.equal(y1, y2), "Same seed must produce identical synthetic data"

    model = train_loop.build_model(in_dim=7, hidden_dim=19, out_dim=3, seed=123)
    out = model(x1)
    assert out.shape == (32, 3), f"Expected model output shape (32, 3), got {out.shape}"


@pytest.mark.parametrize("batch_size,accum_steps", [(64, 4), (40, 8)])
@pytest.mark.parametrize("opt_name", ["sgd", "adamw"])
def test_grad_accum_matches_full_batch(batch_size: int, accum_steps: int, opt_name: str) -> None:
    x, y = train_loop.make_synthetic_data(num_samples=batch_size, in_dim=10, out_dim=4, seed=42)
    model_full = train_loop.build_model(in_dim=10, hidden_dim=32, out_dim=4, seed=42)
    model_accum = copy.deepcopy(model_full)

    if opt_name == "sgd":
        opt_full = torch.optim.SGD(model_full.parameters(), lr=0.05)
        opt_accum = torch.optim.SGD(model_accum.parameters(), lr=0.05)
    else:
        opt_full = torch.optim.AdamW(model_full.parameters(), lr=1e-2)
        opt_accum = torch.optim.AdamW(model_accum.parameters(), lr=1e-2)

    loss_full, gnorm_full = train_loop.train_one_step_accum(
        model_full, opt_full, x, y, accum_steps=1
    )
    loss_accum, gnorm_accum = train_loop.train_one_step_accum(
        model_accum, opt_accum, x, y, accum_steps=accum_steps
    )

    assert isinstance(loss_full, float) and isinstance(loss_accum, float)
    assert isinstance(gnorm_full, float) and isinstance(gnorm_accum, float)
    assert abs(loss_full - loss_accum) < 1e-4, (
        f"Mean loss mismatch: full={loss_full:.6f}, accum={loss_accum:.6f}"
    )

    expected_gnorm = _global_grad_l2_norm(model_full)
    assert abs(gnorm_full - expected_gnorm) < 1e-4, (
        f"Returned grad_norm={gnorm_full:.6f} does not match true L2 norm={expected_gnorm:.6f}"
    )
    assert abs(gnorm_full - gnorm_accum) < 1e-4, (
        f"grad_norm mismatch: full={gnorm_full:.6f}, accum={gnorm_accum:.6f}"
    )

    for (name, p_full), (_, p_accum) in zip(
        model_full.named_parameters(), model_accum.named_parameters(), strict=True
    ):
        assert p_full.grad is not None and p_accum.grad is not None, (
            f"Gradient for {name} is None after train_one_step_accum; "
            "make sure optimizer.zero_grad() is called at the START of the step."
        )
        grad_diff = (p_full.grad - p_accum.grad).abs().max().item()
        assert grad_diff < 1e-4, (
            f"Gradient mismatch on {name}: max_abs_diff={grad_diff:.6e} (limit 1e-4)"
        )
        param_diff = (p_full.detach() - p_accum.detach()).abs().max().item()
        assert param_diff < 1e-4, (
            f"Updated weight mismatch on {name}: max_abs_diff={param_diff:.6e} (limit 1e-4)"
        )


def test_zero_grad_between_steps() -> None:
    x, y = train_loop.make_synthetic_data(num_samples=32, in_dim=6, out_dim=2, seed=7)
    model = train_loop.build_model(in_dim=6, hidden_dim=16, out_dim=2, seed=7)
    # lr=0 keeps weights identical across both calls, so step-2 grads must match step-1 grads.
    opt = torch.optim.SGD(model.parameters(), lr=0.0)

    train_loop.train_one_step_accum(model, opt, x, y, accum_steps=4)
    grads_step1 = [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]
    assert len(grads_step1) > 0

    train_loop.train_one_step_accum(model, opt, x, y, accum_steps=4)
    grads_step2 = [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]

    for g1, g2 in zip(grads_step1, grads_step2, strict=True):
        diff = (g1 - g2).abs().max().item()
        assert diff < 1e-6, (
            f"Gradients changed on identical step with lr=0 (max diff={diff:.6e}); "
            "did you forget optimizer.zero_grad()?"
        )


def test_overfit_single_batch() -> None:
    x, y = train_loop.make_synthetic_data(num_samples=32, in_dim=8, out_dim=2, seed=0)
    model = train_loop.build_model(in_dim=8, hidden_dim=64, out_dim=2, seed=0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)

    first_loss, _ = train_loop.train_one_step_accum(model, opt, x, y, accum_steps=4)
    last_loss = first_loss
    for _ in range(299):
        last_loss, _ = train_loop.train_one_step_accum(model, opt, x, y, accum_steps=4)

    assert last_loss < 1e-2 and last_loss < first_loss / 50.0, (
        f"Failed to overfit 1 batch: first_loss={first_loss:.6f}, last_loss={last_loss:.6f}"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_cuda_device_alignment() -> None:
    device = torch.device("cuda")
    x, y = train_loop.make_synthetic_data(num_samples=32, in_dim=8, out_dim=2, seed=99)
    x, y = x.to(device), y.to(device)
    model = train_loop.build_model(in_dim=8, hidden_dim=32, out_dim=2, seed=99).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    loss_val, gnorm_val = train_loop.train_one_step_accum(model, opt, x, y, accum_steps=4)
    assert math.isfinite(loss_val) and math.isfinite(gnorm_val)