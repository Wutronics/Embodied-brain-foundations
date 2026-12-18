"""Peripheral Break-experiment runner & plotter for M0 Task 1.

Calls the student's functions in m0_pytorch_basics/train_loop.py to run the
three M0 Break experiments and save comparison plots to:
    m0_pytorch_basics/outputs/m0_breaks.png

Run from repository root:
    uv run python m0_pytorch_basics/plot_breaks.py
"""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_loop  # noqa: E402


def _param_diff_l2(m1: torch.nn.Module, m2: torch.nn.Module) -> float:
    total_sq = 0.0
    for p1, p2 in zip(m1.parameters(), m2.parameters(), strict=True):
        total_sq += (p1.detach() - p2.detach()).pow(2).sum().item()
    return math.sqrt(total_sq)


def _run_trajectory(
    base_model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    opt_cls: type[torch.optim.Optimizer],
    lr: float,
    steps: int,
    accum_steps: int,
    zero_grad: bool = True,
    scale_loss: bool = True,
) -> tuple[list[float], list[float], float]:
    model = copy.deepcopy(base_model)
    init_snapshot = copy.deepcopy(base_model)
    opt = opt_cls(model.parameters(), lr=lr)

    losses: list[float] = []
    gnorms: list[float] = []
    step1_delta_w = 0.0

    for step in range(steps):
        loss, gnorm = train_loop.train_one_step_accum(
            model,
            opt,
            x,
            y,
            accum_steps=accum_steps,
            zero_grad=zero_grad,
            scale_loss=scale_loss,
        )
        losses.append(loss)
        gnorms.append(gnorm)
        if step == 0:
            step1_delta_w = _param_diff_l2(model, init_snapshot)
        if not (math.isfinite(loss) and math.isfinite(gnorm)):
            break

    return losses, gnorms, step1_delta_w


def main() -> None:
    x, y = train_loop.make_synthetic_data(num_samples=64, in_dim=10, out_dim=4, seed=42)
    base_model = train_loop.build_model(in_dim=10, hidden_dim=32, out_dim=4, seed=42)
    accum_steps = 4

    # --- Break 1: zero_grad=True vs False (SGD, lr=0.05, 40 steps) ---
    b1_ok_loss, b1_ok_gn, _ = _run_trajectory(
        base_model, x, y, torch.optim.SGD, lr=0.05, steps=40, accum_steps=accum_steps, zero_grad=True
    )
    b1_bad_loss, b1_bad_gn, _ = _run_trajectory(
        base_model, x, y, torch.optim.SGD, lr=0.05, steps=40, accum_steps=accum_steps, zero_grad=False
    )

    print("=== Break 1: 去掉 optimizer.zero_grad() (SGD, lr=0.05, 40 steps) ===")
    print(f"Baseline   -> step 1 loss={b1_ok_loss[0]:.3f}, step 5={b1_ok_loss[4]:.3f}, step 40={b1_ok_loss[-1]:.3f} | max grad_norm={max(b1_ok_gn):.2f}")
    print(f"No zero_grad -> steps ran={len(b1_bad_loss)}, step 1 loss={b1_bad_loss[0]:.3f}, step 5={b1_bad_loss[min(4, len(b1_bad_loss)-1)]:.3f}, last={b1_bad_loss[-1]:.3f} | max grad_norm={max(b1_bad_gn):.2f}")

    # --- Break 2: scale_loss=True vs False (SGD vs AdamW, accum_steps=4, 30 steps) ---
    sgd_ok_loss, sgd_ok_gn, sgd_ok_dw = _run_trajectory(
        base_model, x, y, torch.optim.SGD, lr=0.05, steps=30, accum_steps=accum_steps, scale_loss=True
    )
    sgd_bad_loss, sgd_bad_gn, sgd_bad_dw = _run_trajectory(
        base_model, x, y, torch.optim.SGD, lr=0.05, steps=30, accum_steps=accum_steps, scale_loss=False
    )
    adam_ok_loss, adam_ok_gn, adam_ok_dw = _run_trajectory(
        base_model, x, y, torch.optim.AdamW, lr=1e-2, steps=30, accum_steps=accum_steps, scale_loss=True
    )
    adam_bad_loss, adam_bad_gn, adam_bad_dw = _run_trajectory(
        base_model, x, y, torch.optim.AdamW, lr=1e-2, steps=30, accum_steps=accum_steps, scale_loss=False
    )

    print("\n=== Break 2: 梯度累积不除以 accum_steps=4 (Step 1 实测倍率) ===")
    print(
        f"SGD   -> grad_norm 倍率: {sgd_bad_gn[0] / sgd_ok_gn[0]:.2f}x "
        f"({sgd_ok_gn[0]:.3f} -> {sgd_bad_gn[0]:.3f}) | "
        f"参数更新量 ||Δw|| 倍率: {sgd_bad_dw / sgd_ok_dw:.2f}x"
    )
    print(
        f"AdamW -> grad_norm 倍率: {adam_bad_gn[0] / adam_ok_gn[0]:.2f}x "
        f"({adam_ok_gn[0]:.3f} -> {adam_bad_gn[0]:.3f}) | "
        f"参数更新量 ||Δw|| 倍率: {adam_bad_dw / adam_ok_dw:.2f}x"
    )
    print(
        f"Step 30 loss 对比 -> SGD: {sgd_ok_loss[-1]:.4f} vs {sgd_bad_loss[-1]:.4f} | "
        f"AdamW: {adam_ok_loss[-1]:.4f} vs {adam_bad_loss[-1]:.4f}"
    )

    # --- Break 3: lr x 100 (SGD lr=0.05 vs lr=5.0, 15 steps) ---
    b3_ok_loss, b3_ok_gn, _ = _run_trajectory(
        base_model, x, y, torch.optim.SGD, lr=0.05, steps=15, accum_steps=accum_steps
    )
    b3_bad_loss, b3_bad_gn, _ = _run_trajectory(
        base_model, x, y, torch.optim.SGD, lr=5.0, steps=15, accum_steps=accum_steps
    )

    print("\n=== Break 3: 学习率放大 100 倍 (SGD lr=0.05 vs lr=5.0) ===")
    for i, (l_val, g_val) in enumerate(zip(b3_bad_loss[:8], b3_bad_gn[:8], strict=True), start=1):
        print(f"  step {i:2d}: loss={l_val:.4e}, grad_norm={g_val:.4e}")

    # --- Plot ---
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "m0_breaks.png"

    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))

    # Col 1: Break 1
    axes[0, 0].plot(b1_ok_loss, label="zero_grad=True")
    axes[0, 0].plot(b1_bad_loss, label="zero_grad=False")
    axes[0, 0].set_title("Break 1: Loss (No zero_grad)")
    axes[0, 0].set_yscale("log")
    axes[0, 0].legend()

    axes[1, 0].plot(b1_ok_gn, label="zero_grad=True")
    axes[1, 0].plot(b1_bad_gn, label="zero_grad=False")
    axes[1, 0].set_title("Break 1: grad_norm")
    axes[1, 0].set_yscale("log")
    axes[1, 0].legend()

    # Col 2: Break 2 (SGD & AdamW)
    axes[0, 1].plot(sgd_ok_loss, label="SGD scaled")
    axes[0, 1].plot(sgd_bad_loss, "--", label="SGD unscaled")
    axes[0, 1].plot(adam_ok_loss, label="AdamW scaled")
    axes[0, 1].plot(adam_bad_loss, "--", label="AdamW unscaled")
    axes[0, 1].set_title("Break 2: Loss (No / accum_steps)")
    axes[0, 1].set_yscale("log")
    axes[0, 1].legend(fontsize=8)

    axes[1, 1].plot(sgd_ok_gn, label="SGD scaled")
    axes[1, 1].plot(sgd_bad_gn, "--", label="SGD unscaled")
    axes[1, 1].plot(adam_ok_gn, label="AdamW scaled")
    axes[1, 1].plot(adam_bad_gn, "--", label="AdamW unscaled")
    axes[1, 1].set_title("Break 2: grad_norm")
    axes[1, 1].set_yscale("log")
    axes[1, 1].legend(fontsize=8)

    # Col 3: Break 3
    axes[0, 2].plot(b3_ok_loss, label="lr=0.05")
    axes[0, 2].plot(b3_bad_loss, "o-", label="lr=5.0 (100x)")
    axes[0, 2].set_title("Break 3: Loss (100x LR)")
    axes[0, 2].set_yscale("log")
    axes[0, 2].legend()

    axes[1, 2].plot(b3_ok_gn, label="lr=0.05")
    axes[1, 2].plot(b3_bad_gn, "o-", label="lr=5.0 (100x)")
    axes[1, 2].set_title("Break 3: grad_norm (100x LR)")
    axes[1, 2].set_yscale("log")
    axes[1, 2].legend()

    for ax in axes.flat:
        ax.set_xlabel("Step")
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    print(f"\nSaved figure to: {out_path}")


if __name__ == "__main__":
    main()
