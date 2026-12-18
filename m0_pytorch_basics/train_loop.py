import math
import torch
import torch.nn as nn


def make_synthetic_data(
    num_samples: int, in_dim: int, out_dim: int, seed: int = 42
) -> tuple[torch.Tensor, torch.Tensor]:
    # TODO 1: 固定随机种子 (torch.manual_seed)
    torch.manual_seed(seed)
    # TODO 2: 生成输入 x，shape: (num_samples, in_dim)，float32
    x=torch.randn(num_samples,in_dim,dtype=torch.float32)
    # TODO 3: 生成随机真实参数 w_true (in_dim, out_dim) 和 b_true (out_dim,)
    #         构造可学习的回归目标 y = x @ w_true + b_true + 0.05 * 噪声，shape: (num_samples, out_dim)
    w_true=torch.randn(in_dim,out_dim,dtype=torch.float32)
    b_true=torch.randn(out_dim,dtype=torch.float32)

    noise=torch.randn(num_samples,out_dim,dtype=torch.float32)
    y=x@w_true+b_true+0.05*noise

    # TODO 4: 返回 (x, y)
    return x,y



def build_model(
    in_dim: int, hidden_dim: int, out_dim: int, seed: int = 42
) -> nn.Module:
    # TODO 1: 先固定随机种子，再建网络
    torch.manual_seed(seed)
    # TODO 2: 用 nn.Sequential 搭 2 层 MLP: Linear -> ReLU -> Linear
    module=nn.Sequential(
        nn.Linear(in_dim,hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim,out_dim)
    )
    # TODO 3: 返回 model
    return module


def train_one_step_accum(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    x: torch.Tensor,
    y: torch.Tensor,
    accum_steps: int,
    zero_grad: bool = True,       # 新增
    scale_loss: bool = True,      # 新增
) -> tuple[float, float]:

    # TODO 1: 检查能否整除，并控制梯度清零
    assert x.shape[0] % accum_steps == 0

    if zero_grad:
        optimizer.zero_grad()

    # TODO 2: 定义损失函数，切分数据
    loss_fn = nn.MSELoss()
    x_chunks = torch.chunk(x, accum_steps, dim=0)
    y_chunks = torch.chunk(y, accum_steps, dim=0)

    # TODO 3: 梯度累积
    total_loss = 0.0

    for x_mb, y_mb in zip(x_chunks, y_chunks):
        pred = model(x_mb)
        loss = loss_fn(pred, y_mb)

        # 控制是否缩放损失
        if scale_loss:
            scaled_loss = loss / accum_steps
        else:
            scaled_loss = loss

        scaled_loss.backward()

        # 无论开关状态如何，始终记录平均损失
        total_loss += loss.item() / accum_steps

    # TODO 4: 计算全局梯度范数
    total_sq = 0.0

    for p in model.parameters():
        if p.grad is not None:
            total_sq += p.grad.detach().pow(2).sum().item()

    grad_norm = total_sq ** 0.5

    # TODO 5: 更新参数
    optimizer.step()

    return float(total_loss), float(grad_norm)