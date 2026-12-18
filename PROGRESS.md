# PROGRESS.md — 学习进度与状态板

> **维护规则**：由 Agent 在每次会话结束或学生通过模块口试（Defend）后更新；禁止在未通过 Defend 时将状态改为 `DONE`。

---

## 一、当前状态

* **当前模块**：`M0｜PyTorch 工程直觉、显存账本与科研纪律`
* **当前步骤**：`Build / Break` 进行中（已完成 `M0` 约 50%：Task 1 `train_loop.py` 全部通过 + 3 组反向消融完成对质）
* **上次停在**：完成仓库与 `uv` 环境搭建；从零掌握 PyTorch Tensor/Autograd/Sequential/Optimizer/梯度累积并手写通过 `train_loop.py`（8/8 tests）；跑完 `plot_breaks.py` 三组反向消融并解释了“预测 vs 实测”反差。
* **下次 30 分钟微任务**：1 道热身复测（`nn.Linear` 维度或 3B 静态显存口算）→ 补写 1 条 `notes/failures.md` → 启动 `M0` Task 2：`vram_estimator.py`（含 `bf16`/LoRA 显存与 4090 实测）。

---

## 二、模块通关矩阵（M0 → M8）

状态标记：`[ ]` 未开始 · `[~]` 进行中 · `[x]` 已验收

| 模块 | 级别 | Map | Build | Break | Explain | Defend | 总状态 | 耗时记录 | 备注 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **M0** PyTorch 基建与显存账本 | A | [~] | [~] | [~] | [ ] | [ ] | `IN_PROGRESS` | Day 1 (~半天) | Task 1 `train_loop.py` 8/8 通过 + 3 组 Break 对质完成；待做 `vram_estimator.py`、`failures.md`、`notes.md` 与 Defend |
| **M1** Transformer / Mask / KV Cache | A | [ ] | [ ] | [ ] | [ ] | [ ] | `TODO` | - | |
| **M2** BC / ACT / Flow Matching | A+B | [ ] | [ ] | [ ] | [ ] | [ ] | `TODO` | - | |
| **M3** VLM 拼接与 LoRA | A+C | [ ] | [ ] | [ ] | [ ] | [ ] | `TODO` | - | |
| **M4** VLA 演进脉络 | C | [ ] | [ ] | [ ] | [ ] | [ ] | `TODO` | - | |
| **M5** 解剖 D3 × `π0.5` | B/C | [ ] | [ ] | [ ] | [ ] | [ ] | `TODO` | - | |
| **M6** 具身大脑诊断与错题解剖 | C | [ ] | [ ] | [ ] | [ ] | [ ] | `TODO` | - | |
| **M7** 仿真 Benchmark 与 VLM 微调 | B | [ ] | [ ] | [ ] | [ ] | [ ] | `TODO` | - | |
| **M8** Capstone 双系统与迷你论文 | 研究 | [ ] | [ ] | [ ] | [ ] | [ ] | `TODO` | - | |

---

## 三、核心论文 1-Pager 索引

| 论文 | 所属模块 | 阅读深度 | 笔记文件 | 完成日期 |
| :--- | :---: | :---: | :--- | :---: |
| *Attention Is All You Need* | M1 | 未读 | `notes/papers/transformer.md` | - |
| *ACT* | M2 | 未读 | `notes/papers/act.md` | - |
| *Diffusion Policy* | M2 | 未读 | `notes/papers/diffusion_policy.md` | - |
| *LLaVA* | M3 | 未读 | `notes/papers/llava.md` | - |
| *LoRA* | M3 | 未读 | `notes/papers/lora.md` | - |
| *SayCan* | M4 | 未读 | `notes/papers/saycan.md` | - |
| *RT-2* / *OpenVLA* | M4 | 未读 | `notes/papers/rt2_openvla.md` | - |
| *π0* | M4 | 未读 | `notes/papers/pi0.md` | - |
| *π0.5* | M4 | 未读 | `notes/papers/pi05.md` | - |
| *Gemini Robotics-ER* / *RoboBrain 2.5* / *Cosmos-Reason*（选 2） | M6 | 未读 | `notes/papers/` | - |

---

## 四、薄弱点雷达（由 Agent 在复习/口试中记录）

| 发现日期 | 模块 | 暴露的薄弱点 / 误区 | 复测状态 |
| :--- | :--- | :--- | :---: |
| 2026-12-18 | M0 | `nn.Linear(in, out)` 的 `weight`/`bias` 维度直觉（曾误把 `weight` 写反为 `(in, out)`、把 `bias` 写成 `(1, out)`，正确为 `(out, in)` 和 `(out,)`） | 待复测 |
| 2026-12-18 | M0 | 静态显存口算漏乘总参数量（算出每参数 16B 后忘记乘以 3B） | 待复测 |
| 2026-12-18 | M0 | Python 顶层测试代码污染全局作用域（误用全局 `module` 替代形参 `model`）及循环外累加变量未清零 | 已修正，待复测 |

---

## 五、租用算力（2×A100）实验审计表

> 原则：只有完成 `1×4090` 上的 `overfit sanity check` 后，才能在此登记租卡实验。

| 日期 | 模块 | 实验目的 | 是否已过 overfit 检查 | 预计时长 / 实际时长 | 关键结果 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| - | - | *（M0–M6 无需租卡）* | - | - | - |
