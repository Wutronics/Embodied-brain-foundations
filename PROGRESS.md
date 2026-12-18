# PROGRESS.md — 学习进度与状态板

> **维护规则**：由 Agent 在每次会话结束或学生通过模块口试（Defend）后更新；禁止在未通过 Defend 时将状态改为 `DONE`。

---

## 一、当前状态

* **当前模块**：`M0｜PyTorch 工程直觉、显存账本与科研纪律`
* **当前步骤**：`Map`（尚未开始）
* **上次停在**：仓库初始化
* **下次 30 分钟微任务**：初始化目录与 Python 环境，启动 `M0` 的 `Map` 环节。

---

## 二、模块通关矩阵（M0 → M8）

状态标记：`[ ]` 未开始 · `[~]` 进行中 · `[x]` 已验收

| 模块 | 级别 | Map | Build | Break | Explain | Defend | 总状态 | 耗时记录 | 备注 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **M0** PyTorch 基建与显存账本 | A | [ ] | [ ] | [ ] | [ ] | [ ] | `TODO` | - | |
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
| - | - | *（暂无，开始后记录）* | - |

---

## 五、租用算力（2×A100）实验审计表

> 原则：只有完成 `1×4090` 上的 `overfit sanity check` 后，才能在此登记租卡实验。

| 日期 | 模块 | 实验目的 | 是否已过 overfit 检查 | 预计时长 / 实际时长 | 关键结果 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| - | - | *（M0–M6 无需租卡）* | - | - | - |
