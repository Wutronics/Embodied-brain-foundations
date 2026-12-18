# 具身智能大脑（Embodied Brain）科研入门手册

> **核心理念**：沿着“痛点 → 解决方案”的真实演进脉络，通过**分级复现**和**亲手写最小原型**把地基打穿，再自然过渡到**具身大脑（System 2）**的诊断、微调、闭环仿真与完整消融实验。  
> **节奏原则**：**过关制，而非打卡制。** 下文标注的周期仅为参考（总计约 10–16 周，正好横跨寒假与毕业学期）；某一关没吃透，宁可多花 3 天，也绝不跳过验收。

---

## 一、仓库初始化与目录结构

建议新建一个独立目录（例如 `embodied-brain-foundations`）并托管到 GitHub（**注意：不要提交大模型权重、大数据集、大视频或任何本地绝对路径/密钥**）：

```text
embodied-brain-foundations/
├── AGENTS.md                 # Agent 严格导师契约（必须保留在根目录）
├── HANDBOOK.md               # 本手册
├── PROGRESS.md               # 活体进度表、薄弱点雷达与算力账本
├── .gitignore                # 忽略 checkpoints/、data/、*.pt、*.safetensors、*.mp4 等
├── notes/
│   ├── papers/               # 每篇核心论文的 1-Pager 笔记
│   └── failures.md           # 失败与 Bug 博物馆（比成功笔记更值钱）
├── m0_pytorch_basics/
├── m1_transformer_kvcache/
├── m2_bc_act_flowmatching/
├── m3_vlm_lora/
├── m4_vla_lineage/
├── m5_dissect_pi05/
├── m6_brain_eval_errors/
├── m7_vlm_ft_and_sim/
└── m8_capstone_dual_system/
```

*(如果使用的 Agent 工具默认读取 `CLAUDE.md` 或 `.cursorrules`，可以把 `AGENTS.md` 复制或软链接过去。)*

### 每次开新会话的启动提示词（直接复制）
```text
请先阅读仓库里的 AGENTS.md、HANDBOOK.md 和 PROGRESS.md，严格按照 AGENTS.md 的导师规则执行（禁止代写核心代码、执行四级提示阶梯、每次只推进一步）。
请总结我当前的进度，出 1 道热身回顾题，然后告诉我今天这一个小步要做什么。
```

---

## 二、核心方法论：怎么学才算“真正扎实”？

### 1. 分级复现（拒绝盲目克隆 10 个老仓库）
* **A 级（极简手写）**：抛开大仓库，用纯 PyTorch 写 30–150 行玩具代码，在合成数据/2D 场景上亲眼验证原理。*含金量最高。*
* **B 级（统一框架对照）**：只在一个现代框架（如 `LeRobot`）和统一仿真（如 `PushT` / `LIBERO`）上跑通，**只对比模型核心代码的差异**，避开环境地狱。
* **C 级（只读思想 + 推理/LoRA）**：大模型/VLA/世界模型的壁垒是百卡预训练，绝不从头复现；精读思想，在 4090 上用开源权重跑推理、做错题分析或小规模 LoRA。

### 2. 每个模块的五步通关闭环
1. **Map（建立直觉）**：用 1–2 个精选资料搞懂“为了解决什么痛点，才发明这个东西”。
2. **Build（亲手实现）**：自己敲完标记为 `[学生核心实现]` 的代码，用 Agent 编写的自检脚本验收。
3. **Break（反向消融）**：故意删掉或改坏 1–2 个核心设计——**先写下预测，再跑实验对比**。
4. **Explain（费曼输出）**：在当前模块建 `notes.md`，**用自己的大白话**写清数据流、Tensor Shape 与 Loss（严禁复制粘贴论文或 AI 原话）。
5. **Defend（口试通关）**：接受 Agent 的 3–5 道考官追问（含反事实题），全部过关才在 `PROGRESS.md` 打勾。

### 3. 三遍读论文法（不要硬啃满屏公式）
* **第 1 遍（5–10 分钟）**：只看 Title、Abstract、图 1/图 2，搞清输入、输出、解决什么问题。
* **第 2 遍（30 分钟）**：先看 1 篇高质量图解/视频建立直觉，再扫 Introduction 和主实验结论。
* **第 3 遍（按需）**：只精读你真要改或复现的那一节 Method；其余证明与工程细节先跳。
* **读完必做**：在 `notes/papers/` 下填 1 份 **1-Pager**（见附录）。

### 4. 科研实验五条铁律
* 固定 `seed`，所有实验保留完整超参配置；
* **先过拟合 1 个 batch（或 10–20 条样本）**，loss 降不到接近 0 绝不开始正式训练；
* 每次只改 **1 个变量**（控制变量）；
* **按 episode/场景切分验证集**，绝不把同一条轨迹的相邻帧随机拆进训练和验证；归一化统计量只用训练集计算；
* **`1×4090` 永远负责写代码、debug、overfit 和评测；`2×A100` 只用来跑已经验证无误的正式训练。**

---

## 三、总览地图（M0 → M8）

| 阶段 | 模块 | 复现级别 | 核心产出 | 参考周期 | 所需算力 |
| :--- | :--- | :---: | :--- | :---: | :---: |
| Phase 0 | **M0** PyTorch 基建与显存账本 | A | 手写训练循环 + 显存估算器 | 3–5 天 | 1×4090 |
| Phase 1 | **M1** Transformer、Mask 与 KV Cache | A | ~120 行手写 MHA/Block + 因果/Prefix Mask | 1 周 | 1×4090 |
| Phase 1 | **M2** BC、ACT 与 Flow Matching | A + B | 2D 分叉路径 Flow Matching vs MSE + PushT 对照 | 1–1.5 周 | 1×4090 |
| Phase 1 | **M3** VLM 拼接原理与 LoRA | A + C | 25 行 `LoRALinear` + 40 行 Mini-VLM 拼装 | 4–6 天 | 1×4090 |
| Phase 2 | **M4** VLA 演进（SayCan → RT-2 → π0/π0.5） | C | 4 篇 1-Pager + 离散量化误差小脚本 | 4–6 天 | CPU |
| Phase 2 | **M5** 彻底解剖你的 D3 × `π0.5` | B / C | 张量流程图 + 离线开环评测脚本 + 遮挡/指令消融 | 1–1.5 周 | 1×4090 |
| Phase 3 | **M6** 具身大脑（System 2）诊断与错题分析 | C | 开源 VLM 评测 + 100 条人工错题分类报告 | 1–1.5 周 | 1×4090 |
| Phase 3 | **M7** 仿真 Benchmark 与 VLM LoRA 微调 | B | `LIBERO` 闭环跑通 + 一次完整 VLM LoRA 对比 | 1.5–2 周 | 1×4090（可选 2×A100） |
| Phase 3 | **M8** Capstone：最小双系统与迷你论文 | 研究 | 双系统闭环 + 消融表 + 4–6 页技术报告 | 3–4+ 周 | 1×4090 + 2×A100 |

---

## 四、逐模块详细关卡

### M0｜PyTorch 工程直觉、显存账本与科研纪律（A 级）
* **学习目标**：摆脱“会调 API 但不懂训练开销和梯度流”的状态，建立大模型时代的工程手感。
* **核心概念**：广播与 `einsum`、`autograd`、`bf16` 混合精度、梯度累积（gradient accumulation）、显存四大块（权重 + 梯度 + 优化器状态 + 激活值）、gradient checkpointing、`overfit 1 batch`。
* **资料**：PyTorch 官方 *Autograd* 与 *AMP* 快速指南。
* **`[学生核心实现]`**
  1. `train_loop.py`：在合成回归任务上手写 60 行训练循环，实现手动梯度累积，并与真实大 batch 的单步梯度对比（误差应 `< 1e-4`）。
  2. `vram_estimator.py`：写一个函数，输入参数量、精度（`fp32`/`bf16`）、优化器（SGD/AdamW）、是否 LoRA，估算静态显存；在 4090 上建一个中等 MLP/Linear 堆叠，用 `torch.cuda.max_memory_allocated()` 实测对比。
* **反向消融（Break）**：
  * 故意注释掉 `optimizer.zero_grad()`；
  * 梯度累积时故意不除以 `accum_steps`；
  * 学习率放大 100 倍观察 `grad_norm` 变化。
* **通关 Gate**：能 30 秒口算 3B 模型在 `bf16` + AdamW 下全参 vs LoRA 的静态显存量级，并解释为什么 4090（24GB）训不下 3B 全参却能轻松跑动小 rank LoRA。

---

### M1｜Transformer、Attention Mask 与 KV Cache（A 级）
* **学习目标**：彻底打通所有现代 VLM 和 VLA 的共同底层语言。
* **核心概念**：Token 与 Embedding、Q/K/V 加权查字典、缩放因子 `1/sqrt(d_k)`、Multi-Head、Residual + LayerNorm/RMSNorm、**Causal Mask vs Prefix-LM Mask**（`π0.5` 核心！）、**KV Cache** 加速原理、RoPE 位置编码直觉。
* **资料**：
  * 3Blue1Brown《深度学习》Transformer / Attention 系列视频；
  * Andrej Karpathy《Let's build GPT: from scratch, in code, spelled out》；
  * 论文：*Attention Is All You Need*（三遍法前两遍 + 第 3.2 节）。
* **`[学生核心实现]`**
  1. `attention.py`：纯 PyTorch 手写 `MultiHeadAttention`（约 50 行），支持外部传入任意 `attn_mask` 以及 `past_kv` 缓存。
  2. `mini_gpt.py`：拼出 2 层 `TransformerBlock`（约 70 行），在一个极简序列任务（如“把输入数字串反转”或极小字符集）上训通自回归生成。
  3. 用 Agent 提供的 `test_attention.py` 验证：开启/关闭 KV Cache 的逐 token 输出误差 `< 1e-4`；Causal Mask 确实阻断了未来 token 的梯度。
* **反向消融（Break）**：
  * 去掉 Causal Mask，看训练 loss 和真实自回归推理的巨大落差（“泄题”）；
  * 去掉 `1/sqrt(d_k)`（调大 `d_k`），观察 softmax 权重分布与梯度大小；
  * 实现一个 **Prefix-LM Mask**（前 10 个 token 互相可见，后 5 个 token 只看前 10 个和自己），画出 `15×15` 热力图。
* **通关 Gate**：能徒手画出 `π0.5` 里“大脑（图像+文本）+ 小脑（50 步动作）”的双向/单向 mask 分块图，并说明为什么推理 10 步去噪时大脑只需算 1 次。

---

### M2｜BC 的痛点、ACT 与 Flow Matching（A + B 级）
* **学习目标**：亲眼看见“为什么普通 MSE 在机器人上会撞墙”，并手写 `π0.5` 动作专家的核心生成算法。
* **核心概念**：行为克隆（BC）误差累积、**Action Chunking**（`chunk_size` vs `n_action_steps`）、**多模态平均灾难**、Diffusion 与 Flow Matching 的直觉关系（线性插值 + 速度场预测 + Euler ODE 积分，注意不同代码库时间 `t` 的方向约定）、`mean-std` vs `quantile` 归一化、Beta 时间采样直觉、旋转表示（欧拉角 vs 四元数 vs Rot6D 概念）。
* **资料**：
  * *Diffusion Policy* 与 *ACT* 的图解/视频 + 论文 1-Pager；
  * Flow Matching 入门图解（只需掌握 Rectified Flow / 直线插值速度场直觉，不必先啃测度论）。
* **`[学生核心实现]`（A 级，完全不用机器人）**
  1. `toy_mse_vs_fm.py`：构造一个 **2D 分叉数据集**（例如从原点出发，50% 概率走向左上 `(−1, 1)`，50% 概率走向右上 `(1, 1)`，中间 `(0, 0.8)` 是“障碍物”）：
     * 先写 3 层 MLP + MSE 回归，画图看预测点是否落在“障碍物”上；
     * 再写 3 层 MLP 的条件 **Flow Matching**（输入 `[x_t, t, cond]`，预测速度场 `v`，推理用 `N` 步 Euler 积分），画出采样点从纯高斯噪声逐步分裂到左右两个目标的过程！
  2. `norm_check.py`：自己实现 `quantile (q01, q99)` 归一化与反归一化，验证含极端离群值时它和 `mean-std` 的差异。
* **反向消融（Break）**：
  * Flow Matching 采样步数 `N = 1, 2, 5, 10, 50` 对比（看清步数太少会发生什么）；
  * 故意把输入中的 `t` 置零（不告诉网络当前在去噪的第几步）；
  * 把 2D 数据放大 1000 倍且不做归一化，观察训练稳定性。
* **统一框架对照（B 级，推荐）**：
  * 用 `LeRobot` 在 `PushT` 仿真上跑通 `ACT` 或 `Diffusion Policy` 的小规模示例（可先用少量 step 验证），横向对照二者 `model` 代码，并测试 `n_action_steps = 1` vs `8` vs `16` 的轨迹流畅度。
* **通关 Gate**：能把 `toy_mse_vs_fm.py` 里的 `x_t`、`t`、`v`、`N` 一一对应到 `π0.5` 的 `[50, 32]` 动作专家里。

---

### M3｜VLM 拼接原理与 LoRA 高效微调（A + C 级）
* **学习目标**：彻底破除对“多模态大模型”和“LoRA”的神秘感。
* **核心概念**：ViT Patchify（如 `224×224` 切 `14×14` patch → `256` tokens）、Projector 投影对齐、`torch.cat([img_tokens, text_tokens], dim=1)`、**Label Masking（`-100`）**、Tokenizer 与 special tokens、LoRA 公式 `W + (alpha / r) * (B @ A)`、`target_modules`、`B` 零初始化原因。
* **资料**：
  * *LLaVA*（Visual Instruction Tuning）论文 1-Pager；
  * *LoRA* 论文 1-Pager；
  * *PaliGemma* 架构简介（SigLIP + Gemma）。
* **`[学生核心实现]`（A 级）**
  1. `lora.py`：手写 ~25 行 `LoRALinear`，替换 M1 模型中的线性层，验证：初始化瞬间与原层输出完全一致（差 `< 1e-6`）；冻结 `W` 后只有 `A, B` 有梯度；打印可训练参数占比。
  2. `mini_vlm.py`：手写 ~40 行极简 VLM 拼装（用 `Conv2d(3, D, kernel_size=16, stride=16)` 模拟 patchify → flatten → `Linear` projector → 与文本 embedding 拼接 → 送入 M1 的 Transformer），正确构造 **image + prompt 位置全为 `-100`** 的 label，跑通 `CrossEntropyLoss`。
* **反向消融（Break）**：
  * 把 LoRA 的 `B` 改成随机高斯初始化，看初始 loss 是否暴涨；
  * 去掉 label 里的 `-100`（连图像 token 位置一起算交叉熵），解释这在物理/语义上错在哪；
  * 对比 `r = 1, 8, 64` 的参数量与表达力。
* **通关 Gate**：打开任意一个 `adapter_config.json`，你能逐行解释每个字段的含义。

---

### M4｜VLA 演进脉络：从 SayCan 到 RT-2 到 `π0 / π0.5`（C 级）
* **学习目标**：建立“为什么今天会是双系统 + 连续动作专家”的全局历史观，不盲从新词。
* **精读清单（每篇写 1 份 1-Pager）**：
  1. *SayCan*（LLM + 预定义技能库 + 价值函数）
  2. *RT-2* 或 *OpenVLA*（把动作离散化成 LLM 文本 token）
  3. *π0*（PaliGemma + Flow Matching Action Expert）
  4. *π0.5*（异构共训、状态文本化、开放世界泛化与分层子任务）
* **`[学生核心实现]`（极小脚本）**：
  * `action_quantization.py`（~20 行）：生成一条光滑 8 维正弦/机械臂轨迹，做 `256-bin` 离散量化再反量化，计算最大关节角误差（换算成角度制），直观感受离散化的精度与序列长度代价。
* **核心产出**：在 `m4_vla_lineage/notes.md` 画一张 4 代对比表（输入、动作输出、频率、泛化能力、核心瓶颈）。
* **通关 Gate**：能用 3 条扎实理由回答“为什么 `π0.5` 不像 OpenVLA 那样直接让 LLM 输出离散动作 token？”，以及“为什么暴力全参微调 VLM 容易导致语义退化？”

---

### M5｜灵魂归位：彻底解剖你的 D3 × `π0.5`（B / C 级）
* **学习目标**：把以前 AI 代工的整个真机项目彻底变成自己的“白盒资产”。  
  *(安全提醒：对原 D3 仓库**一律只读引用**，本模块**完全离线**，不连真机、不改安全限位。)*
* **`[学生核心实现]`**
  1. **源码单步追踪**：用 debugger 或 `print(shape)` 跑通 `LeRobot` 中 `modeling_pi05.py` 与 `pi05` 预处理的 1 个 batch，画出从 `480×640` 图像 + 8 维 `state` + 字符串 prompt 到 `[50, 8]` 动作的完整 Tensor Shape 图；确认 `state` 离散化成文本后长什么样。
  2. `offline_eval.py`（~80 行）：独立加载你原项目的多个 checkpoint（如 `005000`、`015000`、`030000`），在留出的验证集 episode 上跑**完整 50 步 chunk** 推理（不截断为 1 步），统计全量 MAE/RMSE，并用可视化脚本画出 **8 维预测曲线 vs Ground-Truth 曲线**。
  3. **100 步诊断小实验**（输出仅放本仓库临时忽略目录）：测试不同 `batch_size` 和 `peft.r` 的显存与吞吐，核对 M0 的显存账本；检查并剔除无关特征（如数采附带的 `joystick`/`button`）。
* **反向消融（Break，仅离线！——极经典诊断实验）**：
  * 把 `first_person` 图像全部置黑，再推理；
  * 把 `right_wrist` 图像全部置黑，再推理；
  * 把 prompt 改成完全无关的指令（如 `"Pick up the red apple"`），再推理；
  * **判断**：如果涂黑相机后预测曲线几乎不变，说明模型其实在“背关节轨迹（proprioception shortcut）”，而非真正看图做决策！
* **通关 Gate**：能指出你原 `π0.5` 训练与评测流程中至少 **3 个真实缺陷**，并给出如果租用 `2×A100` 时的具体改进方案。

---

### M6｜正式进入主战场：具身大脑（System 2）诊断与错题解剖（C 级）
* **学习目标**：从“懂策略”跨入“懂具身大脑”，学会像一线研究者一样从错题里找 research problem。
* **核心概念**：3D 空间与度量感知、多视角/遮挡推理、Affordance & Pointing（2D/3D）、Visual Trace（视觉轨迹）、进度/价值估计（Dense Value / Progress）、成功判定与失败恢复。
* **精读清单（选 2 篇写 1-Pager）**：
  * *Gemini Robotics-ER*（双系统大脑定位与能力边界）；
  * *RoboBrain 2.0 / 2.5*（开源具身大脑、空间/时序与密集价值估计）；
  * *Cosmos-Reason*（物理常识推理与视频 critic/reward）。
* **动手任务（`1×4090`）**：
  1. 部署 1 个 3B–7B 级开源 VLM 或具身大脑（如 `Qwen3-VL` 中小尺寸或 `RoboBrain 2.5` 3B/7B）；
  2. 在 `ERQA` 或 `VSI-Bench` 的子集（或你额外拍的 50 张真实桌面场景图）上跑推理；
  3. **人工精读 100 条错题**，在 `error_taxonomy.md` 中做定量归类（例如：左右/前后关系错、深度/距离估计错、遮挡错、任务完成状态误判、指点偏移、语言幻觉），每类附 2–3 个典型可视化案例。
* **通关 Gate**：基于你的错题分布，提出 **2 个具体、可验证的科研改进假设**（拒绝“扩大参数量/多加数据”这类废话）。

---

### M7｜仿真 Benchmark 与一次完整的 VLM LoRA 微调（B 级）
* **学习目标**：掌握做具身大脑实验的两件标配武器——**闭环仿真评测**与**VLM 有控变量微调**。
* **任务 1：搭起第一个公开仿真 Benchmark**
  * 优先选用你**未来导师课题组的主力仿真器**；若暂未确定，推荐 `LIBERO`（和 `LeRobot` 生态衔接顺、自带现成示教集、含长程子集 `LIBERO-Long`）。
  * 跑通：环境加载 → 读取并可视化自带示教轨迹 → 跑通 1 个现成开源策略的闭环 rollout（多 seed 统计成功率）。
* **任务 2：完成一次规范的 VLM 具身 LoRA 微调**
  * 选一个小规模公开数据集（空间指点、子任务拆解或成功/进度判定，几百到几千条即可）。
  * **第一步（`1×4090`）**：过拟合 16 条样本，核对 label mask、loss、解码格式。
  * **第二步（`1×4090` 或租用 `2×A100`）**：跑一次 `Base vs LoRA` 的正式对比实验，在留出验证集和 M6 错题子集上分别报告指标。
  * *重要检查*：同时抽测 50 道通用图文/常识题，检查是否发生了**灾难性遗忘**！
* **通关 Gate**：租用 A100 前先提交一份预算单（显存、预计耗时、费用、对比表格），正式训练一次跑通且无因低级 bug 返工。

---

### M8｜Capstone：最小双系统闭环 + 迷你论文（科研实战）
* **学习目标**：在研究生入学前（建议直接结合**本科毕设**或未来导师课题），完整走通“提出假设 → 搭建系统 → 控变量消融 → 分析失败 → 撰写报告”的全流程科研闭环。
* **三条推荐选题（结合你的强项与算力，任选其一）**：
  1. **方向 A（RL 背景）**：用轻量具身 VLM 做**任务进度估计 / 失败检测器 / Critic**，触发双系统重规划，或用于小规模离线/在线 RL 后训练（参考 `π*0.6` / RECAP 或常见 VLA-RL 思路）。
  2. **方向 B（嵌入式/系统背景）**：系统研究**大脑 → 小脑的中间表征接口**（纯文本子任务 vs 2D pointing vs 视觉 trace）与**异步调用频率/延迟**对长程任务成功率及抗扰动恢复率的影响。
  3. **方向 C（机械/3D 几何背景）**：结合深度图/相机位姿投影，给轻量 VLM 注入**低成本 3D 空间先验**，提升其在 3D pointing/affordance 或下游策略 OOD 视角/物体上的泛化。
* **最终交付物**：
  * 干净、可一键复现的评测代码与 README；
  * 至少 **1 张主结果表**（含 baseline 对比、多 seed、OOD 泛化）+ **1 张消融实验表** + **失败案例分析**；
  * 1 篇 **4–6 页迷你技术报告/论文**（Abstract / Intro / Method / Experiments / Limitations）。

---

## 五、附录：可直接复用的模板与清单

### 附录 A：论文 1-Pager 笔记模板（放入 `notes/papers/<name>.md`）
```markdown
# <论文标题>（<年份> / <机构>）

- **链接/代码**：
- **阅读深度**：第 1 遍 / 第 2 遍 / 第 3 遍
- **一句话总结**：

## 1. 它要解决什么具体痛点？（上一代怎么坏的？）
## 2. 核心 Idea（限 3 条以内，不许抄摘要）
## 3. 输入、输出与训练目标（Loss / 数据 / 算力）
## 4. 最关键的实验与消融（哪个对比最能证明它有效？）
## 5. 局限与我怀疑的地方（假设我是审稿人，我会拒掉它哪里？）
## 6. 和我的关系（在 1×4090 / 2×A100 上能借鉴或复用什么？）
```

### 附录 B：失败与 Bug 博物馆模板（追加到 `notes/failures.md`）
```markdown
### [YYYY-MM-DD] <模块名>：<一句话概括现象>
- **我的错误假设**：
- **真实根因**：
- **怎么定位出来的**：
- **以后怎么永久避免**：
```

### 附录 C：精选极简资源（少而精，别攒收藏夹）
* **直觉视频**：3Blue1Brown《Neural Networks》系列（尤其是 Attention/Transformer 几集）。
* **手写代码**：Andrej Karpathy《Let's build GPT: from scratch》与《nanoGPT》。
* **机器人策略框架**：Hugging Face `LeRobot`（用于统一对比 `ACT`、`Diffusion Policy`、`π0/π0.5`）。
* **具身大脑前沿延伸（进入 M8 后按需看）**：
  * 世界模型：*V-JEPA 2*、*Cosmos*；
  * 具身 RL 后训练：`π*0.6` (RECAP)。

### 附录 D：联系未来导师 / 师兄姐时的 3 个高价值问题
*(建议在完成 **M3–M5** 后发邮件/消息，既显真诚又已有扎实基础)*
1. 课题组接下来主力使用什么代码栈（PyTorch 还是 JAX）和仿真/真机平台？
2. 组里具身大脑方向目前更侧重哪一条主线（Embodied VLM/空间推理、双系统 VLA、RL 后训练，还是世界模型）？
3. 我目前正在做本科毕设，是否方便提前挂靠成组里一个小模块的调研、baseline 复现或评测工作？
