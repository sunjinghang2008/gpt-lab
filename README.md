# gpt-lab

全规模优化入口：[29.5M 模型完整预算矩阵与整词补全](docs/FULL_STUDY.md)。训练集单独拟合 BPE、文档去重、可恢复长训练，以及与旧候选采样器的同模型对照。

新增：[2×2 固定预算对照实验与 EEG 写作候选接口](docs/CONTROLLED_BUDGET.md)。支持统一 tokenizer/测试集、3-seed 矩阵、滑窗 BPB/BPC 评测与防覆盖输出。下文旧实验属于探索性结果；数据规模对比同时改变训练时长。

在一台 **8 GB 显存的笔记本**（RTX 5060 Laptop）上，从零训练 GPT，把它当实验台，再把同一套方法迁移到文风模仿。

### 做了什么

1. **从零实现 GPT**（约 700 行，不依赖 Trainer / Accelerate），记录探索性对照实验，并新增受控预算矩阵
2. **文风模仿**：在 Qwen3-1.7B 上做 LoRA，用 61 万字语料学习余秋雨的散文笔法

### 三个结论

| 改动 | 效果 |
|---|---|
| 数据 51M → 115M token | BPC **−6.2%**（最大杠杆） |
| 容量 13.9M → 29.5M 参数 | BPC −3.1% |
| 学习率 8e-4 → 1.6e-3 | BPC −1.4% |
| 加 `<\|endoftext\|>` | BPC **+2.0%**（变差），但生成跑偏率 10/16 → **0/16** |

历史模型 BPC **0.6056**（比最初基线好 8.6%）；文风模型 eval loss **3.6069**，所测生成文本的 20-gram 重合率为 0%，仅说明未检测到连续 20 字匹配。

> 评测用 **BPC（bits per character）** 而非 loss：五个模型用了三个 tokenizer，loss 不可比。

### 快速开始

```powershell
git clone https://github.com/sunjinghang2008/gpt-lab
cd gpt-lab
python -m venv .venv && .\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install numpy matplotlib tokenizers datasets

python check_env.py                     # 环境体检
python train.py --smoke                 # 30 秒验证代码
python prepare_data.py --dataset tinystories --max-mb 200
python train.py --config configs/tiny.json --data-dir data/tinystories_bpe
```

### 仓库结构

| 目录 | 内容 |
|---|---|
| `model.py` `train.py` `prepare_data.py` `sample.py` | GPT 实现与训练循环 |
| `tools/` | BPC 评测、行为探针、显存估算 |
| `style/` | 文风 LoRA 全流水线（清洗 → 造对 → 训练 → 生成 → 查重） |
| `configs/` | 0.1M 到 124M 参数的五档配置 |
| `docs/` | 实验报告（Word）+ 对比图 |

**不适合谁**：想要「开箱即用的聊天模型」的人——这里的模型只会写简单的英文童谣。这是教学与实验仓库，不是产品。

---

## 1. 环境（已完成 ✅）

本机实测可用组合，已经装好，不用重来：

```
python  3.14.7 (C:\Python314\python.exe)
torch   2.11.0+cu128
gpu     RTX 5060 Laptop, sm_120, 8.5GB
bf16    matmul 35.7 TFLOPS  ->  configs/*.json 里 gpu_peak_tflops=50
```

要重装时的命令：

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install numpy matplotlib tokenizers datasets
python check_env.py
```

注意：`D:\` 盘对你这个账户是**只读**的（Users 组只有 RX 权限），
所以本项目放在 `C:\Users\sunjinghang\gpt-lab`。别往 `D:\` 写训练产物。

---

## 2. 五分钟跑通全流程

```powershell
# 0) 冒烟测试：不需要数据、不需要 GPU，10 步验证代码没坏
python train.py --smoke

# 1) 取 200MB TinyStories，训练 8k BPE
python prepare_data.py --dataset tinystories --max-mb 200 --tokenizer bpe --vocab-size 8192

# 2) 训练 10.6M 模型
python train.py --config configs/tiny.json --data-dir data/tinystories_bpe

# 3) 看它能写什么
python sample.py --ckpt runs/<run_name>/last.pt --data-dir data/tinystories_bpe --prompt "Once upon a time"
```

`runs/<run_name>/` 里有：`config.json`（这次实验的完整配置）、`metrics.csv`（每一条日志）、
`ckpt_*.pt`（检查点）。**一次实验一个目录，永不覆盖**。

---

## 2.5 可视化

两种方式，可以同时用，互不干扰。

### A. 自带的 `plot.py`（离线、零依赖）

```powershell
python plot.py --latest                        # 画最新一次
python plot.py --run runs/tiny_v1              # 指定实验
python plot.py --run runs/tiny_v1 --watch 10   # 每 10 秒刷新，Ctrl-C 停
```

生成 `runs/<run>/curves.png`：loss（对数轴）、学习率、吞吐、loss-vs-tokens 四宫格。

### B. TensorBoard

```powershell
# 训练时加开关，events 写到 runs/<run>/tb/
python train.py --config configs/tiny.json --data-dir data/tinystories_bpe --tensorboard

# 另开一个终端
tensorboard --logdir runs --port 6006
# 浏览器打开 http://localhost:6006
```

会记录 9 个标量：`train/loss_step`、`train/loss_ema`、`train/lr`、`train/grad_norm`、
`loss/train`、`loss/val`、`perf/tokens_per_sec`、`perf/mfu`、`perf/peak_vram_gb`。

`--tensorboard` 是可选的：不加就只写 CSV，不依赖 tensorboard 包。

---

## 3. 配置一览

| 配置 | 结构 | 参数量 | 显存 | 用途 |
|---|---|---|---|---|
| `smoke.json` | 2/2/64 | ~0.1M | CPU 即可 | 验证代码 |
| `tiny.json` | 6/6/384 | 10.6M | ~2.5GB | 主力实验，跑得快 |
| `small.json` | 8/8/512 | 25M | ~4GB | 看规模效应 |
| `medium.json` | 8/8/640 | 40M | ~6.5GB | 8GB 边界，需开梯度检查点 |
| `gpt2_8g.json` | 12/12/768 | 124M | ~7.3GB | 挑战项，batch=1 + ckpt |

先跑 `python tools/vram_estimate.py` 看估算，再训练。

---

## 4. 文件职责

```
model.py          GPT 本体，约 200 行，每一行都该能解释
train.py          训练循环：数据 / 调度 / 梯度累积 / 混合精度 / 日志 / checkpoint
prepare_data.py   文本 -> train.bin + val.bin + meta.json（char 或 BPE）
sample.py         从 checkpoint 生成，可调 temperature / top-k / top-p
check_env.py      环境体检（驱动、sm_120、bf16、真实吞吐）
tools/vram_estimate.py   显存估算，训练前先算一遍
configs/          每个实验一份
notes/            每天一页，_template.md 是模板
runs/             实验产物（建议加进 .gitignore）
```

---

## 5. 改哪里，能学到什么

| 想理解的东西 | 动哪里 | 观察什么 |
|---|---|---|
| attention 到底在算什么 | `model.py` 的 `CausalSelfAttention` | 去掉 `is_causal=True` → loss 直接掉到 ln(V)，因为模型偷看了 |
| 残差和 LayerNorm 的必要性 | `Block.forward` | 删掉残差 → 深模型训不动；改成 post-LN → 需要更长 warmup |
| 初始化的重要性 | `GPT._init_weights` | std 从 0.02 改成 0.2 → 前几步 loss 爆炸 |
| 显存去哪了 | `train.py` 的 `peak_vram` 列 | 对照 `tools/vram_estimate.py` 的理论值 |
| 梯度累积是否等价于大 batch | `grad_accum` 1 vs 8 | loss 曲线应该接近，吞吐不同 |
| 学习率 | `lr` / `warmup_steps` | 3e-4 / 1e-3 / 3e-3 三条曲线 |
| tokenizer 的影响 | `prepare_data.py --tokenizer char/bpe` | 同样的 token 预算，谁的 val loss 更低 |

---

## 6. 踩坑记录（Windows + 8GB + Blackwell）

- **`no kernel image is available`** → torch 版本太老，换 cu128+ 的 wheel。
- **`torch.compile` 报错或卡住** → Windows 上不稳定，加 `--compile` 只在确认可用时开。
- **`DataLoader` worker 报错** → 本项目用 numpy memmap，没有这个问题；自己加 Dataset 时记得 `if __name__ == "__main__":`。
- **显存显示 8GB 但只能用 6.5GB** → 桌面合成占用了，关掉浏览器硬件加速，或把显示输出切到核显。
- **训练到一半中断** → 电源计划设成"永不睡眠"，训练放 `D:\` 不要放 OneDrive 同步目录。
- **OOM** → 先把 `batch_size` 减半，再把 `block_size` 减半，最后开 `grad_checkpoint`。
- **磁盘突然满了** → checkpoint 是元凶：一个 ckpt 含模型权重 + AdamW 两个 fp32 矩，约为模型大小的 10 倍（25M 参数 ≈ 300MB）。每 250 步存一个，10000 步就是 12GB。默认 `--keep-ckpts 1` 只留最新一个；要极省空间可以 `--keep-ckpts 0`，只用 `last.pt` 续训。
- **`D:\` 写不进去** → 该盘 `Users` 组只有 RX 权限，需要管理员写入；项目放在用户目录下即可。

---

## 7. 30 天怎么用这套代码

- 第 1 周：`--smoke` → `prepare_data.py` → bigram → 第一张 loss 曲线
- 第 2 周：读懂 `model.py` 每一行，跑 `tiny.json`，做采样实验（D12–D13）
- 第 3 周：`vram_estimate.py` 对照实测（D15）、梯度累积/检查点（D16/D18）、学习率扫描（D20）
- 第 4 周：改结构做消融（D22–D23），换 tokenizer（D24），跑 4 个尺寸画 scaling law（D25）

每天在 `notes/` 里记三个数：**tokens/s、val loss、峰值显存**。没有这三个数，训练完不会留下任何结论。

---

## 8. 这套代码不包含什么

- 预训练之外的微调（LoRA/SFT）——第 4 周可选，用 `transformers` + `peft`，别在这套代码上改。
- 分布式训练（DDP/FSDP）——8GB 单卡用不上。
- 数据处理流水线的工程化——只要 200MB，够用就行。

学完想往上走，下一步是读 nanoGPT 原仓库的 `train.py`，你会发现 80% 是同一套东西。

---

## 9. 实验结果（2026-12-06）

本仓库跑过的全部实验。评测统一用 **BPC（bits per character）**，因为它不受 tokenizer 影响；
脚本见 `tools/bpc_eval.py`，详细分析见 `docs/GPT训练实验报告.docx`。

| run | 参数 | 数据池 | lr | 步数 | val loss | BPC |
|---|---|---|---|---|---|---|
| `tiny_v1` | 13.9M | 51M tok | 1e-3 | 5000 | 1.7767 | 0.6624 |
| `tiny_v2_eot` | 13.9M | 51M tok | 1e-3 | 5000 | 1.7772 | 0.6758 |
| `small_25m` | 29.5M | 51M tok | 8e-4 | 5000 | 1.7082 | 0.6547 |
| `small_25m_bigdata` | 29.5M | 115M tok | 8e-4 | 10000 | 1.6035 | 0.6141 |
| **`small_25m_lr16`** | 29.5M | 115M tok | **1.6e-3** | 10000 | **1.5877** | **0.6056** |

探索性观察：大数据池与更长训练联合带来 −6.2%，容量与学习率同时变化的对比为 −3.1%，另一次学习率对比为 −1.4%；这些百分比不能作为单因素因果贡献排名；
`<|endoftext|>` 让 BPC 变差 2.0%，但把生成时的「跑偏到新故事」从 10/16 降到 0/16。

学习率扫描（1500 步短跑）：

| lr | 4e-4 | 8e-4 | **1.6e-3** | 3.2e-3 | 6.4e-3 |
|---|---|---|---|---|---|
| val loss | 2.1860 | 2.0463 | **1.9980** | 2.0224 | 3.6291（发散） |

所有 run 的原始日志在 `runs/<名字>/metrics.csv`，图表在 `docs/img/`。

---

## 10. 常用命令速查

```powershell
# 训练（可覆盖学习率与步数）
python train.py --config configs/small.json --data-dir data/tinystories_eot450 `
  --max-steps 10000 --lr 0.0016 --run-name my_run --tensorboard

# 断点续训
python train.py ... --resume runs/my_run/last.pt

# 看曲线 / 对比多个 run
python plot.py --run runs/my_run --watch 10
python compare.py runs/a runs/b --metric val_loss

# 跨 tokenizer 评测
python tools/bpc_eval.py --test-text data/tinystories_eot450 `
  runs/my_run:data/tinystories_eot450

# 行为统计（跑偏率 / 收尾率）
python tools/behavior_probe.py --n 16 runs/my_run:data/tinystories_eot450
```

> 磁盘提醒：一个检查点约为模型大小的 10 倍（25M 参数 ≈ 300MB）。默认 `--keep-ckpts 1` 只留最新一个，
> 大实验建议把 `runs/` 放到独立分区（本机通过目录联接放到了 `D:\gptlab\runs`）。

---

## 11. 文风模仿（`style/`）

用同一套方法论做了一次迁移：不从零训练，而是在 **Qwen3-1.7B** 上做 LoRA，
学习一位散文作家的笔法。流程见 [`style/STYLE.md`](style/STYLE.md)。

```
data/raw/*.txt          原始电子书（自行提供，不入库）
      ↓ clean_corpus.py 去标题/页眉页脚、统一标点、丢弃「文评体」段落
data/author/clean.txt   61.2 万字 / 4550 段
      ↓ make_pairs.py   每段前 1 句 → 剩余部分，自动构造监督样本
data/author/pairs_*.jsonl
      ↓ train_lora.py   LoRA r=16，17.4M 可训练参数，8GB 显存
runs/lora_yu2/checkpoint-600
      ↓ generate.py      --theme 给主题 / --prefix 给开头
```

**结果**（61 万字语料，3 个 epoch，每轮 300 步）：

| epoch | eval loss | 现象 |
|---|---|---|
| 1 | 3.6283 | 结构对，内容略空 |
| **2** | **3.6069** | 意象最密，**最终模型用这个** |
| 3 | 3.6318 | 开始套模板、过拟合 |

训练损失持续下降（3.69 → 3.20）而验证损失在第二轮后回升 —— 小语料上的典型过拟合。
所测生成文本的 20-gram 重合率为 0.00%，未检测到连续 20 字匹配；该指标不能单独证明模型没有记忆语料。

> 语料仍在版权保护期，`data/` 已在 `.gitignore` 中排除，仓库只保留代码与方法。
