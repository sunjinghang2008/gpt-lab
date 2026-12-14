# 数据池 × 训练预算：受控实验

`tools/budget_matrix.py` 生成 2×2 实验：两个数据池、两个训练步数、相同 seed 集合。统一 tokenizer、模型、batch、优化器、训练前缀数据与测试原文；固定 warmup 后恒定学习率，避免 max_steps 改变余弦退火轨迹。

## 快速试跑

```powershell
pip install -r requirements.txt
python tools/budget_matrix.py --source-data data/tinystories_eot450 --config configs/budget_pilot.json --pools 32768,131072 --steps 128,256 --seeds 0,1,2 --test-tokens 1024 --device cuda --out runs/budget_pilot --execute
```

不加 `--execute` 只生成计划与数据，不训练。输出目录必须是新的。

完整规模示例（先核对实际可用 token 数）：

```powershell
python tools/budget_matrix.py --source-data data/tinystories_eot450 --config configs/small.json --pools 51000000,114000000 --steps 5000,10000 --seeds 0,1,2 --device cuda --out runs/budget_full --execute
```

两个池都是同一源 train.bin 的嵌套前缀。源 val.bin 前段用于测试，跳过一个 context 的间隔后供训练期间验证。所有条件共享测试文本；保存原始数据、tokenizer、测试文本和源码哈希。

这控制了模型训练数据的交叉使用，但旧 tokenizer 当初可能见过完整语料，因此旧数据的 `tokenizer_fit_scope` 标记为 legacy/unknown。新 `prepare_data.py` 的 BPE 路径先按文档分训练/验证，再仅用训练文档拟合 tokenizer；未来正式结论应使用新预处理产物。char 路径保留旧的全语料词表策略，并在元信息中明确标注。

## 评测

`tools/bpc_eval.py` 使用滑动窗口且每个目标 token 只评分一次，同时输出 **BPB（每 UTF-8 字节）与 BPC（每 Unicode 字符）**。

```powershell
python tools/bpc_eval.py --run runs/my_run --data-dir data/my_data --text-file test.txt --device cuda --out scores.json
```

Windows 绝对路径使用成对的 `--run` / `--data-dir`，避免旧冒号分隔写法与盘符冲突。不同 tokenizer 的相同 token 上下文仍对应不同字符长度，解释对比时保留这个限制。

原先 README 的数据规模实验同时把训练 token 从 81.9M 增到 163.8M，属于探索性联合变化，不能独立证明数据增加的因果贡献。新矩阵用于分别检验两项因素。

## 给 EEG 写作演示导出候选

```powershell
python tools/export_candidates.py --ckpt runs/small_25m_lr16/last.pt --data-dir data/tinystories_eot450 --target "the little fox went home" --out runs/writing_candidates.json
```

模型只看到当前前缀，目标句的剩余部分不进入模型。空前缀使用固定故事开头。输出保存 checkpoint/tokenizer 哈希、seed、采样设置与候选表。随后交给 eeg-lab 的 `writing.py`。

## 检查

```powershell
python -m unittest discover -s tests -v
python train.py --smoke
```

包含因果遮罩、不同 stride 的评分覆盖与 Unicode 指标、文档划分及不同 n 的查重回归检查。真实试跑结果见 `docs/evidence/`。
