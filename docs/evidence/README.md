最新全规模结果见 [FULL_RESULTS.md](FULL_RESULTS.md)。下方保留早期试跑记录。

# 2×2 真实训练试跑

日期：2026-12-14；0.63M 参数 GPT，TinyStories 既有同一份 BPE token 数据，固定模型/优化器/恒定 LR，3 个 seed，12 次 CUDA 训练。

| 数据池 token | 128 步，65,536 训练 token | 256 步，131,072 训练 token |
|---|---|---|
| 32,768 | BPB 1.8367 ± 0.0041 | 1.6860 ± 0.0153 |
| 131,072 | BPB 1.8113 ± 0.0044 | 1.6037 ± 0.0048 |

± 为 3 个模型 seed 的标准差，非置信区间。全部条件使用相同的 1024 源 token 解码测试文本和 stride=32；训练期间验证来自间隔后的另一段 token。

这是小模型短预算试跑，不是原 29.5M 模型全量实验的复现。旧 tokenizer 拟合范围未知，可能见过验证文本；模型训练 token 范围和 dev/test token 范围独立，但不能据此声称严格的 tokenizer 泛化。

`budget_pilot_results.json` 是逐 run 原始数值，`budget_pilot_summary.csv` 是汇总，`budget_pilot_config.json` 是基础配置。`writing_candidates.json` 来自已有的 29.5M TinyStories checkpoint，包含模型与 tokenizer 哈希；不是来自本轮 0.63M 模型，模型只接收当前前缀。

完整规模执行命令与新 BPE 文档划分流程见 `../CONTROLLED_BUDGET.md`。本次不把试跑数字外推为全量最优配置。
