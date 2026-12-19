# GPT 全量预算结果

29.5M 参数，两个数据池、两个预算和三个种子。六条恒定学习率长轨迹提供十二个配对端点；tokenizer 仅拟合训练文档，去除 200 篇训练/留出完全重复文档。

| 数据池 | 5,000 步 BPB | 10,000 步 BPB |
|---|---|---|
| 51.0M | 0.6499 ± 0.0047 | 0.6221 ± 0.0006 |
| 114.6M | 0.6510 ± 0.0083 | 0.6164 ± 0.0034 |

± 为 3 seed 标准差。候选模型只按 DEV BPB 选择。测试预测指标不等同于真人操作效率。

![全量模型结果](full_model_results.png)

[校准与完整写作结果](https://github.com/sunjinghang2008/eeg-lab/blob/main/docs/evidence/FULL_RESULTS.md)。

语料来源为 Eldan、Li 发布的 [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)，许可为 [CDLA-Sharing 1.0](https://cdla.dev/sharing-1-0/)。

## 本地复跑

[2026-12-20 全量复跑与前轮对比](REPLICATION_2026-12-20.md)
