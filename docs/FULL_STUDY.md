# 全规模训练与词补全

本协议使用 29.5M 参数 GPT、51M/全部约 114.6M token 数据池、5,000/10,000 步和 0/1/2 三个种子。每步为 64×256 token。两个预算共享同一条恒定学习率轨迹的两个端点，因此六条长轨迹覆盖十二个完整条件；不是用短试跑代替全量训练。

## 数据隔离

`tools/rebuild_corpus.py` 从本地 TinyStories token 缓存恢复完整文档，只在训练文档上拟合共享 BPE，并丢弃旧 token 划分边界上的半篇文档。`tools/audit_holdouts.py` 去除与训练集完全重复的留出文档，并冻结独立的模型测试、训练验证和写作评估文档。

```powershell
python tools/rebuild_corpus.py --source <旧数据目录> --out data/full_train_only
python tools/audit_holdouts.py --data data/full_train_only --legacy-source <旧数据目录>
python tools/full_budget.py --data data/full_train_only --out runs/full_budget --pools 51000000,all --steps 5000,10000 --seeds 0,1,2 --batch-size 64 --save-every 500
```

同一命令可断点恢复。实验身份包括模型配置、数据、测试原文、tokenizer 和训练源码哈希；不匹配则停止。保存优化器、CPU/CUDA RNG 和数据抽样 RNG。验证抽样不改变训练随机轨迹。CPU 回归检查验证恢复训练与不中断训练的权重逐位一致。

内存不足可在实验开始前选择 batch-size 32/16/8；梯度累积保持有效 batch 为 64。已开始的实验不得静默更改批量或其他身份字段。

每个数据池/种子在第 5,000 和 10,000 步保存权重，每 500 步保存恢复点。所有端点在相同原始测试文本上做 stride=128 的 BPB/BPC 评分。候选模型按 **DEV BPB** 选择，测试 BPB 不参与选择。

## 从不稳定的半词前缀改为完整词上下文

旧采样器把 `the lit` 直接编码后继续生成，但 BPE 中的 `lit` 不一定是完整单词 `little` 的稳定 token 前缀。新 `tools/word_candidates.py` 分离 `the` 和已输入字母 `lit`，从完整词上下文评分训练词表中匹配 `lit` 的完整词，再返回尚未输入的后缀。

```powershell
python tools/word_candidates.py --data data/full_train_only --ckpt <DEV选中的权重> --out runs/word_candidates
python tools/export_candidates.py --data-dir data/full_train_only --ckpt <同一权重> --tasks-file runs/word_candidates/tasks.json --out runs/legacy_full_candidates.json
```

旧、新候选使用同一模型做对照。词表只来自训练文档；目标句的未来部分不输入模型。相对得分只在截断词表内归一化，是门控启发值，不等同于校准过的置信概率。词表频率候选上限为 96，部分词至少输入两个字母。

写作评估文档另分 DEV/TEST；只用 DEV 与相应 EEG 外层折的源验证预测选择门控策略，随后在所有目标被试上测试。缓存只包含参考文本前缀，偏离参考的状态退回字符键盘，这是一项需要保留的模拟限制。

## 检查

```powershell
python -m unittest discover -s tests -v
```

覆盖采样的相邻目标、断点恢复、因果遮罩、滑窗计数、词上下文分离、条件词似然和文档划分。全量结果另行保存在运行证据中，不把训练中的中间数值写成完成结论。
