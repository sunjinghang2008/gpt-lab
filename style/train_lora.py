"""在 Qwen3-1.7B 上做 LoRA，学习一种散文文风。

    pip install transformers peft accelerate
    python style/train_lora.py --data data/author/pairs_train.jsonl --out runs/lora_yu

只训练 LoRA 适配器（约 20MB），基座权重不动。8GB 显存够用：
    bf16 权重 3.4GB + 梯度检查点 + batch 1 —— 实测不到 7GB。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset  # noqa: F401  (kept for reference in docs)
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                          TrainingArguments)


class StyleDataset(torch.utils.data.Dataset):
    """instruction 部分不计损失，只学 output —— 否则模型会把 prompt 也背下来。"""

    def __init__(self, path: str, tok, max_len: int = 1024):
        rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
        self.items = []
        for r in rows:
            inst = tok(r["instruction"], add_special_tokens=False)["input_ids"]
            out = tok(r["output"], add_special_tokens=False)["input_ids"]
            ids = (inst + out + [tok.eos_token_id])[:max_len]
            labels = ([-100] * len(inst) + out + [tok.eos_token_id])[:max_len]
            self.items.append({"input_ids": ids, "labels": labels})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(batch, pad_id):
    width = max(len(b["input_ids"]) for b in batch)
    input_ids, labels, attn = [], [], []
    for b in batch:
        pad = width - len(b["input_ids"])
        input_ids.append(b["input_ids"] + [pad_id] * pad)
        labels.append(b["labels"] + [-100] * pad)
        attn.append([1] * len(b["input_ids"]) + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids),
        "labels": torch.tensor(labels),
        "attention_mask": torch.tensor(attn),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--data", required=True)
    ap.add_argument("--val", default=None)
    ap.add_argument("--out", default="runs/lora_style")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--resume", action="store_true",
                    help="从 --out 目录里最新的 checkpoint 继续训练")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base, dtype=torch.bfloat16, device_map={"": 0},
        use_kernels=False, trust_remote_code=True,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()  # 配合 gradient checkpointing + LoRA 必须

    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    train_ds = StyleDataset(args.data, tok, args.max_len)
    val_ds = StyleDataset(args.val, tok, args.max_len) if args.val else None

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=args.out,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=8,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_steps=15,
            bf16=True,
            logging_steps=10,
            save_strategy="epoch",
            eval_strategy="epoch" if val_ds else "no",
            report_to=[],
            remove_unused_columns=False,
        ),
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=lambda b: collate(b, tok.pad_token_id),
    )
    has_ckpt = any(Path(args.out).glob("checkpoint-*"))
    trainer.train(resume_from_checkpoint=True if (args.resume and has_ckpt) else None)
    model.save_pretrained(Path(args.out) / "adapter")
    tok.save_pretrained(Path(args.out) / "adapter")
    print(f"adapter -> {Path(args.out) / 'adapter'}")


if __name__ == "__main__":
    main()
