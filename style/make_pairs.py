"""把散文语料变成「给定开头 / 给定主题 → 续写一段」的训练样本。

不需要人工标注主题：用段落自己做监督——
    输入：这一段的前 1 句（或前 40 字）
    输出：这一段的剩余部分
模型学到的就是「给你一个由头，按这个文风往下写」。

    python style/make_pairs.py --input data/author/clean.txt --output data/author/pairs.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

SENT_END = "。？！…"

PROMPT_TEMPLATE = "以余秋雨的散文笔法，接着下面这段文字往下写，保持同样的句式和语气：\n{prefix}\n\n"


def split_prefix(para: str, min_prefix: int = 15, max_prefix: int = 60) -> tuple[str, str] | None:
    """把段落切成 (开头, 后续)。开头尽量落在第一个句号处。"""
    cut = None
    for i, ch in enumerate(para):
        if ch in SENT_END and i + 1 >= min_prefix:
            cut = i + 1
            break
    if cut is None or cut > max_prefix:
        cut = min_prefix
    prefix, rest = para[:cut], para[cut:]
    if len(rest) < 60:  # 剩下的太短，学不到东西
        return None
    return prefix, rest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--val-ratio", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    paras = [p.strip() for p in Path(args.input).read_text(encoding="utf-8").split("\n\n") if p.strip()]
    pairs = []
    for p in paras:
        got = split_prefix(p)
        if got:
            pairs.append(got)

    random.Random(args.seed).shuffle(pairs)
    n_val = max(1, int(len(pairs) * args.val_ratio))
    val, train = pairs[:n_val], pairs[n_val:]

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    for split, data in (("train", train), ("val", val)):
        path = out.with_name(f"{out.stem}_{split}.jsonl")
        with path.open("w", encoding="utf-8") as f:
            for prefix, rest in data:
                f.write(json.dumps({
                    "instruction": PROMPT_TEMPLATE.format(prefix=prefix),
                    "output": rest,
                }, ensure_ascii=False) + "\n")
        print(f"{split}: {len(data)} 条 -> {path}")

    avg_in = sum(len(p) for p, _ in train) / max(len(train), 1)
    avg_out = sum(len(r) for _, r in train) / max(len(train), 1)
    print(f"平均输入 {avg_in:.0f} 字 / 平均输出 {avg_out:.0f} 字")


if __name__ == "__main__":
    main()
