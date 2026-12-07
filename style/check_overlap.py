"""检查生成文本是不是在背原文。

小语料 + 小模型最容易出的问题不是“不像”，而是“太像”——直接复述训练集。
用 20-gram（连续 20 字）重合率衡量：
    < 3%   正常，模型在学风格
    3-10%  偏高，要降温度 / 减 epoch / 加 dropout
    > 10%  在背原文，生成内容不可用

    python style/check_overlap.py --corpus data/author/clean.txt --gen gen.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path

N = 20


def ngrams(text: str, n: int = N) -> set[str]:
    text = "".join(text.split())
    return {text[i:i + n] for i in range(len(text) - n + 1)}


def overlap_ratio(gen: str, corpus_grams: set[str]) -> float:
    g = ngrams(gen)
    if not g:
        return 0.0
    return len(g & corpus_grams) / len(g)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True, help="训练语料 txt")
    ap.add_argument("--gen", required=True, help="生成文本 txt（多段用空行分隔）")
    ap.add_argument("--n", type=int, default=N)
    args = ap.parse_args()

    corpus = Path(args.corpus).read_text(encoding="utf-8")
    grams = ngrams(corpus, args.n)

    texts = [t.strip() for t in Path(args.gen).read_text(encoding="utf-8").split("\n\n") if t.strip()]
    print(f"{args.n}-gram 库大小: {len(grams):,}")
    worst = 0.0
    for i, t in enumerate(texts, 1):
        r = overlap_ratio(t, grams)
        worst = max(worst, r)
        flag = "OK" if r < 0.03 else ("偏高" if r < 0.10 else "疑似背诵")
        print(f"  片段 {i}: {r:6.2%}  {flag}")
    verdict = "可用" if worst < 0.03 else ("需要调整采样参数/训练轮数" if worst < 0.10 else "不可用，模型在背原文")
    print(f"最高重合 {worst:.2%} -> {verdict}")


if __name__ == "__main__":
    main()
