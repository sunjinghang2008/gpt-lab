"""检测生成文本与语料的连续字符片段重合。

默认 20-gram；3%/10% 仅用于提示匹配程度，不是记忆或可用性的判定标准。
没有连续匹配不能排除其他形式的记忆、改写或近似复述。

    python style/check_overlap.py --corpus data/author/clean.txt --gen gen.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path

N = 20


def ngrams(text: str, n: int = N) -> set[str]:
    text = "".join(text.split())
    return {text[i:i + n] for i in range(len(text) - n + 1)}


def overlap_ratio(gen: str, corpus_grams: set[str], n: int = N) -> float:
    g = ngrams(gen, n)
    if not g:
        return 0.0
    return len(g & corpus_grams) / len(g)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True, help="训练语料 txt")
    ap.add_argument("--gen", required=True, help="生成文本 txt（多段用空行分隔）")
    ap.add_argument("--n", type=int, default=N)
    args = ap.parse_args()
    if args.n < 1:
        ap.error("--n must be positive")

    corpus = Path(args.corpus).read_text(encoding="utf-8")
    grams = ngrams(corpus, args.n)

    texts = [t.strip() for t in Path(args.gen).read_text(encoding="utf-8").split("\n\n") if t.strip()]
    print(f"{args.n}-gram 库大小: {len(grams):,}")
    worst = 0.0
    for i, t in enumerate(texts, 1):
        if len("".join(t.split())) < args.n:
            print(f"  片段 {i}: 太短，无法计算 {args.n}-gram")
            continue
        r = overlap_ratio(t, grams, args.n)
        worst = max(worst, r)
        flag = "OK" if r < 0.03 else ("偏高" if r < 0.10 else "疑似背诵")
        print(f"  片段 {i}: {r:6.2%}  {flag}")
    print(f"可计算片段最高重合 {worst:.2%}；此指标仅检测连续片段匹配，不能排除其他记忆形式。")


if __name__ == "__main__":
    main()
