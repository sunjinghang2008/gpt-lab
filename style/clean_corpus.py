"""把原始 .txt 清洗成可训练的散文语料。

    python style/clean_corpus.py --input data/raw --output data/author/clean.txt

清洗规则（每一条都直接影响学到的“文风”）：
  1. 删章节标题、目录、前言、版权信息 —— 否则模型会学会反复生成“第三章”
  2. 统一标点：全角逗号句号引号，半角括号转全角
  3. 合并硬换行（电子书常见每行 20 字），只保留段落边界
  4. 丢弃过短的段落（< 40 字），它们多半是标题残片
  5. 去掉重复出现的页眉页脚（出现次数 >= 3 且长度 < 30 的行）
"""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

# 章节标题的常见形态
HEADING = re.compile(
    r"^\s*(第[一二三四五六七八九十百零〇\d]+[章节回篇部]|序|自序|后记|跋|附录|目录|前言|导言|尾声|创作谈|访谈|答问|评论)"
)
# 序、后记、创作谈这类“文评”会把模型带成写评论而不是写散文
META_WORDS = ("本书", "这篇文章", "读者", "散文", "写作", "文体", "书稿", "出版",
              "我写", "我们写", "这篇文字", "集子", "篇目", "文坛")


def is_meta(p: str) -> bool:
    return sum(w in p for w in META_WORDS) >= 3
PAGE_NO = re.compile(r"^\s*[-—\s]*\d{1,4}[-—\s]*$")
# 出版信息、联系方式等残留
JUNK = re.compile(r"(电话\s*[:：]\s*\d|手机\s*[:：]\s*\d|https?://|www\.|公众号|扫码|ISBN|定价\s*[:：]|字数\s*[:：])")


def is_chinese_mostly(s: str) -> bool:
    if not s:
        return False
    han = sum(1 for ch in s if "\u4e00" <= ch <= "\u9fff")
    return han / len(s) > 0.5


def normalize_punct(s: str) -> str:
    s = s.replace("\u3000", "").replace("\xa0", " ")
    s = s.replace(",", "，").replace(";", "；").replace(":", "：")
    s = s.replace("?", "？").replace("!", "！")
    s = s.replace("(", "（").replace(")", "）")
    # 中文里不应出现的半角句点（保留小数点与英文缩写）
    s = re.sub(r"(?<=[\u4e00-\u9fff])\.(?=[\u4e00-\u9fff])", "。", s)
    s = s.replace("...", "……").replace("……", "……")
    s = re.sub(r" {2,}", " ", s)
    return s.strip()


def read_any(path: Path) -> str:
    """中文电子书常见三种编码，按成功率依次尝试。"""
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "gb18030", "utf-16"):
        try:
            text = raw.decode(enc)
            if text.count("\ufffd") < len(text) * 0.001:  # 几乎没有替换字符
                return text
        except UnicodeDecodeError:
            continue
    return raw.decode("gb18030", errors="ignore")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="目录或单个 txt")
    ap.add_argument("--output", required=True)
    ap.add_argument("--min-para", type=int, default=12,
                    help="短于这个长度的段落丢弃；设太大会把零句、短句删掉，而那正是文风的一部分")
    args = ap.parse_args()

    src = Path(args.input)
    files = sorted(src.rglob("*.txt")) if src.is_dir() else [src]

    raw_lines = []
    for f in files:
        for line in read_any(f).splitlines():
            raw_lines.append(line.rstrip())

    # 统计高频短行 = 页眉/页脚
    counts = Counter(l.strip() for l in raw_lines if 0 < len(l.strip()) < 30)
    boilerplate = {l for l, c in counts.items() if c >= 3}

    paragraphs, buf = [], []
    for line in raw_lines:
        s = line.strip()
        if not s or s in boilerplate or PAGE_NO.match(s) or HEADING.match(s):
            if buf:
                paragraphs.append("".join(buf))
                buf = []
            continue
        # 出版信息行在行级丢弃，避免把整段正文一起删掉
        if len(s) < 200 and (JUNK.search(s) or not is_chinese_mostly(s)):
            continue
        # 没有句末标点的短行 = 标题或目录条目，既不能并入正文，也不能单独保留
        if len(s) <= 20 and s[-1] not in "。？！…”，、；：）":
            if buf:
                paragraphs.append("".join(buf))
                buf = []
            continue
        # 一句话结束且长度足够 → 视为段落边界
        buf.append(s)
        if len("".join(buf)) > 0 and s[-1] in "。？！…”":
            paragraphs.append("".join(buf))
            buf = []
    if buf:
        paragraphs.append("".join(buf))

    cleaned, dropped_meta = [], []
    for p in paragraphs:
        p = normalize_punct(p)
        if len(p) < args.min_para or not is_chinese_mostly(p):
            continue
        if is_meta(p):
            dropped_meta.append(p)
            continue
        cleaned.append(p)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n\n".join(cleaned), encoding="utf-8")

    total_chars = sum(len(p) for p in cleaned)
    print(f"输入文件 {len(files)} 个，页眉页脚 {len(boilerplate)} 条")
    print(f"保留段落 {len(cleaned)} 段，共 {total_chars:,} 字")
    print(f"丢弃「文评体」段落 {len(dropped_meta)} 段（{sum(len(p) for p in dropped_meta):,} 字）")
    if dropped_meta:
        print("  抽样（确认没误删正文）:")
        for p in dropped_meta[:3]:
            print(f"    · {p[:60]}…")
    print(f"平均段长 {total_chars / max(len(cleaned), 1):.0f} 字 -> {out}")
    if total_chars < 300_000:
        print("提示：少于 30 万字，风格会学得像但内容容易崩，建议再补一些作品。")


if __name__ == "__main__":
    main()
