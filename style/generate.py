"""用训好的 LoRA 生成散文。

    python style/generate.py --adapter runs/lora_yu/adapter --theme "江南的雨"
    python style/generate.py --adapter runs/lora_yu/adapter --prefix "夜深了，"

两种输入形态：
    --prefix  给一段话，让它接着写
    --theme   给一个主题，让它写一段
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

THEME_PROMPT = (
    "以余秋雨的散文笔法，就下面的主题写一段 200 字左右的文字。"
    "多用短句与四字短语，至少一处排比，结尾落在具体的物象上。\n"
    "主题：{theme}\n\n"
)

PREFIX_PROMPT = "以余秋雨的散文笔法，接着下面这段文字往下写，保持同样的句式和语气：\n{prefix}\n\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--theme", default=None)
    ap.add_argument("--prefix", default=None)
    ap.add_argument("--num", type=int, default=2)
    ap.add_argument("--out", default=None, help="把生成结果以 UTF-8 写入文件")
    ap.add_argument("--seed", type=int, default=0,
                    help="固定种子，多个 checkpoint 才能用同一随机序列对比")
    ap.add_argument("--max-new-tokens", type=int, default=320)
    ap.add_argument("--temperature", type=float, default=0.75)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--repetition-penalty", type=float, default=1.1)
    args = ap.parse_args()

    if not args.theme and not args.prefix:
        raise SystemExit("give --theme or --prefix")

    tok_path = args.adapter if (Path(args.adapter) / "tokenizer_config.json").exists() else args.base
    tok = AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True)
    torch.manual_seed(args.seed)
    model = AutoModelForCausalLM.from_pretrained(
        args.base, dtype=torch.bfloat16, device_map={"": 0},
        use_kernels=False, trust_remote_code=True)
    model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    prompt = THEME_PROMPT.format(theme=args.theme) if args.theme else PREFIX_PROMPT.format(prefix=args.prefix)
    ids = tok(prompt, return_tensors="pt").to(model.device)

    texts = []
    for i in range(args.num):
        with torch.no_grad():
            out = model.generate(
                **ids,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                pad_token_id=tok.pad_token_id or tok.eos_token_id,
            )
        text = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        texts.append(text.strip())
        print(f"\n--- {i + 1} ---\n{text.strip()}")

    if args.out:
        Path(args.out).write_text("\n\n".join(texts), encoding="utf-8")
        print(f"\n[saved to {args.out}]")


if __name__ == "__main__":
    main()
