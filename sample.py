"""Generate text from a checkpoint, and play with decoding knobs.

    python sample.py --ckpt runs/tiny/last.pt --data-dir data/tinystories_bpe \
        --prompt "Once upon a time" --max-new-tokens 200 --temperature 0.8 --top-p 0.95

Knobs, in the order they usually matter:
    temperature        : flattens (>1) or sharpens (<1) the distribution
    top_p (nucleus)    : keep the smallest set of tokens whose mass exceeds p
    top_k              : hard cap on candidates
    repetition_penalty : divide logits of already-seen tokens (>1 discourages loops)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from model import GPT, GPTConfig


def build_tokenizer(data_dir: Path, meta: dict):
    if meta.get("tokenizer") == "bpe":
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(data_dir / meta["tokenizer_file"]))

        def encode(s: str):
            return tok.encode(s).ids

        def decode(ids):
            return tok.decode(ids)

        return encode, decode

    itos = meta["itos"]
    stoi = {c: i for i, c in enumerate(itos)}

    def encode(s: str):
        return [stoi[c] for c in s if c in stoi]

    def decode(ids):
        return "".join(itos[i] for i in ids if 0 <= i < len(itos))

    return encode, decode


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", default="data/tinystories_bpe")
    ap.add_argument("--prompt", default="Once upon a time")
    ap.add_argument("--num-samples", type=int, default=3)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = GPTConfig(**ckpt["config"])
    model = GPT(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    data_dir = Path(args.data_dir)
    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8-sig"))
    encode, decode = build_tokenizer(data_dir, meta)

    prompt_ids = encode(args.prompt)
    if not prompt_ids:
        prompt_ids = [0]
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device).repeat(args.num_samples, 1)

    with torch.no_grad():
        out = model.generate(
            idx,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
        )

    print(f"checkpoint: {args.ckpt} (step {ckpt.get('step')}, {model.num_params()/1e6:.1f}M params)")
    eot_id = meta.get("eot_id")
    for i in range(out.size(0)):
        ids = out[i].tolist()
        hit = eot_id is not None and eot_id in ids
        if hit:
            # the model declared "this story is over" -- respect it
            ids = ids[:ids.index(eot_id)]
        print(f"\n--- sample {i} ---" + ("  [stopped at <|endoftext|>]" if hit else ""))
        print(decode(ids))


if __name__ == "__main__":
    main()
