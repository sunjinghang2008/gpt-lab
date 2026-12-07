"""Compare models that use DIFFERENT tokenizers, without fooling yourself.

Absolute loss is not comparable across tokenizers: a model with a smaller
vocabulary pays more nats per token for the same text. Bits-per-character (BPC)
divides that out, so any two checkpoints can be ranked on the same held-out text.

    python tools/bpc_eval.py --test-text data/tinystories_eot450 \
        runs/tiny_v1:data/tinystories_bpe \
        runs/tiny_v2_eot:data/tinystories_eot \
        runs/small_25m:data/tinystories_eot \
        runs/small_25m_bigdata:data/tinystories_eot450

The test text is decoded from the FIRST pair's val.bin (those stories are then
re-tokenized by every other model's own tokenizer).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model import GPT, GPTConfig  # noqa: E402
from sample import build_tokenizer  # noqa: E402


def load_meta(data_dir: Path) -> dict:
    return json.loads((data_dir / "meta.json").read_text(encoding="utf-8-sig"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs", nargs="+", help="RUN_DIR:DATA_DIR")
    ap.add_argument("--test-text", default=None,
                    help="DATA_DIR whose val.bin becomes the shared test text "
                         "(default: first pair)")
    ap.add_argument("--max-tokens", type=int, default=300_000)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    pairs = [p.split(":", 1) for p in args.pairs]
    ref_dir = Path(args.test_text or pairs[0][1])
    ref_meta = load_meta(ref_dir)
    _, ref_decode = build_tokenizer(ref_dir, ref_meta)
    ref_ids = np.memmap(ref_dir / "val.bin", dtype=np.uint16, mode="r")[: args.max_tokens]
    test_text = ref_decode([int(i) for i in ref_ids])
    test_bytes = len(test_text.encode("utf-8"))
    print(f"test text: {test_bytes/1e6:.2f} MB of held-out stories "
          f"(decoded from {ref_dir} val.bin)\n")

    print(f"{'run':<20}{'params':>9}{'nats/tok':>10}{'chars/tok':>11}{'BPC':>8}")
    for run_dir, data_dir in pairs:
        ckpt = torch.load(Path(run_dir) / "last.pt", map_location=args.device, weights_only=False)
        model = GPT(GPTConfig(**ckpt["config"])).to(args.device)
        model.load_state_dict(ckpt["model"])
        model.eval()

        enc, _ = build_tokenizer(Path(data_dir), load_meta(Path(data_dir)))
        ids = torch.tensor(enc(test_text), dtype=torch.long, device=args.device)
        n_tokens = ids.numel()

        block = model.cfg.block_size
        total_nll = 0.0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for start in range(0, n_tokens - 1, block):
                chunk = ids[start:start + block + 1]
                if chunk.numel() < 2:
                    break
                _, loss = model(chunk[None, :-1], chunk[None, 1:])
                total_nll += loss.item() * (chunk.numel() - 1)

        nats_per_tok = total_nll / n_tokens
        chars_per_tok = test_bytes / n_tokens
        bpc = total_nll / math.log(2) / test_bytes
        print(f"{Path(run_dir).name:<20}{model.num_params()/1e6:>8.1f}M"
              f"{nats_per_tok:>10.4f}{chars_per_tok:>11.3f}{bpc:>8.4f}")


if __name__ == "__main__":
    main()
