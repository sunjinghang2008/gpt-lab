"""Turn "the samples looked better" into a number.

Generates N samples from each checkpoint with identical settings and reports:
    drift  : how many samples start a SECOND story ("Once upon a time" twice)
    stop   : how many samples emitted <|endoftext|> (only possible if the data
             had separators -- that is the whole point of the A/B)

    python tools/behavior_probe.py --n 16 \
        runs/tiny_v1:data/tinystories_bpe runs/tiny_v2_eot:data/tinystories_eot
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model import GPT, GPTConfig  # noqa: E402
from sample import build_tokenizer  # noqa: E402

PROMPT = "Once upon a time"


@torch.no_grad()
def generate(model, prompt_ids, n_samples: int, max_new: int, temperature: float, top_p: float):
    idx = torch.tensor([prompt_ids], dtype=torch.long, device="cuda").repeat(n_samples, 1)
    return model.generate(idx, max_new_tokens=max_new, temperature=temperature, top_p=top_p)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs", nargs="+", help="RUN_DIR:DATA_DIR")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    args = ap.parse_args()

    print(f"{'run':<18}{'drift':>8}{'stop@eot':>11}")
    for pair in args.pairs:
        run_dir, data_dir = pair.split(":", 1)
        ckpt = torch.load(Path(run_dir) / "last.pt", map_location="cuda", weights_only=False)
        model = GPT(GPTConfig(**ckpt["config"])).cuda()
        model.load_state_dict(ckpt["model"])
        model.eval()

        meta = json.loads((Path(data_dir) / "meta.json").read_text(encoding="utf-8-sig"))
        encode, decode = build_tokenizer(Path(data_dir), meta)
        eot_id = meta.get("eot_id")

        out = generate(model, encode(PROMPT), args.n, args.max_new_tokens,
                       args.temperature, args.top_p)
        drift = stops = 0
        for row in out:
            ids = row.tolist()
            hit = eot_id is not None and eot_id in ids
            if hit:
                stops += 1
                ids = ids[:ids.index(eot_id)]
            if decode(ids).count(PROMPT) > 1:
                drift += 1
        print(f"{Path(run_dir).name:<18}{drift:>5}/{args.n:<2}"
              f"{(stops if eot_id is not None else '-'):>8}/{args.n}")


if __name__ == "__main__":
    main()
