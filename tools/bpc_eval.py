"""Evaluate checkpoints on frozen UTF-8 text with strided scoring.

Legacy --test-text DATA_DIR remains supported; --text-file is preferred.
Use repeated --run/--data-dir arguments for Windows absolute paths.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model import GPT, GPTConfig
from sample import build_tokenizer
from tools.evaluation import score_text


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("pairs", nargs="*", help="legacy relative RUN_DIR:DATA_DIR")
    ap.add_argument("--run", action="append", default=[])
    ap.add_argument("--data-dir", action="append", default=[])
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--text-file")
    group.add_argument("--test-text", help="legacy DATA_DIR")
    ap.add_argument("--max-tokens", type=int, default=300000)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--stride", type=int)
    ap.add_argument("--out")
    args = ap.parse_args()
    if len(args.run) != len(args.data_dir):
        ap.error("Supply one --data-dir for each --run")
    pairs = list(zip(args.run,args.data_dir)) + [p.split(":",1) for p in args.pairs]
    if not pairs or any(len(p)!=2 for p in pairs):
        ap.error("Provide checkpoint/data pairs")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device=="auto" else args.device
    if args.text_file:
        text = Path(args.text_file).read_text(encoding="utf-8")
    else:
        data = Path(args.test_text or pairs[0][1])
        meta = json.loads((data/"meta.json").read_text(encoding="utf-8-sig"))
        _, decode = build_tokenizer(data,meta)
        text = decode(np.memmap(data/"val.bin",dtype=np.uint16,mode="r")[:args.max_tokens].tolist())
    results = []
    for run,data in pairs:
        ckpt = torch.load(Path(run)/"last.pt",map_location=device,weights_only=False)
        model = GPT(GPTConfig(**ckpt["config"])).to(device)
        model.load_state_dict(ckpt["model"])
        meta = json.loads((Path(data)/"meta.json").read_text(encoding="utf-8-sig"))
        encode,_ = build_tokenizer(Path(data),meta)
        row = dict(run=run,**score_text(model,encode,text,device,args.stride))
        results.append(row)
        print(f"{run}: BPB={row['bpb']:.5f} BPC={row['bpc']:.5f}")
    if args.out:
        Path(args.out).write_text(json.dumps({"text_sha256":hashlib.sha256(text.encode()).hexdigest(),
                                             "results":results},indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
