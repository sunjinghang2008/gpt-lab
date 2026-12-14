"""Export prefix-only candidate completions for eeg-lab/writing.py.

The model receives only each prefix, never the rest of the target sentence.
The target sentences determine which contexts are queried, not the suggestions.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from model import GPT,GPTConfig
from sample import build_tokenizer


def main():
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument("--ckpt",required=True)
    ap.add_argument("--data-dir",required=True)
    ap.add_argument("--target",action="append",default=[])
    ap.add_argument("--tasks-file",help="JSON task list; exports prefixes without giving future text to the model")
    ap.add_argument("--seed",type=int,default=2026)
    ap.add_argument("--samples",type=int,default=6)
    ap.add_argument("--new-tokens",type=int,default=10)
    ap.add_argument("--out",required=True)
    args=ap.parse_args()
    if args.samples<1 or args.new_tokens<1:
        ap.error("samples and new-tokens must be positive")
    torch.manual_seed(args.seed)
    device="cuda" if torch.cuda.is_available() else "cpu"
    ckpt=torch.load(args.ckpt,map_location=device,weights_only=False)
    model=GPT(GPTConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    data=Path(args.data_dir)
    meta=json.loads((data/"meta.json").read_text(encoding="utf-8-sig"))
    encode,decode=build_tokenizer(data,meta)
    targets=args.target or ([t['target'] for t in json.loads(Path(args.tasks_file).read_text(encoding='utf-8'))] if args.tasks_file else ["the little fox went home"])
    prefixes=sorted({t[:i] for t in targets for i in range(len(t))})
    bank={}
    for prefix in prefixes:
        ids=encode(prefix or "Once upon a time, ")
        idx=torch.tensor([ids],device=device,dtype=torch.long).repeat(args.samples,1)
        out=model.generate(idx,args.new_tokens,temperature=0.8,top_p=0.9)
        candidates=[]
        for row in out:
            suffix=decode(row[len(ids):].tolist()).lower()
            match=re.match(r" ?[a-z]+[ .,!?]",suffix)
            if match:
                phrase=match.group(0)
                if len(phrase)>1 and phrase not in candidates:
                    candidates.append(phrase)
        bank[prefix]=candidates[:3]
    payload={"model_config":ckpt["config"],"checkpoint_sha256":hashlib.sha256(Path(args.ckpt).read_bytes()).hexdigest(),
             "tokenizer_sha256":hashlib.sha256((data/"tokenizer.json").read_bytes()).hexdigest() if (data/"tokenizer.json").exists() else None,
             "seed":args.seed,"samples":args.samples,"new_tokens":args.new_tokens,
             "context_policy":"prefix only; empty prefix uses Once upon a time",
             "targets":targets,"suggestions":bank}
    Path(args.out).write_text(json.dumps(payload,indent=2),encoding="utf-8")
    print(f"Exported {len(bank)} prefix contexts")


if __name__=="__main__":
    main()
