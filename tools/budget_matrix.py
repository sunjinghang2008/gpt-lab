"""Build and optionally execute a 2x2 data-pool/training-budget experiment.

One tokenizer, nested token pools, disjoint dev/test ranges, identical seeds,
model, optimizer and batch. Constant LR isolates training-duration changes.
Source train.bin/val.bin must already be separate; provenance is recorded.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--source-data", required=True)
    ap.add_argument("--config", default="configs/small.json")
    ap.add_argument("--pools", default="51000000,114000000")
    ap.add_argument("--steps", default="5000,10000")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--test-tokens", type=int, default=4096)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", required=True)
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()
    pools = sorted(set(map(int,args.pools.split(","))))
    steps = sorted(set(map(int,args.steps.split(","))))
    seeds = list(map(int,args.seeds.split(",")))
    if len(pools)!=2 or len(steps)!=2 or min(pools+steps)<1 or not seeds or args.test_tokens<2:
        ap.error("Provide two positive pool sizes, two step budgets, and seeds")
    source, out = Path(args.source_data).resolve(), Path(args.out).resolve()
    meta = json.loads((source/"meta.json").read_text(encoding="utf-8-sig"))
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    cfg["model"]["vocab_size"] = meta["vocab_size"]
    cfg["train"]["min_lr"] = cfg["train"]["lr"]
    cfg["train"]["dtype"] = "bfloat16" if args.device!="cpu" else "float32"
    cfg["train"]["eval_interval"] = min(steps)
    cfg["train"]["log_interval"] = max(1,min(steps)//4)
    raw = np.memmap(source/"train.bin",dtype=np.uint16,mode="r")
    val = np.memmap(source/"val.bin",dtype=np.uint16,mode="r")
    if max(pools)>len(raw) or min(pools)<=cfg["model"]["block_size"]+1:
        ap.error(f"Invalid pools for {len(raw)} source tokens/context")
    gap = cfg["model"]["block_size"]+1
    if len(val)<args.test_tokens+gap*3:
        ap.error("Validation corpus too small for disjoint dev/test ranges")
    out.mkdir(parents=True,exist_ok=False)
    test_ids = val[:args.test_tokens]
    dev_ids = val[args.test_tokens+gap:]
    from sample import build_tokenizer
    _,decode = build_tokenizer(source,meta)
    text = decode(test_ids.tolist())
    (out/"test.txt").write_text(text,encoding="utf-8")
    plan = []
    for pool in pools:
        data = out/"data"/str(pool)
        data.mkdir(parents=True)
        raw[:pool].tofile(data/"train.bin")
        dev_ids.tofile(data/"val.bin")
        (data/"meta.json").write_text(json.dumps(dict(meta,train_tokens=pool,val_tokens=len(dev_ids))),encoding="utf-8")
        if meta.get("tokenizer_file"):
            shutil.copyfile(source/meta["tokenizer_file"],data/meta["tokenizer_file"])
        for budget in steps:
            for seed in seeds:
                name=f"pool{pool}_steps{budget}_seed{seed}"
                config=json.loads(json.dumps(cfg))
                config["train"]["max_steps"]=budget
                config_path=out/f"{name}.json"
                config_path.write_text(json.dumps(config,indent=2),encoding="utf-8")
                cmd=[sys.executable,str(Path(__file__).resolve().parents[1]/"train.py"),"--config",str(config_path),
                     "--data-dir",str(data),"--out-dir",str(out/"runs"),"--run-name",name,
                     "--seed",str(seed),"--device",args.device,"--keep-ckpts","0"]
                plan.append(dict(name=name,pool=pool,steps=budget,seed=seed,data=str(data),command=cmd))
    manifest={"arguments":vars(args),"source_train_sha256":sha(source/"train.bin"),
              "source_sha256":{p:sha(Path(__file__).resolve().parents[1]/p) for p in
                                ("train.py","model.py","tools/evaluation.py","tools/budget_matrix.py")},
              "source_val_sha256":sha(source/"val.bin"),"source_meta_sha256":sha(source/"meta.json"),
              "tokenizer_sha256":sha(source/meta["tokenizer_file"]) if meta.get("tokenizer_file") else None,
              "tokenizer_fit_scope":meta.get("tokenizer_fit_scope","legacy/unknown"),
              "test_sha256":sha(out/"test.txt"),"test_source_token_range":[0,len(test_ids)],
              "dev_source_token_range":[args.test_tokens+gap,len(val)],"plan":plan}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(f"Planned {len(plan)} runs in {out}",flush=True)
    if not args.execute:
        return
    import torch
    from model import GPT,GPTConfig
    from tools.evaluation import score_text
    device=("cuda" if torch.cuda.is_available() else "cpu") if args.device=="auto" else args.device
    results=[]
    env=dict(os.environ,OMP_NUM_THREADS="4",MKL_NUM_THREADS="4")
    for row in plan:
        with (out/f"{row['name']}.log").open("w",encoding="utf-8") as log:
            subprocess.run(row["command"],check=True,stdout=log,stderr=subprocess.STDOUT,env=env)
        ckpt=torch.load(out/"runs"/row["name"]/"last.pt",map_location=device,weights_only=False)
        model=GPT(GPTConfig(**ckpt["config"])).to(device)
        model.load_state_dict(ckpt["model"])
        encode,_=build_tokenizer(Path(row["data"]),meta)
        result={k:row[k] for k in ("name","pool","steps","seed")}
        result.update(score_text(model,encode,text,device))
        result["tokens_seen"]=row["steps"]*cfg["train"]["batch_size"]*cfg["train"]["grad_accum"]*cfg["model"]["block_size"]
        results.append(result)
        (out/"results.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
        print(f"{row['name']}: BPB={result['bpb']:.4f}",flush=True)
        del model,ckpt
    with (out/"summary.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=["pool","steps","mean_bpb","std_bpb","seeds"])
        writer.writeheader()
        for pool in pools:
            for budget in steps:
                values=[r["bpb"] for r in results if r["pool"]==pool and r["steps"]==budget]
                writer.writerow(dict(pool=pool,steps=budget,mean_bpb=float(np.mean(values)),std_bpb=float(np.std(values)),seeds=len(values)))


if __name__=="__main__":
    main()
