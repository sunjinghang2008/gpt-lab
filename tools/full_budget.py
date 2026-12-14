"""Resumable full-size 2x2 budget matrix with paired training trajectories.

One 10k-step trajectory per data pool/seed supplies 5k and 10k endpoints.
Constant LR, fixed warmup and separate sampling RNGs make the prefix shared.
Effective batch remains 64 x 256 tokens; no benchmark is silently shortened.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model import GPT,GPTConfig
from sample import build_tokenizer
from train import lr_at
from tools.evaluation import score_text


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def atomic_json(path,data):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2),encoding='utf-8');tmp.replace(path)


def atomic_save(path,data):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    torch.save(data,tmp);tmp.replace(path)


def sample_batch(data,pool,batch,block,rng,device):
    indices=rng.integers(0,pool-block,size=batch)
    a=np.asarray(data[indices[:,None]+np.arange(block+1)[None,:]],dtype=np.int64)
    all_ids=torch.from_numpy(a).to(device)
    return all_ids[:,:-1],all_ids[:,1:]


def train_trajectory(data,pool,seed,cfg,endpoints,out,device,batch_size,save_every):
    run=out/f'pool{pool}_seed{seed}'
    run.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    mcfg=GPTConfig(**cfg['model'])
    tcfg=cfg['train']
    model=GPT(mcfg).to(device)
    decay=[p for p in model.parameters() if p.ndim>=2]
    no_decay=[p for p in model.parameters() if p.ndim<2]
    opt=torch.optim.AdamW([{'params':decay,'weight_decay':tcfg['weight_decay']},
                          {'params':no_decay,'weight_decay':0.}],lr=tcfg['lr'],betas=(.9,.95),
                         fused=str(device).startswith('cuda'))
    grad_accum=64//batch_size
    start=0
    last=run/'resume.pt'
    if last.exists():
        ckpt=torch.load(last,map_location=device,weights_only=False)
        if ckpt['config']!=cfg or ckpt['pool']!=pool or ckpt['seed']!=seed:
            raise ValueError('Resume identity mismatch')
        model.load_state_dict(ckpt['model']);opt.load_state_dict(ckpt['optimizer'])
        rng.bit_generator.state=ckpt['numpy_rng']
        torch.set_rng_state(ckpt['torch_rng'].cpu())
        if str(device).startswith('cuda'):torch.cuda.set_rng_state_all([s.cpu() for s in ckpt['cuda_rng']])
        start=ckpt['step']
        print(f'Resume pool={pool} seed={seed} at step {start}',flush=True)
        del ckpt
    fields=['step','loss','tokens_seen','tokens_per_sec','elapsed_s','peak_vram_gb']
    metrics=run/'metrics.csv'
    if metrics.exists():
        with metrics.open(newline='',encoding='utf-8') as f:old=list(csv.DictReader(f))
        with metrics.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
            w.writerows(r for r in old if int(r['step'])<=start)
    else:
        with metrics.open('w',newline='',encoding='utf-8') as f:csv.DictWriter(f,fieldnames=fields).writeheader()
    if str(device).startswith('cuda'):torch.cuda.reset_peak_memory_stats()
    tick=time.perf_counter();logged=start;total_start=tick
    model.train()
    for step in range(start,max(endpoints)):
        lr=lr_at(step,tcfg['lr'],tcfg['lr'],tcfg['warmup_steps'],max(endpoints))
        for group in opt.param_groups:group['lr']=lr
        opt.zero_grad(set_to_none=True)
        loss_sum=torch.zeros((),device=device)
        for _ in range(grad_accum):
            x,y=sample_batch(data,pool,batch_size,mcfg.block_size,rng,device)
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=str(device).startswith('cuda')):
                _,loss=model(x,y);loss=loss/grad_accum
            loss.backward();loss_sum+=loss.detach()
        torch.nn.utils.clip_grad_norm_(model.parameters(),tcfg['grad_clip'])
        opt.step()
        current=step+1
        if current%50==0 or current in endpoints or current==start+1:
            if str(device).startswith('cuda'):torch.cuda.synchronize()
            now=time.perf_counter();rate=(current-logged)*64*mcfg.block_size/max(now-tick,1e-9)
            loss_value=float(loss_sum.item())
            if not np.isfinite(loss_value):raise FloatingPointError('Non-finite training loss')
            row=dict(step=current,loss=loss_value,tokens_seen=current*64*mcfg.block_size,
                     tokens_per_sec=rate,elapsed_s=now-total_start,
                     peak_vram_gb=torch.cuda.max_memory_allocated()/1e9 if str(device).startswith('cuda') else 0)
            with metrics.open('a',newline='',encoding='utf-8') as f:csv.DictWriter(f,fieldnames=fields).writerow(row)
            atomic_json(out/'progress.json',dict(pool=pool,seed=seed,**row))
            print(f'pool={pool} seed={seed} step={current}/{max(endpoints)} loss={loss_value:.4f} {rate:.0f} tok/s',flush=True)
            tick=now;logged=current
        if current in endpoints:
            atomic_save(run/f'step_{current}.pt',dict(model=model.state_dict(),config=mcfg.to_dict(),step=current))
        if current%save_every==0 or current in endpoints:
            atomic_save(last,dict(model=model.state_dict(),optimizer=opt.state_dict(),step=current,
                                 config=cfg,pool=pool,seed=seed,numpy_rng=rng.bit_generator.state,
                                 torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if str(device).startswith('cuda') else []))
            if str(device).startswith('cuda'):torch.cuda.synchronize()
            tick=time.perf_counter();logged=current
    del model,opt
    if str(device).startswith('cuda'):torch.cuda.empty_cache()


def main():
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument('--data',required=True)
    ap.add_argument('--out',required=True)
    ap.add_argument('--config',default='configs/small.json')
    ap.add_argument('--pools',default='51000000,all')
    ap.add_argument('--steps',default='5000,10000')
    ap.add_argument('--seeds',default='0,1,2')
    ap.add_argument('--batch-size',type=int,default=32)
    ap.add_argument('--save-every',type=int,default=1000)
    ap.add_argument('--device',default='cuda')
    args=ap.parse_args()
    if args.batch_size not in (8,16,32,64) or args.save_every<1:ap.error('Invalid batch or checkpoint interval')
    torch.set_num_threads(4)
    data_root,out=Path(args.data).resolve(),Path(args.out).resolve()
    meta=json.loads((data_root/'meta.json').read_text(encoding='utf-8-sig'))
    data=np.memmap(data_root/'train.bin',dtype=np.uint16,mode='r')
    pools=sorted(set(len(data) if p=='all' else int(p) for p in args.pools.split(',')))
    endpoints=sorted(set(map(int,args.steps.split(','))))
    seeds=list(map(int,args.seeds.split(',')))
    if len(pools)!=2 or min(pools)<1 or max(pools)>len(data) or len(endpoints)!=2 or min(endpoints)<1 or not seeds:
        ap.error('Need two pools, two positive endpoints and seeds')
    cfg=json.loads(Path(args.config).read_text(encoding='utf-8-sig'))
    cfg['model']['vocab_size']=meta['vocab_size']
    cfg['train'].update(batch_size=args.batch_size,grad_accum=64//args.batch_size,
                        min_lr=cfg['train']['lr'],max_steps=max(endpoints),dtype='bfloat16')
    identity=dict(config=cfg,pools=pools,endpoints=endpoints,seeds=seeds,
                  train_sha256=sha(data_root/'train.bin'),tokenizer_sha256=sha(data_root/'tokenizer.json'),
                  test_sha256=sha(data_root/'test.txt'),dev_sha256=sha(data_root/'dev.txt'),
                  source_sha256={p:sha(Path(__file__).resolve().parents[1]/p) for p in ('model.py','tools/full_budget.py','tools/evaluation.py')},
                  tokenizer_fit_scope=meta['tokenizer_fit_scope'])
    out.mkdir(parents=True,exist_ok=True)
    manifest=out/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())!=identity:raise ValueError('Experiment identity changed')
    atomic_json(manifest,identity)
    encode,_=build_tokenizer(data_root,meta)
    test=(data_root/'test.txt').read_text(encoding='utf-8')
    dev=(data_root/'dev.txt').read_text(encoding='utf-8')
    result_path=out/'results.json'
    results=json.loads(result_path.read_text()) if result_path.exists() else []
    done={(r['pool'],r['seed'],r['steps']) for r in results}
    for pool in pools:
        for seed in seeds:
            if all((pool,seed,s) in done for s in endpoints):continue
            train_trajectory(data,pool,seed,cfg,endpoints,out,args.device,args.batch_size,args.save_every)
            for step in endpoints:
                if (pool,seed,step) in done:continue
                path=out/f'pool{pool}_seed{seed}'/f'step_{step}.pt'
                ckpt=torch.load(path,map_location=args.device,weights_only=False)
                model=GPT(GPTConfig(**ckpt['config'])).to(args.device);model.load_state_dict(ckpt['model'])
                row=dict(pool=pool,seed=seed,steps=step,tokens_seen=step*64*cfg['model']['block_size'],
                         checkpoint=str(path.relative_to(out)),**score_text(model,encode,test,args.device))
                row['dev_bpb']=score_text(model,encode,dev,args.device)['bpb']
                results.append(row);done.add((pool,seed,step));atomic_json(result_path,results)
                print(f'EVALUATED pool={pool} seed={seed} step={step} BPB={row["bpb"]:.5f} dev={row["dev_bpb"]:.5f}',flush=True)
                del model,ckpt
                if args.device.startswith('cuda'):torch.cuda.empty_cache()
    summary=[]
    for pool in pools:
        for step in endpoints:
            selected=[r for r in results if r['pool']==pool and r['steps']==step]
            summary.append(dict(pool=pool,steps=step,seeds=len(selected),
                                mean_bpb=float(np.mean([r['bpb'] for r in selected])),
                                std_bpb=float(np.std([r['bpb'] for r in selected]))))
    atomic_json(out/'summary.json',summary)
    best=min(results,key=lambda r:r['dev_bpb'])
    atomic_json(out/'selected_checkpoint.json',dict(selection='minimum DEV BPB, not test BPB',**best))
    atomic_json(out/'completed.json',dict(conditions=len(results),trajectories=len(pools)*len(seeds),complete=True))
    print('FULL MATRIX COMPLETE',flush=True)


if __name__=='__main__':main()
