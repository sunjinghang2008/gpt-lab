"""Whole-word-context reranking for partial-word completion.

Never append a completion to an unstable mid-BPE-word tokenization. Score whole
words from the preceding complete-word context, filter by typed characters,
then return suffixes. Relative scores are lexicon-normalized heuristics, not
calibrated probabilities. All lexical frequencies come from training text.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import re
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model import GPT,GPTConfig
from sample import build_tokenizer


def prefix_parts(prefix):
    match=re.search(r'[a-z]+$',prefix.lower())
    return (prefix[:match.start()].rstrip(),match.group()) if match else (prefix.rstrip(),'')


def lexical_candidates(prefix,lexicon,limit=96):
    _,partial=prefix_parts(prefix)
    if len(partial)<2:return []
    return [w for w in lexicon if w.startswith(partial) and len(w)>len(partial)][:limit]


@torch.no_grad()
def score_words(model,encode,context,words,eot,device,batch_size=8):
    base=encode(context) if context else [eot]
    sequences=[]
    for word in words:
        whole=encode(context+' '+word) if context else [eot]+encode(word)
        if whole[:len(base)]!=base:raise ValueError('Unstable complete-word context tokenization')
        crop=max(0,len(whole)-model.cfg.block_size-1)
        sequences.append((whole[crop:],max(0,len(base)-1-crop)))
    scores=[]
    for start in range(0,len(sequences),batch_size):
        chunk=sequences[start:start+batch_size];width=max(len(s)-1 for s,_ in chunk)
        xx=torch.full((len(chunk),width),eot,dtype=torch.long,device=device)
        yy=torch.full_like(xx,-1)
        for i,(seq,ignore) in enumerate(chunk):
            xx[i,:len(seq)-1]=torch.tensor(seq[:-1],device=device)
            yy[i,:len(seq)-1]=torch.tensor(seq[1:],device=device)
            yy[i,:ignore]=-1
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=str(device).startswith('cuda')):
            logits,_=model(xx,yy)
        nll=F.cross_entropy(logits.float().reshape(-1,logits.shape[-1]),yy.reshape(-1),ignore_index=-1,reduction='none').reshape_as(yy).sum(1)
        scores.extend((-nll).cpu().tolist())
    return np.asarray(scores)


def build_tasks(documents):
    tasks=[];seen=set()
    for i,doc in enumerate(documents):
        for sentence in re.split(r'[.!?]',doc):
            target=re.sub(r'[^a-z ]',' ',sentence.lower())
            target=' '.join(target.split())
            if 4<=len(target.split())<=12 and 16<=len(target)<=64 and target not in seen:
                seen.add(target);tasks.append(dict(id=f'doc{i}',split='dev' if i%2==0 else 'test',
                    target=target+'.',document_sha256=hashlib.sha256(doc.encode()).hexdigest()));break
    return tasks


def main():
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument('--data',required=True);ap.add_argument('--ckpt')
    ap.add_argument('--out',required=True);ap.add_argument('--device',default='cuda')
    ap.add_argument('--build-only',action='store_true');ap.add_argument('--limit',type=int,default=96)
    args=ap.parse_args();root,out=Path(args.data),Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    lex_path=out/'lexicon.json'
    if not lex_path.exists():
        counts=Counter()
        with (root/'train_documents.jsonl').open(encoding='utf-8') as f:
            for line in f:counts.update(w for w in re.findall(r'[a-z]+',json.loads(line).lower()) if 3<=len(w)<=20)
        lexicon=[w for w,n in counts.most_common(30000) if n>=5]
        lex_path.write_text(json.dumps(lexicon),encoding='utf-8')
    else:lexicon=json.loads(lex_path.read_text(encoding='utf-8'))
    tasks=build_tasks(json.loads((root/'writing_documents.json').read_text(encoding='utf-8')))
    tasks.append(dict(id='manual_demo',split='demo',target='the little fox went home.'))
    (out/'tasks.json').write_text(json.dumps(tasks,indent=2),encoding='utf-8')
    print(f'Lexicon {len(lexicon)}; writing tasks {len(tasks)} (dev/test document split)',flush=True)
    if args.build_only:return
    if not args.ckpt:ap.error('--ckpt required for export')
    torch.set_num_threads(2)
    meta=json.loads((root/'meta.json').read_text(encoding='utf-8'))
    encode,_=build_tokenizer(root,meta)
    ckpt=torch.load(args.ckpt,map_location=args.device,weights_only=False)
    model=GPT(GPTConfig(**ckpt['config'])).to(args.device);model.load_state_dict(ckpt['model']);model.eval()
    prefixes=sorted({t['target'][:i] for t in tasks for i in range(len(t['target']))})
    bank={};scores={};cache={}
    for index,prefix in enumerate(prefixes):
        words=lexical_candidates(prefix,lexicon,args.limit)
        if not words:continue
        context,partial=prefix_parts(prefix)
        # Capitalized first words are common in training; output stays lowercase.
        variants=[(w,w.capitalize() if not context else w) for w in words]
        values=score_words(model,encode,context,[v for _,v in variants],meta['eot_id'],args.device)
        relative=np.exp(values-values.max());relative/=relative.sum()
        order=np.argsort(-relative)[:2]
        bank[prefix]=[words[i][len(partial):]+' ' for i in order]
        scores[prefix]=[float(relative[i]) for i in order]
        if index%100==0:
            print(f'Candidates {index}/{len(prefixes)}',flush=True)
            (out/'candidate_progress.json').write_text(json.dumps(dict(prefix=index,total=len(prefixes))),encoding='utf-8')
    h=hashlib.sha256()
    with Path(args.ckpt).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    payload=dict(method='whole-word context + partial-word lexicon reranking',
                 checkpoint_sha256=h.hexdigest(),tokenizer_sha256=hashlib.sha256((root/'tokenizer.json').read_bytes()).hexdigest(),
                 score_semantics='relative score within truncated training lexicon; not calibrated probability',
                 lexicon_limit=args.limit,tasks=tasks,suggestions=bank,relative_scores=scores)
    (out/'candidates.json').write_text(json.dumps(payload,indent=2),encoding='utf-8')
    print(f'Candidate export complete: {len(bank)} contexts',flush=True)


if __name__=='__main__':main()
