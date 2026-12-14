"""Rebuild a shared train-only BPE from locally cached lossless token streams.

Discard the first partial validation document left by the legacy token split.
Reserve complete validation documents for model testing and writing evaluation.
No network access or copyrighted style corpus is involved.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer,models,decoders,pre_tokenizers,trainers


def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def documents(path,tok,eot,skip_first=False):
    data=np.memmap(path,dtype=np.uint16,mode='r')
    start=0
    first=True
    for offset in range(0,len(data),1_000_000):
        block=data[offset:offset+1_000_000]
        ends=np.flatnonzero(block==eot)+offset
        for end in ends:
            if not (first and skip_first) and end>start:
                yield tok.decode(data[start:end].tolist(),skip_special_tokens=True)
            first=False
            start=int(end)+1
    # Drop the final partial document from both streams, keeping the holdout disjoint.


def main():
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument('--source',required=True)
    ap.add_argument('--out',required=True)
    ap.add_argument('--vocab-size',type=int,default=8192)
    args=ap.parse_args()
    source,out=Path(args.source),Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    oldmeta=json.loads((source/'meta.json').read_text(encoding='utf-8-sig'))
    oldtok=Tokenizer.from_file(str(source/'tokenizer.json'))
    eot=oldmeta['eot_id']
    raw=out/'train_documents.jsonl'
    count=0
    with raw.open('w',encoding='utf-8') as f:
        for doc in documents(source/'train.bin',oldtok,eot):
            f.write(json.dumps(doc,ensure_ascii=False)+'\n');count+=1
    print(f'Recovered {count} complete training documents',flush=True)
    def training_docs():
        with raw.open(encoding='utf-8') as f:
            for line in f:yield json.loads(line)
    tok=Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder=decoders.ByteLevel()
    tok.train_from_iterator(training_docs(),trainer=trainers.BpeTrainer(
        vocab_size=args.vocab_size,special_tokens=['<|endoftext|>'],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),show_progress=False),length=count)
    tok.save(str(out/'tokenizer.json'))
    neweot=tok.token_to_id('<|endoftext|>')
    def write_tokens(docs,path):
        n=0;batch=[]
        def flush(f,items):
            values=[]
            for enc in tok.encode_batch(items):values.extend(enc.ids);values.append(neweot)
            a=np.asarray(values,dtype=np.uint16);f.write(a.tobytes());return len(a)
        with path.open('wb') as f:
            for d in docs:
                batch.append(d)
                if len(batch)==512:n+=flush(f,batch);batch=[]
            if batch:n+=flush(f,batch)
        return n
    ntrain=write_tokens(training_docs(),out/'train.bin')
    held=list(documents(source/'val.bin',oldtok,eot,skip_first=True))
    if len(held)<320:raise ValueError('Need >=320 complete heldout documents')
    test,writing,dev=held[:128],held[128:192],held[192:]
    (out/'test.txt').write_text('\n\n'.join(test),encoding='utf-8')
    (out/'dev.txt').write_text('\n\n'.join(dev[:128]),encoding='utf-8')
    (out/'writing_documents.json').write_text(json.dumps(writing,ensure_ascii=False),encoding='utf-8')
    nval=write_tokens(dev,out/'val.bin')
    meta=dict(tokenizer='bpe',vocab_size=tok.get_vocab_size(),tokenizer_file='tokenizer.json',
              eot_id=neweot,sep='<|endoftext|>',train_tokens=ntrain,val_tokens=nval,
              tokenizer_fit_scope='complete_training_documents_only',train_documents=count,
              test_documents=128,writing_documents=64,dev_documents=len(dev),
              legacy_boundary_documents_dropped=True,source_sha256={p:file_sha(source/p) for p in ('train.bin','val.bin','tokenizer.json')})
    (out/'meta.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print(f'Rebuilt train={ntrain:,} tokens; dev={nval:,}; test/writing/dev documents disjoint',flush=True)


if __name__=='__main__':main()
