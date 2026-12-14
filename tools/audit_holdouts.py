"""Remove exact document duplicates across train/test/dev/writing splits."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from rebuild_corpus import documents


def key(s):return hashlib.sha256(s.strip().encode('utf-8')).digest()


def main():
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument('--data',required=True);ap.add_argument('--legacy-source',required=True)
    args=ap.parse_args();data=Path(args.data);old=Path(args.legacy_source)
    hashes=set()
    with (data/'train_documents.jsonl').open(encoding='utf-8') as f:
        for line in f:hashes.add(key(json.loads(line)))
    meta=json.loads((old/'meta.json').read_text(encoding='utf-8-sig'))
    tok=Tokenizer.from_file(str(old/'tokenizer.json'))
    held=[];seen=set();duplicate_train=duplicate_held=0
    for doc in documents(old/'val.bin',tok,meta['eot_id'],skip_first=True):
        h=key(doc)
        if h in hashes:duplicate_train+=1;continue
        if h in seen:duplicate_held+=1;continue
        seen.add(h);held.append(doc)
    test,writing,dev=held[:128],held[128:192],held[192:]
    for name,docs in [('test',test),('writing',writing),('dev',dev)]:
        (data/f'{name}_documents.json').write_text(json.dumps(docs,ensure_ascii=False),encoding='utf-8')
    (data/'test.txt').write_text('\n\n'.join(test),encoding='utf-8')
    (data/'dev.txt').write_text('\n\n'.join(dev[:128]),encoding='utf-8')
    new=Tokenizer.from_file(str(data/'tokenizer.json'));eot=new.token_to_id('<|endoftext|>')
    n=0
    with (data/'val.bin').open('wb') as f:
        for start in range(0,len(dev),512):
            ids=[]
            for enc in new.encode_batch(dev[start:start+512]):ids.extend(enc.ids);ids.append(eot)
            a=np.asarray(ids,dtype=np.uint16);n+=len(a);f.write(a.tobytes())
    m=json.loads((data/'meta.json').read_text(encoding='utf-8'))
    m.update(val_tokens=n,dev_documents=len(dev),deduplication={'unique_training_documents':len(hashes),
             'discarded_train_overlaps':duplicate_train,'discarded_holdout_duplicates':duplicate_held,
             'test_writing_dev_disjoint':True})
    (data/'meta.json').write_text(json.dumps(m,indent=2),encoding='utf-8')
    print(json.dumps(m['deduplication']),flush=True)


if __name__=='__main__':main()
