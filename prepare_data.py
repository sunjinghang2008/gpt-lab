"""Turn raw text into train.bin / val.bin (uint16 token ids) + meta.json.

Two tokenizers, on purpose -- comparing them is one of the 30-day experiments:
    char : vocabulary = every distinct character. No training needed, long sequences.
    bpe  : byte-level BPE trained on your corpus. Shorter sequences, more params
           spent on content instead of spelling.

`--sep` inserts a document separator (default `<|endoftext|>`) between stories.
Without it the model has no idea where one story ends and the next begins, so it
will happily drift into a new story mid-generation. Its id is stored in meta.json
as `eot_id` so sample.py can cut the output there.

Examples
--------
    python prepare_data.py --dataset tinystories --max-mb 200
    python prepare_data.py --dataset tinystories --max-mb 200 --sep "<|endoftext|>" --out-dir data/tinystories_eot
    python prepare_data.py --input data/shakespeare.txt --tokenizer char
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np


def load_docs(args) -> list[str]:
    if args.input:
        text = Path(args.input).read_text(encoding="utf-8-sig")
        print(f"loaded {len(text)/1e6:.1f}M chars from {args.input}")
        return [text]

    # HF is slow or blocked in some networks; the mirror usually works.
    if not os.environ.get("HF_ENDPOINT"):
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    from datasets import load_dataset

    print("downloading roneneldan/TinyStories ...")
    ds = load_dataset("roneneldan/TinyStories", split="train")
    limit = args.max_mb * 1024 * 1024
    docs, total = [], 0
    for row in ds:
        t = row["text"]
        docs.append(t)
        total += len(t.encode("utf-8"))
        if total >= limit:
            break
    print(f"loaded {len(docs):,} documents ({total/1e6:.1f}MB of text)")
    return docs


def encode_char(docs: list[str], sep: str | None):
    if sep:
        raise SystemExit("--sep is only supported with --tokenizer bpe")
    text = "\n\n".join(docs)
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    ids = np.array([stoi[c] for c in text], dtype=np.uint16)
    meta = {"tokenizer": "char", "vocab_size": len(chars), "itos": chars, "eot_id": None}
    return ids, meta


def encode_bpe(docs: list[str], vocab_size: int, out_dir: Path, sep: str | None):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=[sep] if sep else [],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    # Train on the raw documents, so the separator never pollutes the merges.
    tok.train_from_iterator(docs, trainer=trainer)
    tok.save(str(out_dir / "tokenizer.json"))

    eot_id = tok.token_to_id(sep) if sep else None
    if sep and eot_id is None:
        raise SystemExit(f"tokenizer did not reserve a token for {sep!r}")

    # Group documents so the separator never straddles an encode() boundary.
    joint = sep if sep else "\n\n"
    groups, buf, size = [], [], 0
    for d in docs:
        buf.append(d)
        size += len(d)
        if size >= 2_000_000:
            groups.append(joint.join(buf))
            buf, size = [], 0
    if buf:
        groups.append(joint.join(buf))

    chunks = []
    for i, g in enumerate(groups):
        chunks.append(np.asarray(tok.encode(g).ids, dtype=np.uint16))
        print(f"  encoded {i / len(groups):5.1%}", end="\r")
    ids = np.concatenate(chunks)

    meta = {
        "tokenizer": "bpe",
        "vocab_size": tok.get_vocab_size(),
        "tokenizer_file": "tokenizer.json",
        "eot_id": eot_id,
        "sep": sep,
    }
    return ids, meta


def split_documents(docs, fraction, seed=2026):
    """Split before tokenizer fitting; preserve whole documents when available."""
    if not 0 < fraction < 1:
        raise ValueError("val-fraction must be between zero and one")
    if len(docs) < 2:
        text = docs[0]
        cut = int(len(text)*(1-fraction))
        if cut < 1 or cut >= len(text):
            raise ValueError("Input too short to split")
        return [text[:cut]], [text[cut:]]
    order = np.random.default_rng(seed).permutation(len(docs))
    nval = max(1, min(len(docs)-1, int(len(docs)*fraction)))
    held = set(order[:nval].tolist())
    return [d for i,d in enumerate(docs) if i not in held], [d for i,d in enumerate(docs) if i in held]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, default=None, help="tinystories")
    ap.add_argument("--input", type=str, default=None, help="path to a .txt file")
    ap.add_argument("--max-mb", type=int, default=200)
    ap.add_argument("--tokenizer", choices=["char", "bpe"], default="bpe")
    ap.add_argument("--vocab-size", type=int, default=8192)
    ap.add_argument("--sep", type=str, default=None,
                    help="document separator, e.g. '<|endoftext|>' (bpe only)")
    ap.add_argument("--out-dir", type=str, default=None)
    ap.add_argument("--val-fraction", type=float, default=0.01)
    ap.add_argument("--split-seed", type=int, default=2026)
    args = ap.parse_args()

    if not args.dataset and not args.input:
        ap.error("give --dataset tinystories or --input path.txt")

    name = args.dataset or Path(args.input).stem
    suffix = "eot" if args.sep else args.tokenizer
    out_dir = Path(args.out_dir or f"data/{name}_{suffix}")
    out_dir.mkdir(parents=True, exist_ok=True)

    docs = load_docs(args)
    if args.tokenizer == "char":
        ids, meta = encode_char(docs, args.sep)
    else:
        from tokenizers import Tokenizer
        train_docs, val_docs = split_documents(docs, args.val_fraction, args.split_seed)
        train_ids, meta = encode_bpe(train_docs, args.vocab_size, out_dir, args.sep)
        tok = Tokenizer.from_file(str(out_dir/"tokenizer.json"))
        sep = args.sep or "\n\n"
        val_ids = np.asarray(tok.encode(sep.join(val_docs)).ids, dtype=np.uint16)
        import hashlib
        meta.update(tokenizer_fit_scope="train_documents_only", split_seed=args.split_seed,
                    train_documents=len(train_docs), val_documents=len(val_docs),
                    train_text_sha256=hashlib.sha256(sep.join(train_docs).encode()).hexdigest(),
                    val_text_sha256=hashlib.sha256(sep.join(val_docs).encode()).hexdigest())

    if args.tokenizer == "char":
        n_val = max(1, int(len(ids) * args.val_fraction))
        train_ids, val_ids = ids[:-n_val], ids[-n_val:]
        meta["tokenizer_fit_scope"] = "legacy_char_vocabulary_all_text"
    train_ids.tofile(out_dir / "train.bin")
    val_ids.tofile(out_dir / "val.bin")

    meta.update({"train_tokens": int(len(train_ids)), "val_tokens": int(len(val_ids))})
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    print(f"\nwrote {out_dir}")
    print(f"  vocab_size   {meta['vocab_size']}")
    print(f"  eot_id       {meta.get('eot_id')}")
    print(f"  train tokens {len(train_ids):,}")
    print(f"  val tokens   {len(val_ids):,}")
    print(f"  next: python train.py --config configs/tiny.json --data-dir {out_dir}")


if __name__ == "__main__":
    main()
