"""Strided autoregressive evaluation in bits/byte and bits/character."""
from contextlib import nullcontext
import math
import torch
import torch.nn.functional as F


@torch.no_grad()
def score_text(model, encode, text, device="cpu", stride=None):
    ids = torch.tensor(encode(text), dtype=torch.long, device=device)
    if len(ids) < 2 or not text:
        raise ValueError("Need at least two tokens and nonempty text")
    block = model.cfg.block_size
    stride = max(1, block//2) if stride is None else stride
    if not 1 <= stride <= block:
        raise ValueError("stride must be between 1 and block_size")
    model.eval()
    nll, count = 0.0, 0
    for first in range(1, len(ids), stride):
        end = min(first + stride, len(ids))
        begin = max(0, end - block - 1)
        x = ids[begin:end-1][None]
        labels = ids[begin+1:end].clone()
        labels[:first-begin-1] = -1
        amp = torch.autocast("cuda", dtype=torch.bfloat16) if str(device).startswith("cuda") else nullcontext()
        with amp:
            logits, _ = model(x, labels[None])
        nll += F.cross_entropy(logits.float().reshape(-1, logits.size(-1)),
                               labels.reshape(-1), ignore_index=-1, reduction="sum").item()
        count += int((labels != -1).sum().item())
    return {"nll": nll, "scored_tokens": count, "stride": stride,
            "bytes": len(text.encode("utf-8")), "characters": len(text),
            "bpb": nll/math.log(2)/len(text.encode("utf-8")),
            "bpc": nll/math.log(2)/len(text)}
