"""Back-of-envelope VRAM calculator. Run BEFORE you launch a run.

    python tools/vram_estimate.py                # all configs in configs/
    python tools/vram_estimate.py configs/tiny.json

The point is not precision -- it is to know which term dominates before you
start guessing. The activation term is a rough coefficient; always confirm
against `torch.cuda.max_memory_allocated()` in the training log.
"""

from __future__ import annotations

import json
from pathlib import Path

# empirical coefficient: bytes of stored activations per (B*T*C) per layer,
# for a pre-LN transformer with fused SDPA, bf16. Real value varies ~8-16.
ACT_PER_LAYER = 12.0
BYTES_WEIGHT = 2      # bf16
BYTES_GRAD = 2        # bf16
BYTES_OPT = 8         # AdamW m and v in fp32
CUDA_CONTEXT_GB = 0.6


def layer_params(n_embd: int, bias: bool = True) -> int:
    d = n_embd
    p = 3 * d * d + d * d + 4 * d * d + 4 * d * d  # attn qkv, proj, fc, proj
    p += (3 + 1 + 4 + 1) * d if bias else 0
    p += 4 * d  # two layernorms
    return p


def analyse(cfg: dict, budget_gb: float = 7.4) -> dict:
    m, t = cfg["model"], cfg["train"]
    d, L, V, T = m["n_embd"], m["n_layer"], m["vocab_size"], m["block_size"]
    # only the micro-batch is live at once; grad_accum does not stack activations
    B = t["batch_size"]
    bias = m.get("bias", True)

    n_emb = V * d + T * d
    n_params = L * layer_params(d, bias) + n_emb + 2 * d

    weights = n_params * BYTES_WEIGHT / 1e9
    grads = n_params * BYTES_GRAD / 1e9
    opt = n_params * BYTES_OPT / 1e9
    act = B * T * d * ACT_PER_LAYER * L * 2 / 1e9
    if m.get("grad_checkpoint"):
        act = act / max(L, 1) ** 0.5

    total = weights + grads + opt + act + CUDA_CONTEXT_GB
    return {"params": n_params, "weights": weights, "grads": grads, "opt": opt,
            "act": act, "total": total, "fits": total <= budget_gb}


def main() -> None:
    import sys

    paths = [Path(p) for p in sys.argv[1:]] or sorted(Path("configs").glob("*.json"))
    print(f"{'config':<14}{'params':>9}{'w':>7}{'g':>7}{'opt':>7}{'act':>7}"
          f"{'total':>8}  verdict")
    print(f"{'':14}{'':>9}{'GB':>7}{'GB':>7}{'GB':>7}{'GB':>7}{'GB':>8}")
    for p in paths:
        try:
            cfg = json.loads(p.read_text(encoding="utf-8"))
            r = analyse(cfg)
        except Exception as e:  # noqa: BLE001
            print(f"{p.stem:<14} cannot parse: {e}")
            continue
        verdict = "ok" if r["fits"] else "OOM likely"
        print(f"{p.stem:<14}{r['params']/1e6:>8.2f}M{r['weights']:>7.2f}{r['grads']:>7.2f}"
              f"{r['opt']:>7.2f}{r['act']:>7.2f}{r['total']:>8.2f}  {verdict}")
    print("\nnotes:")
    print("  w/g/opt are exact given the parameter count.")
    print("  act is an estimate: it assumes ~12 floats-worth of stored activations")
    print("  per (batch*seq*width) per layer. If you OOM, cut batch_size in half first.")
    print("  grad_accum does NOT add activation memory -- only the micro-batch is live.")


if __name__ == "__main__":
    main()
