"""Training loop for `model.py`.

Deliberately explicit: no Trainer, no callbacks. Every piece (data, schedule,
gradient accumulation, mixed precision, logging, checkpointing) is visible so
you can break it and watch what happens.

Usage
-----
    python train.py --config configs/tiny.json
    python train.py --config configs/tiny.json --max-steps 200
    python train.py --smoke                      # 10 steps on CPU, no data needed
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
import hashlib
import subprocess
from pathlib import Path

import numpy as np
import torch

from model import GPT, GPTConfig


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def load_data(data_dir: Path):
    train_path = data_dir / "train.bin"
    val_path = data_dir / "val.bin"
    meta_path = data_dir / "meta.json"
    for p in (train_path, val_path, meta_path):
        if not p.exists():
            raise FileNotFoundError(
                f"{p} not found. Run: python prepare_data.py --dataset tinystories --max-mb 200"
            )
    meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
    train = np.memmap(train_path, dtype=np.uint16, mode="r")
    val = np.memmap(val_path, dtype=np.uint16, mode="r")
    return train, val, meta


def get_batch(data, batch_size: int, block_size: int, device: str):
    # Random contiguous windows; the model never sees a full document at once.
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i:i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + block_size].astype(np.int64)) for i in ix])
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


def make_smoke_data(vocab_size: int = 256, n: int = 200_000):
    """Random tokens: loss will only reach ln(vocab), which is fine for a smoke test."""
    rng = np.random.default_rng(0)
    arr = rng.integers(0, vocab_size, size=n, dtype=np.uint16)
    return arr, arr[: n // 10 - 1], {"vocab_size": vocab_size, "tokenizer": "smoke"}


# --------------------------------------------------------------------------- #
# schedule / misc
# --------------------------------------------------------------------------- #
def lr_at(step: int, base_lr: float, min_lr: float, warmup: int, max_steps: int) -> float:
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    if step >= max_steps:
        return min_lr
    ratio = (step - warmup) / max(1, max_steps - warmup)
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * ratio)) * (base_lr - min_lr)


def pick_device(arg: str) -> str:
    if arg != "auto":
        return arg
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="configs/tiny.json")
    ap.add_argument("--data-dir", type=str, default="data/tinystories")
    ap.add_argument("--out-dir", type=str, default="runs")
    ap.add_argument("--run-name", type=str, default=None)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None,
                    help="override train.lr; min_lr keeps the same lr ratio")
    ap.add_argument("--resume", type=str, default=None)
    ap.add_argument("--compile", action="store_true", help="torch.compile (unstable on Windows)")
    ap.add_argument("--smoke", action="store_true", help="10 steps, CPU, synthetic data")
    ap.add_argument("--tensorboard", action="store_true",
                    help="also write TensorBoard events to <run>/tb")
    ap.add_argument("--keep-ckpts", type=int, default=1,
                    help="periodic checkpoints to keep; each is ~10x the model size")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    mcfg, tcfg = cfg["model"], cfg["train"]

    if args.smoke:
        args.device = "cpu"
        mcfg = dict(mcfg, n_layer=2, n_head=2, n_embd=64, block_size=64, vocab_size=256)
        # CPU has no bf16 backward kernel, so the smoke test always runs in fp32
        tcfg = dict(tcfg, batch_size=8, grad_accum=1, max_steps=10, eval_interval=5,
                    eval_iters=2, log_interval=1, warmup_steps=2, lr=1e-3,
                    dtype="float32", gpu_peak_tflops=0.0)
        args.run_name = args.run_name or "smoke"

    if args.max_steps is not None:
        tcfg["max_steps"] = args.max_steps

    if args.lr is not None:
        # keep the min_lr/lr ratio from the config so the cosine tail keeps its shape
        ratio = tcfg.get("min_lr", tcfg["lr"] * 0.1) / tcfg["lr"]
        tcfg["lr"] = args.lr
        tcfg["min_lr"] = args.lr * ratio

    device = pick_device(args.device)
    if args.smoke:
        train_data, val_data, meta = make_smoke_data()
    else:
        train_data, val_data, meta = load_data(Path(args.data_dir))
        mcfg["vocab_size"] = meta["vocab_size"]

    model_cfg = GPTConfig(**mcfg)
    model = GPT(model_cfg).to(device)

    run_name = args.run_name or str(time.time_ns())
    run_dir = Path(args.out_dir) / run_name
    if run_dir.exists() and any(run_dir.iterdir()) and not args.resume:
        raise SystemExit(f"Run already exists: {run_dir}; choose a new name or --resume")
    run_dir.mkdir(parents=True, exist_ok=True)

    train_cfg = dict(tcfg)
    train_cfg["device"] = device
    train_cfg["torch"] = torch.__version__
    train_cfg["seed"] = args.seed
    train_cfg["source_sha256"] = {p: hashlib.sha256((Path(__file__).parent/p).read_bytes()).hexdigest()
                                  for p in ("train.py", "model.py")}
    try:
        train_cfg["git_sha"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        train_cfg["git_sha"] = "unknown"
    if not args.smoke:
        train_cfg["meta_sha256"] = hashlib.sha256((Path(args.data_dir)/"meta.json").read_bytes()).hexdigest()
        tokpath = Path(args.data_dir)/"tokenizer.json"
        if tokpath.exists():
            train_cfg["tokenizer_sha256"] = hashlib.sha256(tokpath.read_bytes()).hexdigest()
    (run_dir / "config.json").write_text(
        json.dumps({"model": model_cfg.to_dict(), "train": train_cfg, "meta": meta},
                   indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    tb = None
    if args.tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError:
            raise SystemExit("TensorBoard not installed. Run: pip install tensorboard")
        tb = SummaryWriter(log_dir=str(run_dir / "tb"))
        # hyperparameters show up in the HParams tab; step 0 is a valid bump
        tb.add_text("run/config", f"```\n{json.dumps(train_cfg, indent=2)}\n```", 0)
        print(f"tensorboard: tensorboard --logdir {run_dir / 'tb'}")

    # -- optimizer: no weight decay on biases / LayerNorm, standard for transformers
    decay, no_decay = [], []
    for _, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay if p.dim() >= 2 else no_decay).append(p)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": tcfg.get("weight_decay", 0.1)},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=tcfg["lr"], betas=(0.9, 0.95), eps=1e-8,
    )

    start_step = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"] + 1
        print(f"resumed from {args.resume} at step {start_step}")

    device_type = "cuda" if device.startswith("cuda") else "cpu"
    dtype_name = tcfg.get("dtype", "bfloat16")
    pt_dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[dtype_name]
    amp_ctx = torch.autocast(device_type=device_type, dtype=pt_dtype, enabled=dtype_name != "float32")

    class _NoScaler:
        """Stand-in when fp16 gradient scaling is not needed (bf16 / fp32 / CPU)."""

        def scale(self, x):
            return x

        def unscale_(self, opt):
            return None

        def step(self, opt):
            opt.step()

        def update(self):
            return None

    if dtype_name == "float16" and device_type == "cuda":
        scaler = torch.amp.GradScaler("cuda", enabled=True)
    else:
        scaler = _NoScaler()

    if args.compile:
        try:
            model = torch.compile(model)
            print("torch.compile enabled")
        except Exception as e:  # pragma: no cover - platform dependent
            print(f"torch.compile failed, continuing eagerly: {e}")

    batch_size = tcfg["batch_size"]
    grad_accum = tcfg["grad_accum"]
    block_size = model_cfg.block_size
    tokens_per_step = batch_size * grad_accum * block_size
    max_steps = tcfg["max_steps"]
    eval_interval = tcfg["eval_interval"]
    eval_iters = tcfg["eval_iters"]
    log_interval = tcfg["log_interval"]
    grad_clip = tcfg.get("grad_clip", 1.0)

    print(f"device={device} dtype={dtype_name} params={model.num_params()/1e6:.2f}M "
          f"(non-embedding {model.num_params(True)/1e6:.2f}M)")
    total_tokens = tokens_per_step * max_steps
    planned = (f"{total_tokens/1e9:.2f}B" if total_tokens >= 1e9
               else f"{total_tokens/1e6:.2f}M" if total_tokens >= 1e6
               else f"{total_tokens/1e3:.1f}K")
    print(f"tokens/step={tokens_per_step} max_steps={max_steps} -> {planned} tokens planned")

    @torch.no_grad()
    def estimate_loss():
        model.eval()
        out = {}
        for name, data in (("train", train_data), ("val", val_data)):
            losses = torch.zeros(eval_iters)
            for k in range(eval_iters):
                x, y = get_batch(data, batch_size, block_size, device)
                with amp_ctx:
                    _, loss = model(x, y)
                losses[k] = loss.item()
            out[name] = losses.mean().item()
        model.train()
        return out

    csv_path = run_dir / "metrics.csv"
    fieldnames = ["step", "lr", "train_loss", "val_loss", "tokens_per_sec",
                  "mfu", "elapsed_s", "peak_vram_gb"]
    write_header = not csv_path.exists()
    csv_file = open(csv_path, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    if write_header:
        writer.writeheader()

    peak_tflops = tcfg.get("gpu_peak_tflops", 0.0)  # set this to your GPU's bf16 peak
    model.train()
    t0 = time.time()
    t_last = t0
    last_log_step = start_step
    running = None
    grad_norm = float("nan")

    for step in range(start_step, max_steps):
        lr = lr_at(step, tcfg["lr"], tcfg.get("min_lr", tcfg["lr"] * 0.1),
                   tcfg.get("warmup_steps", 100), max_steps)
        for g in optimizer.param_groups:
            g["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            x, y = get_batch(train_data, batch_size, block_size, device)
            with amp_ctx:
                _, loss = model(x, y)
                loss = loss / grad_accum
            scaler.scale(loss).backward()
            step_loss += loss.item()

        if grad_clip > 0:
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip).item()
        scaler.step(optimizer)
        scaler.update()

        if step % log_interval == 0:
            now = time.time()
            dt = now - t_last
            t_last = now
            # dt covers log_interval steps, so scale the token count to match it.
            # (getting this wrong under-reports tokens/s by exactly log_interval)
            steps_since_log = max(step - last_log_step, 1)
            tokens_since_log = tokens_per_step * steps_since_log
            tok_per_s = tokens_since_log / max(dt, 1e-3)
            mfu = 0.0
            if peak_tflops > 0:
                flops = 6 * model.num_params(True) * tokens_since_log
                mfu = flops / (dt * peak_tflops * 1e12)
            last_log_step = step
            running = step_loss if running is None else 0.9 * running + 0.1 * step_loss
            peak_vram = torch.cuda.max_memory_allocated() / 1e9 if device_type == "cuda" else 0.0
            print(f"step {step:6d} | lr {lr:.2e} | loss {step_loss:.4f} (ema {running:.4f}) "
                  f"| gnorm {grad_norm:5.2f} | {tok_per_s:9.0f} tok/s | "
                  f"mfu {mfu:5.1%} | vram {peak_vram:.2f}GB")
            writer.writerow({"step": step, "lr": f"{lr:.6e}", "train_loss": f"{step_loss:.5f}",
                             "val_loss": "", "tokens_per_sec": f"{tok_per_s:.0f}",
                             "mfu": f"{mfu:.4f}", "elapsed_s": f"{now - t0:.1f}",
                             "peak_vram_gb": f"{peak_vram:.2f}"})
            csv_file.flush()
            if tb is not None:
                tb.add_scalar("train/loss_step", step_loss, step)
                tb.add_scalar("train/loss_ema", running, step)
                tb.add_scalar("train/lr", lr, step)
                tb.add_scalar("train/grad_norm", grad_norm, step)
                tb.add_scalar("perf/tokens_per_sec", tok_per_s, step)
                tb.add_scalar("perf/mfu", mfu, step)
                tb.add_scalar("perf/peak_vram_gb", peak_vram, step)

        if (step + 1) % eval_interval == 0 or step == max_steps - 1:
            losses = estimate_loss()
            print(f"  >> eval step {step}: train {losses['train']:.4f} | val {losses['val']:.4f}")
            writer.writerow({"step": step, "lr": f"{lr:.6e}",
                             "train_loss": f"{losses['train']:.5f}",
                             "val_loss": f"{losses['val']:.5f}",
                             "tokens_per_sec": "", "mfu": "",
                             "elapsed_s": f"{time.time() - t0:.1f}", "peak_vram_gb": ""})
            csv_file.flush()
            if tb is not None:
                tb.add_scalar("loss/train", losses["train"], step)
                tb.add_scalar("loss/val", losses["val"], step)
            ckpt = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "step": step, "config": model_cfg.to_dict()}
            torch.save(ckpt, run_dir / f"ckpt_{step:07d}.pt")
            torch.save(ckpt, run_dir / "last.pt")
            # a checkpoint carries AdamW's two fp32 moments, so it is ~10x the
            # model size (300MB for 25M params). Keep only the newest N.
            snaps = sorted(run_dir.glob("ckpt_*.pt"))
            for old in (snaps[:-args.keep_ckpts] if args.keep_ckpts > 0 else snaps):
                old.unlink(missing_ok=True)
            # eval + checkpointing are not training work: reset the clock so the
            # next throughput number is not polluted by a 1-second eval pause
            t_last = time.time()
            last_log_step = step + 1

    csv_file.close()
    if tb is not None:
        tb.close()
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "step": max_steps - 1, "config": model_cfg.to_dict()},
               run_dir / "final.pt")
    print(f"done. artifacts in {run_dir}")


if __name__ == "__main__":
    main()
