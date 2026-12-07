"""Plot a run's metrics.csv into a 2x2 dashboard.

    python plot.py --latest                    # newest run in runs/
    python plot.py --run runs/tiny_v1          # a specific run
    python plot.py --run runs/tiny_v1 --watch 5   # redraw every 5s, Ctrl-C to stop

Writes <run>/curves.png and prints a one-line summary with the ETA.

Panels:
    1. loss vs step        (log y: early 9.0 -> 2.0 is a 4.5x range, linear hides it)
    2. learning rate       (warmup + cosine, should look exactly like this)
    3. throughput          (5-step median, because eval stops pollute the raw value)
    4. loss vs tokens seen (the view that later becomes a scaling-law plot)
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load_rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def num(row: dict, key: str):
    v = row.get(key, "")
    if v in ("", None):
        return None
    try:
        return float(v)
    except ValueError:
        return None


def tokens_per_step(run_dir: Path) -> int:
    cfg = run_dir / "config.json"
    if not cfg.exists():
        return 0
    try:
        d = json.loads(cfg.read_text(encoding="utf-8-sig"))
        return int(d["train"]["batch_size"]) * int(d["train"]["grad_accum"]) * int(d["model"]["block_size"])
    except Exception:
        return 0


def median_filter(ys, k: int = 5):
    out = []
    half = k // 2
    for i, y in enumerate(ys):
        if y is None:
            out.append(None)
            continue
        win = sorted(v for v in ys[max(0, i - half):i + half + 1] if v is not None)
        out.append(win[len(win) // 2])
    return out


def draw(run_dir: Path) -> None:
    csv_path = run_dir / "metrics.csv"
    rows = load_rows(csv_path)

    steps, train, val, lr, tps, mfu, vram = ([] for _ in range(7))
    for r in rows:
        s = num(r, "step")
        if s is None:
            continue
        steps.append(s)
        train.append(num(r, "train_loss"))
        val.append(num(r, "val_loss"))
        lr.append(num(r, "lr"))
        tps.append(num(r, "tokens_per_sec"))
        mfu.append(num(r, "mfu"))
        vram.append(num(r, "peak_vram_gb"))
    if not steps:
        print(f"{csv_path} has no rows yet")
        return

    tps_smooth = median_filter(tps, k=5)
    max_steps = None
    cfg_p = run_dir / "config.json"
    if cfg_p.exists():
        try:
            max_steps = json.loads(cfg_p.read_text(encoding="utf-8-sig"))["train"]["max_steps"]
        except Exception:
            pass
    tps_per_step = tokens_per_step(run_dir)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle(f"{run_dir.name}   step {int(steps[-1])}"
                 + (f" / {max_steps}" if max_steps else ""), fontsize=13)

    # 1. loss
    ax = axes[0][0]
    tx = [(s, t) for s, t in zip(steps, train) if t is not None]
    if tx:
        ax.plot([p[0] for p in tx], [p[1] for p in tx], ".", ms=2, alpha=0.25,
                color="tab:blue", label="train")
    vx = [(s, v) for s, v in zip(steps, val) if v is not None]
    if vx:
        ax.plot([p[0] for p in vx], [p[1] for p in vx], "o-", ms=4, lw=1.4,
                color="tab:red", label="val")
        for s, v in vx[-1:]:
            ax.annotate(f"{v:.3f}", (s, v), textcoords="offset points", xytext=(6, 6), fontsize=8)
    ax.set_yscale("log")
    ax.set_title("loss (log scale)")
    ax.set_xlabel("step")
    ax.grid(alpha=0.25)
    if tx or vx:
        ax.legend(fontsize=8)

    # 2. lr
    ax = axes[0][1]
    lx = [(s, v) for s, v in zip(steps, lr) if v is not None]
    if lx:
        ax.plot([p[0] for p in lx], [p[1] for p in lx], color="tab:green")
    ax.set_title("learning rate (warmup + cosine)")
    ax.set_xlabel("step")
    ax.grid(alpha=0.25)

    # 3. throughput
    ax = axes[1][0]
    px = [(s, v) for s, v in zip(steps, tps_smooth) if v is not None]
    if px:
        ax.plot([p[0] for p in px], [p[1] for p in px], color="tab:orange", lw=1.4)
        last = px[-1][1]
        ax.set_title(f"throughput (5-pt median)  ~{last:,.0f} tok/s")
        ax.set_ylim(bottom=0)
    ax.set_ylabel("tokens / s")
    ax.set_xlabel("step")
    ax.grid(alpha=0.25)

    # 4. loss vs tokens seen
    ax = axes[1][1]
    if tps_per_step:
        tx = [(s * tps_per_step / 1e6, t) for s, t in zip(steps, train) if t is not None]
        vx2 = [(s * tps_per_step / 1e6, v) for s, v in zip(steps, val) if v is not None]
        if tx:
            ax.plot([p[0] for p in tx], [p[1] for p in tx], ".", ms=2, alpha=0.25, color="tab:blue")
        if vx2:
            ax.plot([p[0] for p in vx2], [p[1] for p in vx2], "o-", ms=4, lw=1.4, color="tab:red")
        ax.set_xlabel("tokens seen (M)")
        ax.set_title("loss vs tokens seen")
        ax.grid(alpha=0.25)
        ax.set_yscale("log")
    else:
        ax.text(0.5, 0.5, "config.json missing", ha="center", transform=ax.transAxes)

    fig.tight_layout()
    out = run_dir / "curves.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)

    last_val = next((v for v in reversed(val) if v is not None), None)
    last_tps = next((v for v in reversed(tps) if v is not None), None)
    last_mfu = next((v for v in reversed(mfu) if v is not None), None)
    last_vram = next((v for v in reversed(vram) if v is not None), None)
    elapsed = num(rows[-1], "elapsed_s") or 0.0
    eta = ""
    if max_steps and elapsed > 0 and steps[-1] > 0:
        per_step = elapsed / steps[-1]
        eta = f"  ETA {(max_steps - steps[-1]) * per_step / 60:.1f} min"
    print(f"step {int(steps[-1])}"
          + (f"/{max_steps}" if max_steps else "")
          + (f"  val {last_val:.4f}" if last_val is not None else "")
          + (f"  {last_tps:,.0f} tok/s" if last_tps else "")
          + (f"  MFU {last_mfu:.1%}" if last_mfu else "")
          + (f"  {last_vram:.2f}GB" if last_vram else "")
          + eta
          + f"  -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=str, default=None)
    ap.add_argument("--latest", action="store_true")
    ap.add_argument("--watch", type=float, default=0,
                    help="redraw every N seconds until interrupted")
    args = ap.parse_args()

    root = Path("runs")
    if args.run:
        run_dir = Path(args.run)
    else:
        dirs = [d for d in root.iterdir() if (d / "metrics.csv").exists()]
        if not dirs:
            raise SystemExit("no runs with metrics.csv found under runs/")
        run_dir = max(dirs, key=lambda d: (d / "metrics.csv").stat().st_mtime)

    if args.watch <= 0:
        draw(run_dir)
        return
    try:
        while True:
            draw(run_dir)
            time.sleep(args.watch)
    except KeyboardInterrupt:
        print("stopped")


if __name__ == "__main__":
    main()
