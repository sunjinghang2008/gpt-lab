"""Overlay several runs on one plot -- the A/B comparison view.

    python compare.py runs/tiny_v1 runs/tiny_v2_eot
    python compare.py runs/* --metric val_loss

Writes compare.png next to the runs/ directory and prints a small table.
Use it whenever exactly one thing changed between two runs.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def series(path: Path, key: str):
    xs, ys = [], []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            v = row.get(key, "")
            if v in ("", None):
                continue
            try:
                xs.append(int(row["step"]))
                ys.append(float(v))
            except ValueError:
                continue
    return xs, ys


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--metric", default="val_loss")
    ap.add_argument("--out", default="compare.png")
    args = ap.parse_args()

    fig, ax = plt.subplots(figsize=(9, 5.5))
    rows = []
    for i, r in enumerate(args.runs):
        d = Path(r)
        p = d / "metrics.csv"
        if not p.exists():
            print(f"skip {r}: no metrics.csv")
            continue
        xs, ys = series(p, args.metric)
        if not xs:
            print(f"skip {r}: no {args.metric} values yet")
            continue
        ax.plot(xs, ys, "o-", ms=4, lw=1.5, label=d.name)
        rows.append((d.name, xs[-1], ys[-1]))
        ax.annotate(f"{ys[-1]:.4f}", (xs[-1], ys[-1]),
                    textcoords="offset points", xytext=(6, -12 + 10 * i), fontsize=8)

    ax.set_xlabel("step")
    ax.set_ylabel(args.metric)
    ax.set_title(f"{args.metric} comparison")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out, dpi=120)

    print(f"{'run':<20}{'last step':>10}{args.metric:>12}")
    for name, s, v in rows:
        print(f"{name:<20}{s:>10}{v:>12.4f}")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
