"""打印一次 LoRA 训练每个 epoch 的 eval loss —— 判断该停在第几轮。

    python style/epoch_stats.py runs/lora_yu2
"""

import json
import sys
from pathlib import Path


def main() -> None:
    run = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/lora_yu")
    ckpts = sorted(run.glob("checkpoint-*"),
                   key=lambda p: int(p.name.split("-")[1]))
    if not ckpts:
        raise SystemExit(f"{run} 下没有 checkpoint")

    state = json.loads((ckpts[-1] / "trainer_state.json").read_text(encoding="utf-8"))
    hist = state["log_history"]

    print(f"{'epoch':>6}{'eval_loss':>12}{'train_loss':>12}")
    best = None
    for h in hist:
        if "eval_loss" not in h:
            continue
        ep = h["epoch"]
        train = [x for x in hist if x.get("epoch") == ep and "loss" in x]
        tl = train[-1]["loss"] if train else float("nan")
        mark = ""
        if best is None or h["eval_loss"] < best[1]:
            best = (ep, h["eval_loss"])
        print(f"{ep:>6.0f}{h['eval_loss']:>12.4f}{tl:>12.4f}")
    if best:
        print(f"\n最优：epoch {best[0]:.0f}，eval_loss {best[1]:.4f}"
              f"  -> 建议用 checkpoint-{int(ckpts[0].name.split('-')[1]) * int(best[0])}")


if __name__ == "__main__":
    main()
