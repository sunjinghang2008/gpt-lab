"""One-shot environment check. Run this before anything else.

    python check_env.py

It verifies the three things that silently ruin a first training run:
  1. PyTorch can actually see the GPU (and with the right compute capability)
  2. bfloat16 works on this card
  3. the GPU is not secretly running at CPU speed
"""

from __future__ import annotations

import platform
import sys
import time

import torch

FAIL = "[FAIL]"
WARN = "[WARN]"
OK = "[ OK ]"


def main() -> int:
    problems = 0

    print(f"python      {sys.version.split()[0]} ({platform.platform()})")
    print(f"torch       {torch.__version__}")
    print(f"cuda build  {torch.version.cuda}")
    print(f"cudnn       {torch.backends.cudnn.version()}")

    if not torch.cuda.is_available():
        print(f"{FAIL} torch.cuda.is_available() is False")
        print("       -> you installed a CPU-only wheel, or the driver is broken.")
        return 1

    name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    free, total = torch.cuda.mem_get_info()
    print(f"gpu         {name}")
    print(f"capability  sm_{cc[0]}{cc[1]}")
    print(f"vram        {total/1e9:.2f} GB total, {free/1e9:.2f} GB free")

    if cc[0] < 12 and "50" in name and "RTX" in name:
        print(f"{WARN} this looks like a Blackwell card but the wheel targets sm_{cc[0]}{cc[1]}")
    cuda_ver = tuple(int(x) for x in (torch.version.cuda or "0.0").split(".")[:2])
    if cc[0] >= 12 and cuda_ver < (12, 8):
        print(f"{FAIL} sm_120 needs a CUDA >= 12.8 build, got {torch.version.cuda}")
        print("       -> pip install torch --index-url https://download.pytorch.org/whl/cu128")
        problems += 1

    # --- a tiny kernel to prove the toolchain works end to end
    try:
        a = torch.randn(64, 64, device="cuda")
        b = torch.randn(64, 64, device="cuda")
        _ = (a @ b).sum().item()
        print(f"{OK} basic cuda kernel ran")
    except Exception as e:  # noqa: BLE001
        print(f"{FAIL} cuda kernel failed: {e}")
        return 1

    # --- bf16
    bf16 = torch.cuda.is_bf16_supported()
    print(f"{OK if bf16 else WARN} bfloat16 supported: {bf16}")
    if bf16:
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _ = torch.randn(1024, 1024, device="cuda") @ torch.randn(1024, 1024, device="cuda")
            print(f"{OK} bf16 autocast ran")
        except Exception as e:  # noqa: BLE001
            print(f"{FAIL} bf16 autocast failed: {e}")
            problems += 1

    # --- throughput benchmark: if this is slow, something fell back to CPU
    n = 4096
    x = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    for _ in range(5):
        x @ w
    torch.cuda.synchronize()
    start = time.perf_counter()
    iters = 20
    for _ in range(iters):
        x @ w
    torch.cuda.synchronize()
    dt = (time.perf_counter() - start) / iters
    tflops = 2 * n ** 3 / dt / 1e12
    print(f"{OK if tflops > 5 else WARN} bf16 matmul {n}x{n}: {tflops:.1f} TFLOPS "
          f"({dt*1e3:.2f} ms/iter)")
    print("       put a realistic number in configs/*.json -> train.gpu_peak_tflops")
    print("       (a 5060 laptop usually peaks around 100-130 TFLOPS bf16 dense)")

    print()
    if problems:
        print(f"{FAIL} {problems} blocking problem(s). Fix these before training.")
        return 1
    print(f"{OK} environment looks good. Next: python prepare_data.py --dataset tinystories --max-mb 200")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
