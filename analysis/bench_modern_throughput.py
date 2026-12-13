"""Synthetic throughput of one training step on MPS (no run records; planning only).

    python analysis/bench_modern_throughput.py

Written for the /next planning of 2026-12-13 (E004-E010). Output on this M5 that day, nothing else running:
    4x300 tanh paper-DN          params    279,901  batch  1024     1,083,706 samples/s     9.2 s per 10M-row epoch
    5x300 tanh dn6               params    370,201  batch  1024       852,955 samples/s    11.7 s per 10M-row epoch
    5x512 silu (modern cfg)      params  1,065,985  batch  1024       358,738 samples/s    27.9 s per 10M-row epoch
    5x512 silu layernorm         params  1,071,105  batch  1024       275,986 samples/s    36.2 s per 10M-row epoch
    5x512 silu batch 4096        params  1,065,985  batch  4096       399,637 samples/s    25.0 s per 10M-row epoch
    8x512 silu                   params  1,853,953  batch  1024       210,092 samples/s    47.6 s per 10M-row epoch
    5x1024 silu                  params  4,229,121  batch  1024        98,896 samples/s   101.1 s per 10M-row epoch
    5x1024 silu batch 4096       params  4,229,121  batch  4096       115,773 samples/s    86.4 s per 10M-row epoch
    3x2048 silu batch 4096       params  8,454,145  batch  4096        58,091 samples/s   172.1 s per 10M-row epoch
Real one-epoch calibrations later agreed within 6% (runs calibrate/*, 2026-12-13; lesson
batch-100-sgd-is-overhead-bound-on-apple-m5).

Device-resident X (10M x 28) indexed by a randperm slice, as in higgs.train; AdamW; BCE-with-logits.
Reports samples/s and the implied seconds per 10M-row epoch.
"""
import time

import torch

from higgs.model import build_model

dev = torch.device("mps")
torch.manual_seed(0)
N = 10_000_000
X = torch.randn(N, 28, device=dev)
Y = (torch.rand(N, device=dev) < 0.53).float()
loss_fn = torch.nn.BCEWithLogitsLoss()

CASES = [
    ("4x300 tanh paper-DN", [300] * 4, "tanh", "none", 1024),
    ("5x300 tanh dn6", [300] * 5, "tanh", "none", 1024),
    ("5x512 silu (modern cfg)", [512] * 5, "silu", "none", 1024),
    ("5x512 silu layernorm", [512] * 5, "silu", "layer", 1024),
    ("5x512 silu batch 4096", [512] * 5, "silu", "none", 4096),
    ("8x512 silu", [512] * 8, "silu", "none", 1024),
    ("5x1024 silu", [1024] * 5, "silu", "none", 1024),
    ("5x1024 silu batch 4096", [1024] * 5, "silu", "none", 4096),
    ("3x2048 silu batch 4096", [2048] * 3, "silu", "none", 4096),
]

for name, widths, act, norm, bs in CASES:
    model = build_model(28, {"widths": widths, "activation": act, "norm": norm, "init": "torch"}).to(dev)
    nparam = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    perm = torch.randperm(N, device=dev)

    def step(i):
        idx = perm[(i * bs) % (N - bs):][:bs]
        xb, yb = X[idx], Y[idx]
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()
        return loss

    for i in range(30):
        step(i)
    torch.mps.synchronize()
    n_steps = max(100, int(400_000 * 4 / bs))
    t0 = time.perf_counter()
    for i in range(n_steps):
        loss = step(i)
    loss.item()
    torch.mps.synchronize()
    dt = time.perf_counter() - t0
    sps = n_steps * bs / dt
    print(f"{name:28s} params {nparam:>10,d}  batch {bs:>5d}  {sps:>12,.0f} samples/s  "
          f"{N / sps:6.1f} s per 10M-row epoch")
    del model, opt
    torch.mps.empty_cache()
