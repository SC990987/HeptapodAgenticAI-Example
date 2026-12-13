"""Synthetic GPU contention check (planning only; no run records).

usage: python analysis/bench_contention.py <dn6_b100 | modern_b1024> <seconds>
Prints samples/s over the timed window, after a warm-up.

Written for the /next planning of 2026-12-13. Each case alone for 45 s, then both at once for 60 s:
    dn6_b100: 174,459 samples/s over 45 s        (alone)
    modern_b1024: 350,863 samples/s over 45 s    (alone)
    dn6_b100: 98,083 samples/s over 60 s    (together)
    modern_b1024: 290,099 samples/s over 60 s    (together)
The batch-100 process kept 56% of its solo speed and the batch-1024 one 83%: about 1.39 times the work of running
them one after the other. Synthetic and 60 s long; long runs may differ (a 41 s timing of two batch-100 runs gave
1.85x against 1.31-1.40x sustained, lesson batch-100-sgd-is-overhead-bound-on-apple-m5).
"""
import sys
import time

import torch

from higgs.model import build_model

case, seconds = sys.argv[1], float(sys.argv[2])
dev = torch.device("mps")
torch.manual_seed(0)
N = 10_000_000
X = torch.randn(N, 28, device=dev)
Y = (torch.rand(N, device=dev) < 0.53).float()
loss_fn = torch.nn.BCEWithLogitsLoss()
if case == "dn6_b100":
    widths, act, bs = [300] * 5, "tanh", 100
    model = build_model(28, {"widths": widths, "activation": act, "init": "paper"}).to(dev)
    opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
else:
    widths, act, bs = [512] * 5, "silu", 1024
    model = build_model(28, {"widths": widths, "activation": act, "init": "torch"}).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
perm = torch.randperm(N, device=dev)


def step(i):
    for g in opt.param_groups:          # the real loop sets lr every step
        g["lr"] = g["lr"]
    idx = perm[(i * bs) % (N - bs):][:bs]
    opt.zero_grad(set_to_none=True)
    loss = loss_fn(model(X[idx]), Y[idx])
    loss.backward()
    opt.step()
    return loss


for i in range(50):
    step(i)
torch.mps.synchronize()
t0 = time.perf_counter()
i = 0
while time.perf_counter() - t0 < seconds:
    for _ in range(50):
        loss = step(i)
        i += 1
    loss.item()                          # sync every 50 steps, like a host-side loss accumulator
torch.mps.synchronize()
dt = time.perf_counter() - t0
print(f"{case}: {i * bs / dt:,.0f} samples/s over {dt:.0f} s")
