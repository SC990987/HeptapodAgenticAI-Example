"""E049, Setup: ms per training step of one object-transformer size on MPS for a fixed wall time; run one or two at once.

usage: python analysis/e049_concurrency_benchmark.py <width> <depth> <heads> <seconds>
"""
import sys
import time

import numpy as np
import torch

from higgs.objformer import ObjectTransformer

width, depth, heads, seconds = (int(a) for a in sys.argv[1:5])
BATCH, NB = 1024, 40
X = np.load("data/processed/X.npy", mmap_mode="r")
y = np.load("data/processed/y.npy", mmap_mode="r")
dev = torch.device("mps")
xb = torch.from_numpy(np.array(X[: NB * BATCH])).to(dev)
yb = torch.from_numpy(np.array(y[: NB * BATCH]).astype(np.float32)).to(dev)
torch.manual_seed(0)
m = ObjectTransformer(28, width=width, depth=depth, heads=heads, ffn_mult=4, activation="gelu",
                      pair_bias={"widths": [64, 64]}).to(dev)
opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=2e-2)
loss_fn = torch.nn.BCEWithLogitsLoss()


def step(i: int) -> None:
    sl = slice((i % NB) * BATCH, (i % NB + 1) * BATCH)
    opt.zero_grad(set_to_none=True)
    loss_fn(m(xb[sl]), yb[sl]).backward()
    opt.step()


for i in range(10):
    step(i)
torch.mps.synchronize()
n, t0 = 0, time.perf_counter()
while time.perf_counter() - t0 < seconds:
    for _ in range(20):
        step(n)
        n += 1
    torch.mps.synchronize()
dt = time.perf_counter() - t0
print(f"w{width} d{depth} h{heads}: {n} steps in {dt:.1f} s, {1000 * dt / n:.2f} ms/step")
