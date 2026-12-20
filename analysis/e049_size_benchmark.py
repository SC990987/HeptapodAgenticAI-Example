"""E049, Setup: relative training-step time of object-transformer sizes on MPS (batch 1024, AdamW), interleaved.

Real rows (the first 51,200 training rows, memory-mapped) so the pair features stay finite. Run while q007 trains:
only the ratios to E041's size are meant, and those are approximate under contention.
"""
import time

import numpy as np
import torch

from higgs.objformer import ObjectTransformer

SIZES = {
    "E041 w64 d4 h4": dict(width=64, depth=4, heads=4),
    "w128 d4 h8": dict(width=128, depth=4, heads=8),
    "w128 d4 h4": dict(width=128, depth=4, heads=4),
    "w64 d8 h4": dict(width=64, depth=8, heads=4),
    "w96 d6 h6": dict(width=96, depth=6, heads=6),
    "w128 d8 h8": dict(width=128, depth=8, heads=8),
}
STEPS, ROUNDS, BATCH = 50, 3, 1024

X = np.load("data/processed/X.npy", mmap_mode="r")
y = np.load("data/processed/y.npy", mmap_mode="r")
dev = torch.device("mps")
xb = torch.from_numpy(np.ascontiguousarray(X[: STEPS * BATCH])).to(dev)
yb = torch.from_numpy(np.ascontiguousarray(y[: STEPS * BATCH]).astype(np.float32)).to(dev)

models, opts = {}, {}
for name, kw in SIZES.items():
    torch.manual_seed(0)
    m = ObjectTransformer(28, ffn_mult=4, activation="gelu", pair_bias={"widths": [64, 64]}, **kw).to(dev)
    models[name] = m
    opts[name] = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=2e-2)
    n_params = sum(p.numel() for p in m.parameters())
    print(f"{name:16s} params {n_params:,}")

loss_fn = torch.nn.BCEWithLogitsLoss()


def run(name: str, steps: int) -> float:
    m, opt = models[name], opts[name]
    torch.mps.synchronize()
    t0 = time.perf_counter()
    for i in range(steps):
        sl = slice(i * BATCH, (i + 1) * BATCH)
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(m(xb[sl]), yb[sl])
        loss.backward()
        opt.step()
    torch.mps.synchronize()
    return (time.perf_counter() - t0) / steps


for name in SIZES:  # warm-up
    run(name, 5)
times = {name: [] for name in SIZES}
for r in range(ROUNDS):
    for name in SIZES:
        times[name].append(run(name, STEPS))
ref = np.median(times["E041 w64 d4 h4"])
print()
for name, ts in times.items():
    med = np.median(ts)
    print(f"{name:16s} {1000 * med:7.2f} ms/step  ratio {med / ref:5.2f}  rounds {[round(1000 * t, 2) for t in ts]}")
