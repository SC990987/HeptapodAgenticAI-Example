"""Host-memory leak probe for the training step of higgs.train on Apple MPS (diagnostic; writes nothing in runs/).

    python analysis/leak_probe.py --list
    python analysis/leak_probe.py full no_ema op_bce         # each variant in a fresh child process, one after another
    python analysis/leak_probe.py --objects op_sum_all       # also diff `heap` snapshots and run `leaks`
    python analysis/leak_probe.py --identity                 # bit-identity of the autorelease-pool fix on MPS

Why: q007 (E004 seed 1, configs/baldi2014/dn6_all_published.yaml, pid 5031) grew MALLOC_SMALL by about 330-370 bytes
per training step (5.4 GB at epoch 150, 13 GB at epoch 380), while a q006 process (AdamW, batch 1024, no EMA) had
189 MB after about 68k steps.

Finding (torch 2.11.0, macOS 26.5.2, 2026-12-13): every MPS reduction (sum, mean, and so the mean of the
BCE-with-logits loss) autoreleases 5 NSMutableArray (4 with separate storage) and 1 NSArray, 10 malloc blocks and
about 384 bytes, outside any autorelease pool. Python's main thread never drains one, so they pile up: 10 blocks
and about 370 bytes per training step. Draining a pool on the training thread (full_pool_interval) removes the leak and
leaves training bit-identical (--identity). Results that day, q007 training beside it (malloc bytes per step or call):
    full 361 | no_ema 373 | no_weight_decay 370 | no_momentum 370 | no_loss_acc 370 | slice_index 369 | const_lr 370
    full_dn4 363 over 16,000 steps (1,322 and 2,871 in two shorter runs with the extra growth described below)
    l2_in_loss 2,678 (70 blocks: 6 more reductions) | adamw_1024 273 (8.7 blocks)
    op_sum_all 385 | op_mean 385 | op_sum_dim0 328 | op_bce 369 | op_fwd_bwd 368-415 | op_l2_penalty 2,308
    op_addmm 64 (2 blocks; nn.Linear on MPS runs _mps_linear instead, and op_forward leaks 0.04 blocks per call)
    op_tanh, op_mul, op_add, op_forward, ema_update and its parts: below 0.33 blocks per call
    with a pool: op_sum_all_pool 0.0 | op_bce_pool 0.0 | full_pool_step -4.7 | full_pool_interval 0.0 and 0.5
    | full_dn4_pool_interval -8.4
    pool around the EMA only (full_pool_ema): 369 | torch.mps.empty_cache() every log interval (full_empty_cache): 407
Three of sixteen unpooled training runs (const_lr once, not on its rerun; full_dn4 in two of its three) also grew by
5-10 MB of larger blocks, mostly Metal command-buffer state (`heap`: 96 MTLResourceList of 48 KB in 4,000 steps). It
does not grow with the steps: the 16,000-step full_dn4 run had none. MallocStackLogging (for allocation stacks)
aborts this Python at import, so `--objects` diffs `heap` snapshots by class instead.

What it does. Each variant rebuilds the inner loop of higgs.train._train, the step from the per-step learning-rate
assignment to the EMA update and the loss read-out every runtime.log_every_steps, plus the per-epoch momentum,
permutation and EMA re-anchoring, with the model, optimizer (make_optimizer), L2 handling (l2_penalty), schedules and
WeightEMA imported unchanged from src/higgs, on synthetic data of the training shape (28 features; --data real takes
the first --rows training rows instead). Validation, checkpoints and run logging are left out: they happen once per
epoch or per 2,000 steps. A "train" variant switches one piece of the step off or replaces it; an "ops" variant
repeats one operation (of the EMA or of the step) without training. The child process runs --warmup steps (or
calls), reads its memory, runs --steps more, and reads it again:
  * malloc: blocks and bytes in use summed over all malloc zones (malloc_zone_statistics; exact to the byte), also
    as a least-squares slope over readings taken at every log interval;
  * MALLOC_SMALL: dirty bytes of that region class from `footprint -p <own pid>` (the number seen in q007);
  * phys_footprint: task_info(TASK_VM_INFO).
Bytes per step are the differences divided by the steps measured.

Learning rates and EMA betas use the real run's steps per epoch (10,000,000 training rows / batch size) and start at
epoch --epoch (150 by default, where q007 was first measured); a probe "epoch" is --rows / batch steps.

Safety: never starts higgs.train and never writes under runs/ (outputs go to --out, a new temporary folder by
default); runs one child process at a time; each variant takes seconds of GPU time.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DN6 = "configs/baldi2014/dn6_all_published.yaml"
DN4 = "configs/baldi2014/dn_all_published.yaml"  # E002/E003's config (4 hidden layers of 300)
ADAMW = "configs/modern/mlp_adamw_5x1024_lr1e-3.yaml"
PAPER_TRAIN_ROWS = 10_000_000  # paper protocol training rows: sets steps_per_epoch for the schedules and EMA betas

# ----------------------------------------------------------------------------------------------- memory meters (macOS)
_libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")


class _MallocStats(ctypes.Structure):
    _fields_ = [("blocks_in_use", ctypes.c_uint), ("size_in_use", ctypes.c_size_t),
                ("max_size_in_use", ctypes.c_size_t), ("size_allocated", ctypes.c_size_t)]


_libc.malloc_zone_statistics.argtypes = [ctypes.c_void_p, ctypes.POINTER(_MallocStats)]
_libc.malloc_zone_statistics.restype = None
_libc.task_info.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
_libc.task_info.restype = ctypes.c_int


def malloc_in_use() -> tuple[int, int]:
    """(blocks, bytes) in use, summed over every malloc zone of this process."""
    s = _MallocStats()
    _libc.malloc_zone_statistics(None, ctypes.byref(s))
    return int(s.blocks_in_use), int(s.size_in_use)


def phys_footprint() -> int:
    """task_info(TASK_VM_INFO).phys_footprint of this process, in bytes."""
    buf = (ctypes.c_uint32 * 128)()
    count = ctypes.c_uint32(128)
    kr = _libc.task_info(ctypes.c_uint32.in_dll(_libc, "mach_task_self_").value, 22, buf, ctypes.byref(count))
    if kr != 0:  # 22 = TASK_VM_INFO
        raise OSError(f"task_info failed ({kr})")
    # virtual_size, region_count, page_size, 16 uint64 fields (resident_size ... compressed_lifetime), phys_footprint
    return struct.unpack_from("<Q2i16QQ", bytes(buf))[-1]


_FOOTPRINT_ROW = re.compile(r"^\s*(\d+) B\s+(\d+) B\s+(\d+) B\s+(\d+)\s+(MALLOC.*?)\s*$")


def footprint_malloc() -> dict[str, int]:
    """Dirty bytes of every MALLOC_* category, from `footprint -p <own pid> -f bytes`."""
    out = subprocess.run(["footprint", "-p", str(os.getpid()), "-f", "bytes"], capture_output=True, text=True,
                         timeout=300).stdout
    return {m.group(5): int(m.group(1)) for m in map(_FOOTPRINT_ROW.match, out.splitlines()) if m}


_HEAP_ROW = re.compile(r"^\s*(\d+)\s+(\d+)\s+([\d.]+)\s+(\S.*?)\s*$")


def heap_classes(save_to: Path | None) -> dict[str, tuple[int, int]]:
    """``{class or allocation site: (count, bytes)}`` from `heap <own pid>` (all zones)."""
    out = subprocess.run(["heap", str(os.getpid())], capture_output=True, text=True, timeout=900).stdout
    if save_to is not None:
        save_to.write_text(out)
    rows, in_table = {}, False
    for line in out.splitlines():
        if line.strip().startswith("COUNT") and "CLASS_NAME" in line:
            in_table = True
            continue
        m = _HEAP_ROW.match(line) if in_table else None
        if m:
            key = re.sub(r"\s+", " ", m.group(4))
            c, b = rows.get(key, (0, 0))
            rows[key] = (c + int(m.group(1)), b + int(m.group(2)))
    return rows


_objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
_objc.objc_autoreleasePoolPush.restype = ctypes.c_void_p
_objc.objc_autoreleasePoolPop.argtypes = [ctypes.c_void_p]


@contextmanager
def autorelease_pool():
    """An Objective-C autorelease pool around the block (objects autoreleased inside are released at its end)."""
    ctx = _objc.objc_autoreleasePoolPush()
    try:
        yield
    finally:
        _objc.objc_autoreleasePoolPop(ctx)


# ------------------------------------------------------------------------------------------------------------ variants
TRAIN_DEFAULTS = dict(config=DN6, ema=True, per_step_lr=True, momentum=True, weight_decay=True,
                      l2_in_loss=None, loss_acc=True, gather=True, pool=None, empty_cache=False,
                      steps=12_000, warmup=3_000, rows=1_000_000)
OPS_DEFAULTS = dict(config=DN6, grad=False, pool=None, steps=4_000, warmup=300, rows=0)

VARIANTS: dict[str, tuple[str, dict, str]] = {
    # the training step, one piece off at a time
    "full": ("train", {}, "the step of higgs.train for dn6_all_published: SGD + momentum, weight decay, lr set every "
                          "step, X[idx] gather, loss_acc, WeightEMA.update every 16 steps"),
    "no_ema": ("train", {"ema": False}, "full without the EMA updates"),
    "no_weight_decay": ("train", {"weight_decay": False},
                        "full with weight_decay 0 (for SGD, make_optimizer applies the L2 penalty as coupled weight "
                        "decay, not in the loss)"),
    "l2_in_loss": ("train", {"weight_decay": False, "l2_in_loss": True},
                   "full with the L2 penalty added to the loss instead (the path make_optimizer takes for AdamW)"),
    "const_lr": ("train", {"per_step_lr": False}, "full with the lr set once per epoch, not every step"),
    "no_momentum": ("train", {"momentum": False}, "full with momentum 0 (no momentum buffers)"),
    "no_loss_acc": ("train", {"loss_acc": False},
                    "full without loss_acc += loss.detach() (a synchronize at each log interval instead of .item())"),
    "slice_index": ("train", {"gather": False}, "full with contiguous slices X[a:b] instead of X[order[a:b]]"),
    "full_dn4": ("train", {"config": DN4}, "full with E002/E003's config dn_all_published (4 hidden layers of 300)"),
    "full_dn4_pool_interval": ("train", {"config": DN4, "pool": "interval"},
                               "full_dn4 with one autorelease pool per log interval (the proposed fix)"),
    "adamw_1024": ("train", {"config": ADAMW, "steps": 2_000, "warmup": 300},
                   "q006's step: 5x1024 SiLU, AdamW, batch 1024, cosine lr set every step, no EMA, no L2"),
    # the EMA update alone, without training (per call; the training loop calls it every 16 steps)
    "ema_update": ("ops", {"ops": ["ema_update"]}, "WeightEMA.update() as in src/higgs/ema.py"),
    "op_cat_out": ("ops", {"ops": ["cat_out"]}, "torch.cat([p.detach().reshape(-1) ...], out=buf) (12 parameters)"),
    "op_cat_new": ("ops", {"ops": ["cat_new"]}, "torch.cat([p.detach().reshape(-1) ...]) into a new tensor"),
    "op_sub": ("ops", {"ops": ["sub"]}, "buf.sub_(anchor)"),
    "op_lerp": ("ops", {"ops": ["lerp"]}, "resid.lerp_(d, beta) for the 3 windows"),
    "op_copy_views": ("ops", {"ops": ["copy_views"]}, "view.copy_(p) into each parameter's slice of the flat buffer"),
    "op_param_to_vector": ("ops", {"ops": ["param_to_vector"]}, "torch.nn.utils.parameters_to_vector(params)"),
    # single operations of the training step, without training (batch 100, width 300)
    "op_addmm": ("ops", {"ops": ["addmm"]}, "torch.addmm(b, h, w.t()) (a hidden Linear layer)"),
    "op_tanh": ("ops", {"ops": ["tanh"]}, "torch.tanh(h)"),
    "op_sum_all": ("ops", {"ops": ["sum_all"]}, "h.sum() (a full reduction to a 0-d tensor)"),
    "op_sum_dim0": ("ops", {"ops": ["sum_dim0"]}, "h.sum(0) (the bias-gradient reduction)"),
    "op_mean": ("ops", {"ops": ["mean"]}, "h.mean()"),
    "op_mul": ("ops", {"ops": ["mul"]}, "w * w"),
    "op_add": ("ops", {"ops": ["add"]}, "h + h"),
    "op_bce": ("ops", {"ops": ["bce"]}, "binary_cross_entropy_with_logits(logits, y), no grad"),
    "op_forward": ("ops", {"ops": ["forward"]}, "model(x), no grad"),
    "op_fwd_bwd": ("ops", {"ops": ["fwd_bwd"], "grad": True},
                   "model(x) -> BCE-with-logits -> zero_grad -> backward (no optimizer)"),
    "op_l2_penalty": ("ops", {"ops": ["l2_penalty"]}, "higgs.train.l2_penalty(model), no grad"),
    "op_l2_fwd_bwd": ("ops", {"ops": ["l2_fwd_bwd"], "grad": True}, "l2_penalty(model).backward()"),
    # fixes: drain an Objective-C autorelease pool (the proposed fix is full_pool_interval), or not
    "full_pool_ema": ("train", {"pool": "ema"}, "full with an autorelease pool drained around each EMA update"),
    "full_pool_step": ("train", {"pool": "step"}, "full with an autorelease pool around each training step"),
    "full_pool_interval": ("train", {"pool": "interval"},
                           "full with one autorelease pool per log interval (drained every log_every_steps)"),
    "op_sum_all_pool": ("ops", {"ops": ["sum_all"], "pool": "call"}, "h.sum() inside an autorelease pool"),
    "op_bce_pool": ("ops", {"ops": ["bce"], "pool": "call"}, "the BCE-with-logits loss inside an autorelease pool"),
    "op_fwd_bwd_pool": ("ops", {"ops": ["fwd_bwd"], "grad": True, "pool": "call"},
                        "forward, loss and backward inside an autorelease pool"),
    "full_empty_cache": ("train", {"empty_cache": True}, "full with torch.mps.empty_cache() at every log interval"),
}


def variant_opts(name: str) -> tuple[str, dict]:
    kind, over, _ = VARIANTS[name]
    return kind, {**(TRAIN_DEFAULTS if kind == "train" else OPS_DEFAULTS), **over}


# --------------------------------------------------------------------------------------------------------- helpers
def flat_views(buf, params) -> list:
    """Views of ``buf`` shaped like each parameter, in parameter order (the layout torch.cat produces)."""
    views, off = [], 0
    for p in params:
        k = p.numel()
        views.append(buf[off:off + k].view(p.shape))
        off += k
    if off != buf.numel():
        raise ValueError("buffer size differs from the parameter count")
    return views


# ------------------------------------------------------------------------------------------------------------ child
def _sync() -> None:
    import torch

    torch.mps.synchronize()


def measure(objects: Path | None = None, tag: str = "") -> dict:
    _sync()
    gc.collect()
    blocks, nbytes = malloc_in_use()
    rec = {"malloc_blocks": blocks, "malloc_bytes": nbytes, "phys_footprint": phys_footprint(),
           "t": time.time()}
    rec.update(footprint_malloc())
    if objects is not None:
        rec["heap"] = heap_classes(objects / f"heap_{tag}.txt")
    return rec


def load_data(cfg: dict, rows: int, seed: int, data: str, device):
    import torch

    if data == "real":
        from higgs.data import load_split

        cfg_data = {**cfg["data"], "root": str(ROOT / cfg["data"].get("root", "data/processed")), "train_limit": rows}
        x, y = load_split(cfg_data, "train")
        return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, 28, generator=g)
    y = (torch.rand(rows, generator=g) < 0.53).float()  # HIGGS is 53% signal
    return x.to(device), y.to(device)


def bits_equal(a, b) -> bool:
    import torch

    return (a.dtype == b.dtype and a.shape == b.shape
            and torch.equal(a.detach().reshape(-1).view(torch.uint8), b.detach().reshape(-1).view(torch.uint8)))


def run_train(o: dict, args) -> dict:
    import torch
    from labmind.config import load_config

    from higgs.ema import WeightEMA
    from higgs.model import build_model
    from higgs.schedules import lr_at, momentum_at
    from higgs.train import l2_penalty, make_optimizer

    F = torch.nn.functional
    cfg = load_config(ROOT / o["config"])
    device = torch.device("mps")
    seed = args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr, rt, sched = cfg["train"], cfg.get("runtime") or {}, cfg.get("schedule") or {}
    bs, max_epochs = int(tr["batch_size"]), int(tr["max_epochs"])
    steps_per_epoch = PAPER_TRAIN_ROWS // bs
    X, Y = load_data(cfg, o["rows"], seed, args.data, device)
    n = X.shape[0]
    probe_epoch = n // bs
    model = build_model(X.shape[1], cfg["model"]).to(device)
    opt, l2_in_loss = make_optimizer(model, cfg["optim"])
    if o["l2_in_loss"] is not None:
        l2_in_loss = bool(o["l2_in_loss"])
    if not o["weight_decay"]:
        for g in opt.param_groups:
            g["weight_decay"] = 0.0
    l2 = float(cfg["optim"].get("l2_coeff", 0.0))
    is_sgd = cfg["optim"].get("name", "sgd") == "sgd"
    base_lr, base_m = float(cfg["optim"]["lr"]), float(cfg["optim"].get("momentum", 0.0))
    epoch = args.epoch
    state = {"step": epoch * steps_per_epoch, "batch": 0, "samples_per_s": []}
    windows = list(tr.get("ema_windows_epochs") or [])
    every = int(tr.get("ema_every_steps", 16))
    ema = None
    if o["ema"] and windows:
        ema = WeightEMA(model.parameters(), windows, steps_per_epoch, every, start_step=state["step"],
                        start_epoch=epoch)
    pool_mode = o["pool"]  # None | "ema" | "step" | "interval": where an autorelease pool is drained
    ema_pool = autorelease_pool if pool_mode == "ema" else nullcontext
    interval_pool = _objc.objc_autoreleasePoolPush() if pool_mode == "interval" else None
    log_every = int(rt.get("log_every_steps", 1000))
    total, done = args.warmup + args.steps, 0
    objects = Path(args.out) if args.objects else None
    m0, readings, t0 = None, [], None
    while True:
        momentum = momentum_at(epoch, base_m, sched.get("momentum"))
        if is_sgd:
            for g in opt.param_groups:
                g["momentum"] = momentum if o["momentum"] else 0.0
        gen = torch.Generator().manual_seed(seed * 1_000_003 + epoch)
        order = torch.randperm(n, generator=gen).to(device)
        model.train()
        loss_acc = torch.zeros((), device=device)
        n_acc = 0
        lr = lr_at(state["step"], epoch, base_lr, sched.get("lr"), steps_per_epoch, max_epochs)
        if not o["per_step_lr"]:
            for g in opt.param_groups:
                g["lr"] = lr
        _sync()
        t_int = time.time()
        for b in range(probe_epoch):
            if done == args.warmup and m0 is None:
                m0 = measure(objects, f"{args.child}_m0")
                t0 = time.time()
            if done == total:
                break
            step_pool = _objc.objc_autoreleasePoolPush() if pool_mode == "step" else None
            if o["per_step_lr"]:
                lr = lr_at(state["step"], epoch, base_lr, sched.get("lr"), steps_per_epoch, max_epochs)
                for g in opt.param_groups:
                    g["lr"] = lr
            if o["gather"]:
                idx = order[b * bs:(b + 1) * bs]
                xb, yb = X[idx], Y[idx]
            else:
                xb, yb = X[b * bs:(b + 1) * bs], Y[b * bs:(b + 1) * bs]
            logits = model(xb)
            loss = F.binary_cross_entropy_with_logits(logits, yb)
            total_loss = loss + l2 * l2_penalty(model) if l2_in_loss else loss
            opt.zero_grad(set_to_none=True)
            total_loss.backward()
            if tr.get("grad_clip"):
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(tr["grad_clip"]))
            opt.step()
            if o["loss_acc"]:
                loss_acc += loss.detach()
            n_acc += 1
            state["step"] += 1
            state["batch"] = b + 1
            done += 1
            if ema is not None and ema.due(state["step"]):
                with ema_pool():
                    ema.update()
            if n_acc >= log_every:
                if o["loss_acc"]:
                    mean_loss = float(loss_acc.item()) / n_acc  # the one sync per interval, as in train.py
                else:
                    _sync()
                    mean_loss = float("nan")
                sps = n_acc * bs / max(time.time() - t_int, 1e-9)
                state["samples_per_s"] = (state["samples_per_s"] + [sps])[-200:]
                state["last_loss"] = mean_loss
                loss_acc.zero_()
                n_acc = 0
                if o["empty_cache"]:
                    torch.mps.empty_cache()
                if interval_pool is not None:  # drain: release what this interval autoreleased, open a new pool
                    _objc.objc_autoreleasePoolPop(interval_pool)
                    interval_pool = _objc.objc_autoreleasePoolPush()
                if m0 is not None:
                    readings.append((done - args.warmup, *malloc_in_use()))
                t_int = time.time()
            if step_pool is not None:
                _objc.objc_autoreleasePoolPop(step_pool)
        else:  # epoch end as in train.py: re-anchor the EMAs (validation and checkpoints are left out)
            state["batch"] = 0
            if ema is not None:
                ema.reanchor()
            epoch += 1
            continue
        break
    _sync()
    seconds = time.time() - t0
    m1 = measure(objects, f"{args.child}_m1")
    if interval_pool is not None:
        _objc.objc_autoreleasePoolPop(interval_pool)
    res = summarize(m0, m1, args.steps, readings, seconds)
    res.update(batch_size=bs, final_loss=state.get("last_loss"), ema_updates=ema.updates if ema else 0)
    if args.save:
        torch.save({"variant": args.child, "steps": done, "step": state["step"],
                    "params": [p.detach().cpu() for p in model.parameters()],
                    "momentum_buffers": [None if opt.state.get(p, {}).get("momentum_buffer") is None
                                         else opt.state[p]["momentum_buffer"].cpu() for p in model.parameters()],
                    "ema": None if ema is None else {"anchor": ema.anchor.cpu(), "resid": [r.cpu() for r in ema.resid],
                                                     "buf": ema._buf.cpu(), "updates": ema.updates}}, args.save)
    return res


def run_ops(o: dict, args) -> dict:
    import torch
    from labmind.config import load_config

    from higgs.ema import WeightEMA
    from higgs.model import build_model

    cfg = load_config(ROOT / o["config"])
    device = torch.device("mps")
    torch.manual_seed(args.seed)
    tr = cfg["train"]
    model = build_model(28, cfg["model"]).to(device)
    params = list(model.parameters())
    steps_per_epoch = PAPER_TRAIN_ROWS // int(tr["batch_size"])
    ema = WeightEMA(params, list(tr["ema_windows_epochs"]), steps_per_epoch, int(tr.get("ema_every_steps", 16)))
    buf, anchor = torch.empty_like(ema._buf), ema.anchor.clone()
    resid = [torch.zeros_like(buf) for _ in ema.betas]
    views = flat_views(torch.empty_like(buf), params)
    table = {
        "ema_update": ema.update,
        "cat_out": lambda: torch.cat([p.detach().reshape(-1) for p in params], out=buf),
        "cat_new": lambda: torch.cat([p.detach().reshape(-1) for p in params]),
        "sub": lambda: buf.sub_(anchor),
        "lerp": lambda: [r.lerp_(buf, beta) for r, beta in zip(resid, ema.betas)],
        "copy_views": lambda: [v.copy_(p.detach()) for v, p in zip(views, params)],
        "param_to_vector": lambda: torch.nn.utils.parameters_to_vector(params),
    }
    # single operations of the training step, on tensors of the step's shapes (batch 100, width 300)
    from higgs.train import l2_penalty

    F = torch.nn.functional
    g = torch.Generator().manual_seed(args.seed)
    xb = torch.randn(100, 28, generator=g).to(device)
    yb = (torch.rand(100, generator=g) < 0.53).float().to(device)
    h = torch.randn(100, 300, generator=g).to(device)
    logits = torch.randn(100, generator=g).to(device)
    lin = model.blocks[1].linear
    w, bias = lin.weight.detach().clone(), lin.bias.detach().clone()

    def fwd_bwd():
        loss = F.binary_cross_entropy_with_logits(model(xb), yb)
        model.zero_grad(set_to_none=True)
        loss.backward()

    def l2_fwd_bwd():
        model.zero_grad(set_to_none=True)
        l2_penalty(model).backward()

    table.update({
        "addmm": lambda: torch.addmm(bias, h, w.t()),
        "tanh": lambda: torch.tanh(h),
        "sum_all": lambda: h.sum(),
        "sum_dim0": lambda: h.sum(0),
        "mean": lambda: h.mean(),
        "mul": lambda: w * w,
        "add": lambda: h + h,
        "bce": lambda: F.binary_cross_entropy_with_logits(logits, yb),
        "forward": lambda: model(xb),
        "fwd_bwd": fwd_bwd,
        "l2_penalty": lambda: l2_penalty(model),
        "l2_fwd_bwd": l2_fwd_bwd,
    })
    fns = [table[k] for k in o["ops"]]
    objects = Path(args.out) if args.objects else None
    readings = []
    with torch.set_grad_enabled(bool(o["grad"])):
        for _ in range(args.warmup):
            for fn in fns:
                fn()
        m0 = measure(objects, f"{args.child}_m0")
        t0 = time.time()
        call_pool = autorelease_pool if o.get("pool") == "call" else nullcontext
        for i in range(args.steps):
            with call_pool():
                for fn in fns:
                    fn()
            if (i + 1) % 500 == 0:
                _sync()
                readings.append((i + 1, *malloc_in_use()))
        _sync()
        seconds = time.time() - t0
    m1 = measure(objects, f"{args.child}_m1")
    return summarize(m0, m1, args.steps, readings, seconds)


def summarize(m0: dict, m1: dict, steps: int, readings: list, seconds: float) -> dict:
    d_bytes = m1["malloc_bytes"] - m0["malloc_bytes"]
    d_blocks = m1["malloc_blocks"] - m0["malloc_blocks"]
    small = m1.get("MALLOC_SMALL", 0) - m0.get("MALLOC_SMALL", 0)
    pts = [(0, m0["malloc_blocks"], m0["malloc_bytes"])] + readings
    slope = float(np.polyfit([p[0] for p in pts], [p[2] for p in pts], 1)[0]) if len(pts) >= 3 else None
    out = {"steps": steps, "seconds": round(seconds, 2), "steps_per_s": round(steps / max(seconds, 1e-9), 1),
           "malloc_bytes_per_step": d_bytes / steps, "malloc_blocks_per_step": d_blocks / steps,
           "bytes_per_new_block": d_bytes / d_blocks if d_blocks else None,
           "malloc_slope_bytes_per_step": slope, "malloc_small_bytes_per_step": small / steps,
           "phys_footprint_bytes_per_step": (m1["phys_footprint"] - m0["phys_footprint"]) / steps,
           "readings": readings,  # (steps since m0, malloc blocks, malloc bytes) at every log interval
           "m0": {k: v for k, v in m0.items() if k != "heap"}, "m1": {k: v for k, v in m1.items() if k != "heap"}}
    if "heap" in m0 and "heap" in m1:
        growth = []
        for key in set(m0["heap"]) | set(m1["heap"]):
            c0, b0 = m0["heap"].get(key, (0, 0))
            c1, b1 = m1["heap"].get(key, (0, 0))
            if c1 != c0 or b1 != b0:
                growth.append((c1 - c0, b1 - b0, key))
        growth.sort(key=lambda g: -abs(g[1]))
        out["heap_growth"] = [{"count": c, "bytes": b, "class": k} for c, b, k in growth[:25]]
    return out


def child_main(args) -> None:
    kind, o = variant_opts(args.child)
    if args.rows:
        o["rows"] = args.rows
    res = run_train(o, args) if kind == "train" else run_ops(o, args)
    res.update(variant=args.child, kind=kind, warmup=args.warmup, rows=o["rows"], data=args.data)
    if args.objects:  # leaked (unreferenced) blocks; no stacks: MallocStackLogging aborts this Python at import
        out = subprocess.run(["leaks", str(os.getpid())], capture_output=True, text=True, timeout=900).stdout
        (Path(args.out) / f"leaks_{args.child}.txt").write_text(out)
        summary = [ln for ln in out.splitlines() if re.search(r"leaks for \d+ total leaked bytes", ln)]
        res["leaks_summary"] = summary[0].strip() if summary else None
    print("RESULT " + json.dumps(res), flush=True)


# ----------------------------------------------------------------------------------------------------------- parent
def spawn(variant: str, args, extra: list[str] | None = None, steps: int | None = None,
          warmup: int | None = None) -> dict:
    _, o = variant_opts(variant)
    steps = steps if steps is not None else (args.steps or o["steps"])
    warmup = warmup if warmup is not None else (args.warmup if args.warmup is not None else o["warmup"])
    cmd = [sys.executable, str(Path(__file__).resolve()), "--child", variant, "--steps", str(steps),
           "--warmup", str(warmup), "--seed", str(args.seed), "--epoch", str(args.epoch), "--data", args.data,
           "--out", str(args.out)] + (["--rows", str(args.rows)] if args.rows else []) + (extra or [])
    if args.objects:
        cmd.append("--objects")
    print(f"[leak_probe] {variant}: {steps} steps after {warmup} warm-up ...", file=sys.stderr, flush=True)
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=3600)
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    if proc.returncode != 0 or not lines:
        raise RuntimeError(f"{variant} failed ({proc.returncode}):\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}")
    return json.loads(lines[-1][len("RESULT "):])


def print_table(results: list[dict]) -> None:
    hdr = (f"{'variant':<20}{'steps':>7}{'steps/s':>9}{'malloc B/step':>15}{'blocks/step':>13}{'B/new block':>13}"
           f"{'slope B/step':>14}{'MALLOC_SMALL B/step':>21}{'phys_fp B/step':>16}")
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        bpb = r["bytes_per_new_block"]
        slope = r["malloc_slope_bytes_per_step"]
        print(f"{r['variant']:<20}{r['steps']:>7}{r['steps_per_s']:>9.0f}{r['malloc_bytes_per_step']:>15.1f}"
              f"{r['malloc_blocks_per_step']:>13.4f}{(f'{bpb:.0f}' if bpb else '-'):>13}"
              f"{(f'{slope:.1f}' if slope is not None else '-'):>14}{r['malloc_small_bytes_per_step']:>21.1f}"
              f"{r['phys_footprint_bytes_per_step']:>16.1f}")


def identity(args) -> dict:
    """Draining the pool leaves training bit-identical on MPS. The current step runs twice (is MPS deterministic run to
    run?), then with the proposed fix (one pool per log interval) and with a pool per step; parameters, momentum buffers
    and EMA states after --steps steps are compared bit for bit with the first run."""
    import torch

    steps, rows = args.steps or 6_000, args.rows or 200_000
    warmup = args.warmup if args.warmup is not None else 1_000
    args.rows = rows  # 200k rows: a probe epoch is 2,000 steps, so EMA re-anchoring and new permutations happen too
    out = Path(args.out)
    report: dict = {"steps": warmup + steps, "rows": rows, "leak_bytes_per_step": {}}
    saved = {}
    for tag, variant in (("current_a", "full"), ("current_b", "full"), ("fix_interval", "full_pool_interval"),
                         ("fix_step", "full_pool_step")):
        path = out / f"identity_{tag}.pt"
        r = spawn(variant, args, extra=["--save", str(path)], steps=steps, warmup=warmup)
        report["leak_bytes_per_step"][tag] = round(r["malloc_bytes_per_step"], 1)
        saved[tag] = torch.load(path, map_location="cpu")

    def compare(a: dict, b: dict) -> dict:
        res = {"params": all(bits_equal(x, y) for x, y in zip(a["params"], b["params"])),
               "momentum_buffers": all((x is None and y is None) or (x is not None and y is not None and
                                       bits_equal(x, y)) for x, y in zip(a["momentum_buffers"],
                                                                         b["momentum_buffers"])),
               "ema_anchor": bits_equal(a["ema"]["anchor"], b["ema"]["anchor"]),
               "ema_resid": all(bits_equal(x, y) for x, y in zip(a["ema"]["resid"], b["ema"]["resid"])),
               "ema_updates": [a["ema"]["updates"], b["ema"]["updates"]], "step": [a["step"], b["step"]]}
        res["all_bit_identical"] = all(res[k] for k in ("params", "momentum_buffers", "ema_anchor", "ema_resid"))
        return res

    ref = saved["current_a"]
    for tag in ("current_b", "fix_interval", "fix_step"):
        report[f"current_a_vs_{tag}"] = compare(ref, saved[tag])
    report["n_params"] = sum(p.numel() for p in ref["params"])
    report["n_momentum_buffers"] = sum(b is not None for b in ref["momentum_buffers"])
    # sanity: the runs moved the weights (a comparison of untrained weights would prove nothing)
    from higgs.model import build_model
    from labmind.config import load_config

    torch.manual_seed(args.seed)
    init = build_model(28, load_config(ROOT / DN6)["model"])
    report["weights_changed_from_init"] = not all(bits_equal(p.detach(), q) for p, q in zip(init.parameters(),
                                                                                           ref["params"]))
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python analysis/leak_probe.py", description=__doc__.split("\n\n")[0])
    ap.add_argument("variants", nargs="*", help="variants to run, in order (see --list)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--steps", type=int, default=None, help="measured steps (ops: calls) per variant")
    ap.add_argument("--warmup", type=int, default=None, help="steps before the first reading")
    ap.add_argument("--rows", type=int, default=None, help="synthetic training rows on the device")
    ap.add_argument("--epoch", type=int, default=150, help="epoch the schedules start at")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--data", choices=("synthetic", "real"), default="synthetic")
    ap.add_argument("--out", default=None, help="output folder (default: a new temporary folder; never runs/)")
    ap.add_argument("--objects", action="store_true", help="also diff `heap` snapshots and run `leaks` (no "
                    "allocation stacks: MallocStackLogging aborts this Python at import)")
    ap.add_argument("--identity", action="store_true", help="bit-identity check of the proposed fix")
    ap.add_argument("--child", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--save", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.list:
        for name, (kind, _, desc) in VARIANTS.items():
            print(f"{name:<20} {kind:<6} {desc}")
        return 0
    args.out = str(Path(args.out).resolve() if args.out else Path(tempfile.mkdtemp(prefix="leak_probe_")))
    if Path(args.out).is_relative_to(ROOT / "runs"):
        ap.error("--out must not be inside runs/")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    if args.child:
        child_main(args)
        return 0
    if args.identity:
        rep = identity(args)
        print(json.dumps(rep, indent=2))
        (Path(args.out) / "identity.json").write_text(json.dumps(rep, indent=2))
        return 0
    results = []
    for v in args.variants or ["full", "no_ema", "op_bce"]:
        if v not in VARIANTS:
            ap.error(f"unknown variant {v!r} (see --list)")
        results.append(spawn(v, args))
        (Path(args.out) / "results.json").write_text(json.dumps(results, indent=2))
    print_table(results)
    for r in results:
        if r.get("heap_growth"):
            print(f"\n{r['variant']}: heap growth by class over {r['steps']} steps (count, bytes, class)")
            for g in r["heap_growth"][:12]:
                print(f"  {g['count']:>9} {g['bytes']:>12}  {g['class']}")
        if r.get("leaks_summary"):
            print(f"{r['variant']}: leaks: {r['leaks_summary']}")
    print(f"\n[leak_probe] results in {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
