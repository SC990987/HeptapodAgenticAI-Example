"""The training loop drains an Objective-C autorelease pool (higgs.train.AutoreleasePool).

PyTorch's MPS reductions autorelease NSArray objects outside any pool, about 384 bytes per call (torch 2.11.0); without
draining, one loss per step grew q007 by about 37 MB per epoch. The leak needs MPS, so the CPU tests check the two
things the fix relies on: draining releases autoreleased Objective-C objects (macOS), and the loop drains every log
interval. The last test sees the leak itself and runs only where MPS is available.
"""

import ctypes
import sys

import pytest
import torch

from higgs import train

macos = pytest.mark.skipif(sys.platform != "darwin", reason="the Objective-C runtime is macOS only")


class _MallocStats(ctypes.Structure):
    _fields_ = [("blocks_in_use", ctypes.c_uint), ("size_in_use", ctypes.c_size_t),
                ("max_size_in_use", ctypes.c_size_t), ("size_allocated", ctypes.c_size_t)]


def _malloc_blocks() -> int:
    libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    libc.malloc_zone_statistics.argtypes = [ctypes.c_void_p, ctypes.POINTER(_MallocStats)]
    s = _MallocStats()
    libc.malloc_zone_statistics(None, ctypes.byref(s))
    return s.blocks_in_use


def _autoreleased_arrays(n: int) -> None:
    """``[NSMutableArray arrayWithCapacity:4]`` n times: autoreleased objects, like those of an MPS reduction."""
    objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    ctypes.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
    for fn in (objc.objc_getClass, objc.sel_registerName):
        fn.argtypes, fn.restype = [ctypes.c_char_p], ctypes.c_void_p
    send = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong)(
        ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value)
    cls, sel = objc.objc_getClass(b"NSMutableArray"), objc.sel_registerName(b"arrayWithCapacity:")
    for _ in range(n):
        send(cls, sel, 4)


@macos
def test_drain_releases_autoreleased_objects():
    with train.AutoreleasePool() as pool:
        pool.drain()
        before = _malloc_blocks()
        _autoreleased_arrays(5000)
        held = _malloc_blocks() - before
        pool.drain()
        left = _malloc_blocks() - before
    assert held >= 5000  # at least one block per array, kept alive by the pool
    assert left < 500  # released by the drain


def test_training_loop_drains_every_log_interval(tiny_project, monkeypatch):
    calls = []
    monkeypatch.setattr(train.AutoreleasePool, "drain", lambda self: calls.append(1))
    assert train.main(["--config", "configs/tiny.yaml"]) == 0
    # 4 epochs of 24 steps with log_every_steps 5: 4 log intervals and 1 epoch end per epoch
    assert len(calls) == 4 * (4 + 1)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="the leak is in the MPS backend")
def test_mps_reductions_do_not_accumulate_in_a_drained_pool():
    x = torch.randn(100, 300, device="mps")
    with train.AutoreleasePool() as pool:
        for _ in range(200):
            x.sum()
        torch.mps.synchronize()
        pool.drain()
        before = _malloc_blocks()
        for i in range(2000):
            x.sum()
            if i % 500 == 499:
                pool.drain()
        torch.mps.synchronize()
        pool.drain()
        grown = _malloc_blocks() - before
    assert grown < 1000  # undrained: 10 blocks per reduction with torch 2.11.0, 20,000 here
