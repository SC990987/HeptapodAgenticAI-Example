"""Early-stopping rules built on pylearn2's ``MonitorBased`` criterion.

``MonitorBased(prop_decrease=rel, N=patience)``, as in pylearn2 and in every config here: the countdown is reset
to ``patience`` when the monitored value drops below ``(1 - rel) * best``, otherwise it is decremented; ``best``
is the running minimum. The criterion signals stop while the countdown is ``<= 0``. The countdown starts at
epoch 1 (best = inf), so the first value always resets it.

``train.early_stopping.rule``:

``monitor_based`` (default; every config written before 2026-12-10)
    Stop at the first stop signal once ``min_epochs`` epochs are done. If the first signal comes earlier,
    train.py keeps those weights as ``es_trigger``.

``pylearn2_2014``
    The released Baldi et al. (2014) script's ``Or([MonitorBased(...), EpochCounter(N)])`` under the pylearn2
    of 2013-2014 (paper card arxiv:1402.4735, Ambiguities 2). ``Or`` continues while any criterion says
    continue and is a lazy ``any()``, and that ``EpochCounter`` counted its own calls, so it was called, and
    counted, only on epochs where ``MonitorBased`` signalled stop. Training therefore stops on the epoch of the
    N-th stop signal (``train.early_stopping.max_stop_signals``), counted from epoch 1 across countdown resets;
    ``train.max_epochs`` caps it. Recorded as information only: the first stop signal (``first_trigger``) and
    the epoch where pylearn2 from April 2015 on (commit ea94944) would have stopped. There ``EpochCounter``
    counts epochs from an offset it sets on its first call, which the lazy ``Or`` makes at the first stop
    signal: it stops at the first stop signal at least N epochs after the first trigger (``post2015``).
"""

from __future__ import annotations

import math
from typing import Any, Iterable

RULES = ("monitor_based", "pylearn2_2014")


def new_state(patience: int, rule: str = "monitor_based") -> dict[str, Any]:
    """Early-stopping state before epoch 1 (the dict train.py checkpoints as ``state["es"]``)."""
    es: dict[str, Any] = {"best": math.inf, "countdown": int(patience)}
    if rule == "pylearn2_2014":
        es.update(signals=0, first_trigger=None, post2015=None)
    return es


def monitor_update(es: dict[str, Any], value: float, patience: int, rel: float) -> bool:
    """One ``MonitorBased`` call at the end of an epoch; returns True if it signals stop (countdown <= 0)."""
    if value < (1.0 - rel) * es["best"]:
        es["countdown"] = int(patience)
    else:
        es["countdown"] -= 1
    es["best"] = min(es["best"], value)
    return es["countdown"] <= 0


def count_signal(es: dict[str, Any], epoch: int, signal: bool, max_signals: int) -> bool:
    """The 2013-2014 ``Or(MonitorBased, EpochCounter(max_signals))`` after ``monitor_update``.

    Counts a stop signal at ``epoch`` (1-based), records the first trigger and the post-April-2015 stop, and
    returns True when the 2014 rule stops here (the ``max_signals``-th signal).
    """
    if not signal:
        return False
    es["signals"] = int(es.get("signals") or 0) + 1
    if es.get("first_trigger") is None:
        es["first_trigger"] = int(epoch)
    if es.get("post2015") is None and epoch >= es["first_trigger"] + max_signals:
        es["post2015"] = int(epoch)
    return es["signals"] >= max_signals


def replay(values: Iterable[float], patience: int = 10, rel: float = 1e-5, rule: str = "monitor_based",
           max_signals: int | None = None) -> dict[str, Any]:
    """Replay a logged validation curve (epochs 1, 2, ...) through the same functions train.py uses.

    Returns the final state ``es``, the countdown after each epoch, the epochs of new bests, the first trigger,
    the number of stop signals over all values and, for ``pylearn2_2014``, the epoch where that rule stops
    (``stop_epoch``, None if not reached). ``countdowns``, ``bests`` and ``first_trigger`` match ``replay_es``
    in analysis/e001_curves.py. The MonitorBased part of ``es`` follows the whole curve; the 2014 counters
    (``signals``, ``first_trigger``, ``post2015``) stop at ``stop_epoch``, where training would have ended.
    """
    if rule not in RULES:
        raise ValueError(f"train.early_stopping.rule must be one of {RULES}, not {rule!r}")
    if rule == "pylearn2_2014" and not max_signals:
        raise ValueError("rule pylearn2_2014 needs max_stop_signals")
    es = new_state(patience, rule)
    countdowns: list[int] = []
    bests: list[int] = []
    first_trigger = stop_epoch = None
    for epoch, value in enumerate(values, start=1):
        value = float(value)
        if value < (1.0 - rel) * es["best"]:
            bests.append(epoch)
        signal = monitor_update(es, value, patience, rel)
        countdowns.append(es["countdown"])
        if signal and first_trigger is None:
            first_trigger = epoch
        if rule == "pylearn2_2014" and stop_epoch is None and count_signal(es, epoch, signal, int(max_signals)):
            stop_epoch = epoch
    return {"es": es, "countdowns": countdowns, "bests": bests, "first_trigger": first_trigger,
            "signals": sum(1 for c in countdowns if c <= 0), "stop_epoch": stop_epoch}
