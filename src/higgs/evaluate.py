"""Score a finished run on a split.

    python -m higgs.evaluate <run id | experiment | latest> --split test --reason "<pre-registered reason>"

Writes ``eval/<split>.json`` (AUC with DeLong CI, accuracy, log loss, signal
efficiencies, discovery significance) and ``eval/<split>_scores.npz`` in the run
directory, so paired tests and ensembles need no re-inference. Test-split
evaluations require ``--reason`` and are appended to the project's test ledger
(``labmind test-ledger``). Select models on validation results only.

``--checkpoint final`` (default, as the paper evaluated its final models) uses
the weights at the end of training; ``best`` the epoch with the best val AUC;
``es_trigger`` the first MonitorBased stop signal where training continued past it
(deferred by ``train.early_stopping.min_epochs``, or by the ``pylearn2_2014`` rule);
``post2015`` (rule ``pylearn2_2014``) the epoch where pylearn2 from April 2015 on would
have stopped; ``ema<k>`` (e.g. ``ema5``) the weight EMA with a k-epoch window at the stop;
``ema<k>_best`` (``runtime.ema_keep_best``) that EMA at its best val AUC among the run's
EMA readouts (the epoch is in the checkpoint and in the output's ``epoch``). EMA checkpoints
of BatchNorm networks hold the statistics their readout used: re-estimated for the averaged
weights with ``runtime.ema_bn_reestimate_rows`` (the output then carries ``bn_reestimate``),
else the live network's (I005: the checkpoint has no ``bn_reestimate``; its readout is not one
of the averaged weights, a warning goes to stderr and the output carries
``bn_live_statistics: true``).
Non-final checkpoints write ``eval/<split>@<checkpoint>.json`` and
``..._scores.npz`` (address them as ``--split test@best`` in ``labmind delong``
and ``labmind ensemble``), so they never overwrite the final model's results.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

from labmind.config import load_yaml
from labmind.project import find_project
from labmind.tracking.ledger import count_accesses, record_access
from labmind.tracking.runs import load_run, select_runs
from labmind.util import read_json, utcnow_iso, write_json


CHECKPOINT_FILES = {"final": "last", "best": "best", "es_trigger": "es_trigger", "post2015": "post2015"}
# ema1, ema5, ema20, ema0p5 (train.ema_windows_epochs) and ema1_best, ... (runtime.ema_keep_best)
_EMA_CHECKPOINT = re.compile(r"^ema\d+(p\d+)?(_best)?$")


def checkpoint_file(checkpoint: str) -> str:
    """File stem in ``checkpoints/`` for a checkpoint name."""
    if checkpoint in CHECKPOINT_FILES:
        return CHECKPOINT_FILES[checkpoint]
    if _EMA_CHECKPOINT.match(checkpoint):
        return checkpoint
    raise ValueError(f"unknown checkpoint {checkpoint!r}; use one of {sorted(CHECKPOINT_FILES)}, ema<k> or "
                     "ema<k>_best")


def evaluate_run(run_dir: str | Path, split: str = "test", checkpoint: str = "final", reason: str | None = None,
                 device: str = "auto") -> dict[str, Any]:
    import torch

    from higgs.data import load_split
    from higgs.ema import batchnorm_layers
    from higgs.model import build_model
    from higgs.train import evaluation_record, pick_device, predict

    run_dir = Path(run_dir)
    rec = load_run(run_dir, with_metrics=False)
    if split == "test" and not (reason and reason.strip()):
        raise ValueError("test-set evaluations need --reason (what was pre-registered, why now)")
    if rec.state != "completed":
        raise ValueError(f"{rec.run_id} is {rec.state}; evaluate completed runs")
    ckpt_path = run_dir / "checkpoints" / f"{checkpoint_file(checkpoint)}.pt"
    if not ckpt_path.is_file():
        hint = {"es_trigger": " (early stopping never triggered before min_epochs)",
                "post2015": " (rule pylearn2_2014 only, and only if that epoch came before the stop)"}.get(
                    checkpoint, "")
        if checkpoint.startswith("ema"):
            hint = (" (runtime.ema_keep_best not set?)" if checkpoint.endswith("_best")
                    else " (train.ema_windows_epochs not set?)")
        raise ValueError(f"{rec.run_id} has no {checkpoint} checkpoint{hint}")
    cfg = load_yaml(run_dir / "config.yaml")
    dev = pick_device(device)
    x, y = load_split(cfg["data"], split)
    model = build_model(x.shape[1], cfg["model"]).to(dev)
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(saved["model"])
    # I005: an EMA checkpoint of a BatchNorm network without bn_reestimate holds the live network's BatchNorm statistics
    live_bn = (_EMA_CHECKPOINT.match(checkpoint) is not None and saved.get("bn_reestimate") is None
               and bool(batchnorm_layers(model)))
    if live_bn:
        print(f"[higgs] WARNING: {rec.run_id}, checkpoint {checkpoint}: the BatchNorm statistics in this EMA "
              "checkpoint are the live network's, not statistics of the averaged weights (issue I005: the run did not "
              "re-estimate them, runtime.ema_bn_reestimate_rows absent or null), so this readout is not one of the "
              "averaged weights", file=sys.stderr, flush=True)
    loss, scores = predict(model, torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev),
                           int((cfg.get("runtime") or {}).get("eval_batch_size", 65536)))
    out = evaluation_record(y, scores, loss, cfg)
    out.update(checkpoint=checkpoint, evaluated_at=utcnow_iso(), split=split,
               epoch=(read_json(run_dir / "summary.json", {}) or {}).get("epochs_completed")
               if checkpoint == "final" else saved.get("epoch"))
    if saved.get("bn_reestimate") is not None:  # an EMA whose BatchNorm statistics were re-estimated for its weights
        out["bn_reestimate"] = saved["bn_reestimate"]
    elif live_bn:  # an EMA read with the live network's BatchNorm statistics (I005)
        out["bn_live_statistics"] = True
    stem = split if checkpoint == "final" else f"{split}@{checkpoint}"
    (run_dir / "eval").mkdir(exist_ok=True)
    write_json(run_dir / "eval" / f"{stem}.json", out)
    np.savez_compressed(run_dir / "eval" / f"{stem}_scores.npz", y=y.astype(np.uint8), score=scores.astype(np.float32))
    if split == "test":
        project = find_project(run_dir)
        before = count_accesses(project, rec.run_id)
        total = record_access(project, rec.run_id, "test", reason.strip(),
                              {"auc": out["auc"], "discovery_z": out["discovery_z"]}, checkpoint)
        out["test_accesses"] = {"this_run_before": before, "project_total": total}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m higgs.evaluate")
    ap.add_argument("runs", nargs="+", help="run ids, experiment names, hash prefixes or latest[:N]")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--checkpoint", default="final",
                    help="final (default) | best | es_trigger | post2015 | ema<k>, e.g. ema5 | ema<k>_best "
                         "(runtime.ema_keep_best), e.g. ema5_best")
    ap.add_argument("--reason", help="required for --split test")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)
    project = find_project()
    for path in select_runs(project.runs_dir, args.runs):
        res = evaluate_run(path, args.split, args.checkpoint, args.reason, args.device)
        z = res.get("discovery_z")
        z_txt = f"{z:.2f}" if z is not None and np.isfinite(z) else "n/a"
        line = (f"{project.rel(path)} [{args.split}, {args.checkpoint}]: AUC {res['auc']:.5f} "
                f"± {res['auc_se']:.5f}, accuracy {res['accuracy']:.4f}, discovery Z {z_txt}")
        if "test_accesses" in res:
            ta = res["test_accesses"]
            line += f" | test accesses: this run {ta['this_run_before'] + 1}, project {ta['project_total']}"
        print(line, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
