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
For a TabM network (``model.kind: tabm``, E040) the scores are the members' mean
probability, and the output also carries ``members``: each member's own AUC on the
split and the spread of their logits (``higgs.tabm.member_report``).

``ema<k>_best_nodup`` (``runtime.ema_keep_best_nodup``, I007) is that EMA at its best
``auc_<ema>_nodup`` readout. On the validation split (I007) the output also carries
``auc_nodup``, the AUC on the validation rows without a byte-identical training row (the
twin index of the run's protocol, ``higgs.twins``), its row count ``n_nodup`` and the
index's key ``twin_index``; for a protocol without contiguous rows (hackathon) they are
left out with a note on stderr. A test-split evaluation computes nothing of the kind: the
test rows' twins are counted only under a registered test access.

``--symmetry-copies 8`` (``evaluate_run(..., symmetry_copies=8)``; E045) reads the mean
probability over E033's eight symmetry copies of every row instead of the rows as given;
1, the default, is off (the readout above, unchanged), and any other value is refused. The
group is ``higgs.symmetry``'s, ``SymmetryGroup.from_data`` on the training rows of the run's
protocol in the run's feature columns, read from ``X.npy`` in chunks (``data.protocol``,
``data.ranges``; ``data.train_limit`` and ``data.drop_val_twins`` do not apply, so all runs
of a protocol share one group: for the paper protocol rows [0, 10M), as in training,
``analysis/e033_symmetry_average.py`` and ``analysis/final_ensemble_readout.py``). Copy k is
the network's probability on ``group.apply(x, k)``, element k of ``higgs.symmetry`` applied
to the split's rows as stored, before the network's own preprocessing (k = 0: the rows as
given), scored as the readout above scores the rows (same checkpoint, BatchNorm handling,
device and batch size). The readout's name is the checkpoint's with ``_sym8``
(``ema1_best_sym8``, ``final_sym8``): it writes ``eval/<split>@<checkpoint>_sym8.json`` and
``..._scores.npz`` with ``y`` (uint8, n), ``copies`` (float32, (8, n), element k in row k)
and ``score`` (float32: the float64 mean of the eight copies, cast). The json holds the
metrics above of that float64 mean (``auc`` its roc_auc; ``loss`` its binary cross-entropy,
probabilities clipped to [1e-12, 1 - 1e-12] as in E033), ``checkpoint`` ``<checkpoint>_sym8``
and ``symmetry``: ``copies`` 8, ``half_periods`` and ``centres`` ({column: value} of the
azimuthal, and of all angle columns) and the ``elements`` in row order; no ``members`` for a
TabM network (each member's report is the plain readout's, of the rows as given). A test-split
readout goes to the test ledger under checkpoint ``<checkpoint>_sym8``. ``labmind delong`` and
``labmind ensemble`` read it as ``--split test@ema1_best_sym8`` (``y`` and ``score``). A
feature set without angle columns (``data.features: high``) has no copies and is refused.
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
# ema1, ema5, ema20, ema0p5 (train.ema_windows_epochs), ema1_best, ... (runtime.ema_keep_best) and ema1_best_nodup, ...
# (runtime.ema_keep_best_nodup, I007)
_EMA_CHECKPOINT = re.compile(r"^ema\d+(p\d+)?(_best(_nodup)?)?$")
SYMMETRY_COPIES = (1, 8)  # --symmetry-copies: 1 (off, the rows as given) or E033's eight copies (higgs.symmetry)


def checkpoint_file(checkpoint: str) -> str:
    """File stem in ``checkpoints/`` for a checkpoint name."""
    if checkpoint in CHECKPOINT_FILES:
        return CHECKPOINT_FILES[checkpoint]
    if _EMA_CHECKPOINT.match(checkpoint):
        return checkpoint
    raise ValueError(f"unknown checkpoint {checkpoint!r}; use one of {sorted(CHECKPOINT_FILES)}, ema<k>, "
                     "ema<k>_best or ema<k>_best_nodup")


def checked_symmetry_copies(copies: Any) -> int:
    """``symmetry_copies`` as an int: 1 (off) or 8 (E033's eight copies); any other value is refused."""
    if isinstance(copies, bool) or not isinstance(copies, (int, np.integer)) or int(copies) not in SYMMETRY_COPIES:
        raise ValueError(f"symmetry_copies (--symmetry-copies) must be 8, E033's eight symmetry copies of every row "
                         f"(higgs.symmetry), or 1, off (the rows as given); not {copies!r}")
    return int(copies)


def readout_name(checkpoint: str, symmetry_copies: int = 1) -> str:
    """The readout's name in ``eval/`` file names and in the test ledger: the checkpoint's, and ``<checkpoint>_sym8``
    for the mean over E033's eight copies (``ema1_best_sym8``)."""
    return checkpoint if symmetry_copies == 1 else f"{checkpoint}_sym{symmetry_copies}"


class _GatheredRows:
    """Rows ``idx`` of ``X``'s columns [a, b), read slice by slice (``higgs.symmetry.column_ranges`` reads in chunks):
    the training rows of a protocol without contiguous rows (hackathon), never gathered whole."""

    def __init__(self, X: np.ndarray, idx: np.ndarray, a: int, b: int):
        self.X, self.idx, self.a, self.b = X, idx, a, b
        self.shape = (len(idx), b - a)

    def __getitem__(self, rows: slice) -> np.ndarray:
        return self.X[self.idx[rows], self.a:self.b]


def symmetry_group(cfg_data: dict) -> Any:
    """E033's group (``higgs.symmetry``) for a run's data: ``SymmetryGroup.from_data`` on the training rows of the
    run's protocol in the run's feature columns, read from ``X.npy`` in chunks; ``data.train_limit`` and
    ``data.drop_val_twins`` do not apply (for the paper protocol: rows [0, 10M), as in training, E033 and
    ``analysis/final_ensemble_readout.py``). A feature set without angle columns raises ValueError."""
    from higgs.data import feature_columns, split_rows
    from higgs.symmetry import SymmetryGroup

    root = Path(cfg_data.get("root", "data/processed"))
    if not (root / "X.npy").is_file():
        raise FileNotFoundError(f"{root}/X.npy not found; run `python -m higgs.data prepare` first")
    X = np.load(root / "X.npy", mmap_mode="r")
    rows = split_rows({**cfg_data, "train_limit": None}, "train", X.shape[0])
    a, b = feature_columns(cfg_data)
    return SymmetryGroup.from_data(X[rows, a:b] if isinstance(rows, slice) else _GatheredRows(X, rows, a, b), a, b)


def symmetry_record(group: Any) -> dict[str, Any]:
    """The json's ``symmetry``: the number of copies, the azimuthal columns' half-periods and the angle columns'
    centres ({column: value}), and the elements in the rows of ``copies``."""
    from higgs.symmetry import ELEMENT_NAMES, N_ELEMENTS

    return {"copies": N_ELEMENTS,
            "half_periods": {group.names[j]: float(group.half_period[j]) for j in group.azimuthal},
            "centres": {group.names[j]: float(group.centre[j]) for j in group.azimuthal + group.pseudorapidity},
            "elements": list(ELEMENT_NAMES)}


def binary_cross_entropy(y: np.ndarray, p: np.ndarray) -> float:
    """Mean binary cross-entropy of probabilities ``p`` clipped to [1e-12, 1 - 1e-12] (E033's BCE of the mean of the
    eight copies, ``analysis/i002_symmetry_check.py``)."""
    y = np.asarray(y, dtype=np.float64)
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))


def _nodup_fields(cfg_data: dict, y: np.ndarray, scores: np.ndarray, run_id: str) -> dict[str, Any]:
    """``auc_nodup``, ``n_nodup`` and ``twin_index`` of a validation evaluation (I007, ``higgs.twins``); nothing, with a
    note, for a protocol the twin index does not cover."""
    from higgs import twins

    try:
        twins.protocol_rows(cfg_data, 2 ** 62)
    except ValueError as exc:
        print(f"[higgs] {run_id}: no auc_nodup ({exc})", file=sys.stderr, flush=True)
        return {}
    index = twins.load_index(cfg_data, log=lambda m: print(m, file=sys.stderr, flush=True))
    return {**index.val_fields(y, scores), "twin_index": index.key}


def evaluate_run(run_dir: str | Path, split: str = "test", checkpoint: str = "final", reason: str | None = None,
                 device: str = "auto", *, symmetry_copies: int = 1) -> dict[str, Any]:
    import torch

    from higgs.data import load_split
    from higgs.ema import batchnorm_layers
    from higgs.model import build_model
    from higgs.symmetry import N_ELEMENTS
    from higgs.tabm import TabM, member_report
    from higgs.train import evaluation_record, pick_device, predict

    n_copies = checked_symmetry_copies(symmetry_copies)  # refused before any file is read
    name = readout_name(checkpoint, n_copies)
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
                    else " (runtime.ema_keep_best_nodup not set?)" if checkpoint.endswith("_best_nodup")
                    else " (train.ema_windows_epochs not set?)")
        raise ValueError(f"{rec.run_id} has no {checkpoint} checkpoint{hint}")
    cfg = load_yaml(run_dir / "config.yaml")
    group = None
    if n_copies > 1:  # E033's group, from the protocol's training rows, before any row of the split is read
        try:
            group = symmetry_group(cfg["data"])
        except ValueError as exc:
            raise ValueError(f"{rec.run_id}: no symmetry copies for data.features "
                             f"{cfg['data'].get('features', 'all')!r} of data.protocol "
                             f"{cfg['data'].get('protocol', 'paper')!r}: {exc}") from exc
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
    xt = torch.from_numpy(x).to(dev)
    batch_size = int((cfg.get("runtime") or {}).get("eval_batch_size", 65536))
    if group is None:
        loss, scores = predict(model, xt, torch.from_numpy(y).to(dev), batch_size)
        out = evaluation_record(y, scores, loss, cfg)
        if isinstance(model, TabM):  # E040: each member's own AUC on this split and the spread of their logits
            out["members"] = member_report(model, xt, y, batch_size)
    else:  # E033's eight copies: copy k is the readout above of group.apply(rows, k); their float64 mean is the score
        yt = torch.from_numpy(y).to(dev)
        sym = np.stack([predict(model, group.apply(xt, k), yt, batch_size)[1]
                        for k in range(N_ELEMENTS)]).astype(np.float32)  # predict's float64 holds float32 values: exact
        scores = sym.astype(np.float64).mean(axis=0)
        out = evaluation_record(y, scores, binary_cross_entropy(y, scores), cfg)
        out["symmetry"] = symmetry_record(group)
    out.update(checkpoint=name, evaluated_at=utcnow_iso(), split=split,
               epoch=(read_json(run_dir / "summary.json", {}) or {}).get("epochs_completed")
               if checkpoint == "final" else saved.get("epoch"))
    if saved.get("bn_reestimate") is not None:  # an EMA whose BatchNorm statistics were re-estimated for its weights
        out["bn_reestimate"] = saved["bn_reestimate"]
    elif live_bn:  # an EMA read with the live network's BatchNorm statistics (I005)
        out["bn_live_statistics"] = True
    if split == "val":  # I007: the AUC without the rows that have a byte-identical training row (never on test)
        out.update(_nodup_fields(cfg["data"], y, scores, rec.run_id))
    stem = split if name == "final" else f"{split}@{name}"
    (run_dir / "eval").mkdir(exist_ok=True)
    write_json(run_dir / "eval" / f"{stem}.json", out)
    if group is None:
        np.savez_compressed(run_dir / "eval" / f"{stem}_scores.npz", y=y.astype(np.uint8),
                            score=scores.astype(np.float32))
    else:
        np.savez_compressed(run_dir / "eval" / f"{stem}_scores.npz", y=y.astype(np.uint8), copies=sym,
                            score=scores.astype(np.float32))
    if split == "test":
        project = find_project(run_dir)
        before = count_accesses(project, rec.run_id)
        total = record_access(project, rec.run_id, "test", reason.strip(),
                              {"auc": out["auc"], "discovery_z": out["discovery_z"]}, name)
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
    ap.add_argument("--symmetry-copies", type=int, default=1, metavar="N",
                    help="8: the mean probability over E033's eight symmetry copies of every row (higgs.symmetry), "
                         "written as <checkpoint>_sym8 (eval/<split>@<checkpoint>_sym8.json and _scores.npz with the "
                         "copies; test ledger checkpoint <checkpoint>_sym8); 1 (default): off")
    args = ap.parse_args(argv)
    if args.symmetry_copies not in SYMMETRY_COPIES:
        ap.error(f"--symmetry-copies must be 8 (E033's eight symmetry copies of every row) or 1 (off), not "
                 f"{args.symmetry_copies}")
    shown = readout_name(args.checkpoint, args.symmetry_copies)
    project = find_project()
    for path in select_runs(project.runs_dir, args.runs):
        res = evaluate_run(path, args.split, args.checkpoint, args.reason, args.device,
                           symmetry_copies=args.symmetry_copies)
        z = res.get("discovery_z")
        z_txt = f"{z:.2f}" if z is not None and np.isfinite(z) else "n/a"
        line = (f"{project.rel(path)} [{args.split}, {shown}]: AUC {res['auc']:.5f} "
                f"± {res['auc_se']:.5f}, accuracy {res['accuracy']:.4f}, discovery Z {z_txt}")
        if "test_accesses" in res:
            ta = res["test_accesses"]
            line += f" | test accesses: this run {ta['this_run_before'] + 1}, project {ta['project_total']}"
        print(line, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
