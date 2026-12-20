"""Why q018's E034 seed 1 reads below E034's 10-epoch learning-rate check at the same epoch.

Written 2026-12-19 at the user's request. It compares the 2e-3 check (`e034-lrcheck-2e-3/8e71e8f048-s1`, q016) with
q018's E034 seed 1 (`e034-objformer/b3446b2f12-s1`) and reads q018's metrics only through epoch 10: no later epoch,
no other q018 run. Sections:

1. Provenance: the git commit, the files changed at launch under src/, the package versions and the resolved configs.
2. The learning rate per epoch, from the project's own schedule code and each run's resolved config.
3. Epoch 1, which both runs share (same seed, data order and one-epoch warm-up): logged training losses, the
   validation readout and the weight norms.
4. Epochs 1-10 side by side: logged learning rate, val AUC of the live weights and of the 1-epoch weight EMA.

Run: .venv.nosync/bin/python analysis/q018_e034_s1_vs_check.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import yaml

from higgs.schedules import lr_at

ROOT = Path(__file__).resolve().parents[1]
CHECK = ROOT / "runs/e034-lrcheck-2e-3/8e71e8f048-s1"
SCREEN = ROOT / "runs/e034-objformer/b3446b2f12-s1"
MAX_EPOCH = 10  # q018 is read through this epoch only


def flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, prefix + k + "."))
        else:
            out[prefix + k] = v
    return out


def read_metrics(run: Path) -> tuple[list[dict], dict[int, dict]]:
    train, evals = [], {}
    with open(run / "metrics.jsonl") as f:
        for line in f:
            d = json.loads(line)
            if d.get("kind") == "train" and d["epoch"] < MAX_EPOCH:
                train.append(d)
            elif d.get("kind") == "eval" and d.get("split") == "val":
                if d["epoch"] > MAX_EPOCH:
                    break  # nothing after epoch 10 is read
                evals[d["epoch"]] = d
    return train, evals


def main() -> None:
    print("1. Provenance")
    meta = {r: json.loads((r / "meta.json").read_text()) for r in (CHECK, SCREEN)}
    for r in (CHECK, SCREEN):
        git = meta[r]["env"]["git"]
        src_changed = [p for p in git["modified"] + git["untracked"] if p.strip('"').startswith("src/")]
        print(f"  {r.relative_to(ROOT)}: commit {git['commit'][:10]}, launched {meta[r]['created_at']}, "
              f"files changed or untracked under src/: {src_changed or 'none'}")
    pa, pb = (flat(meta[r]["env"]["packages"]) for r in (CHECK, SCREEN))
    print(f"  package versions equal: {pa == pb} ({', '.join(f'{k} {v}' for k, v in pa.items())})")
    ca, cb = (flat(yaml.safe_load((r / "config.yaml").read_text())) for r in (CHECK, SCREEN))
    diff = {k: (ca.get(k), cb.get(k)) for k in sorted(set(ca) | set(cb)) if ca.get(k) != cb.get(k)}
    print(f"  resolved config keys that differ (check, screen): {diff}")

    print("\n2. Learning rate (project code, src/higgs/schedules.py lr_at)")
    lrs = {}
    for r, c in ((CHECK, ca), (SCREEN, cb)):
        cfg = yaml.safe_load((r / "config.yaml").read_text())
        base, sched, epochs = float(cfg["optim"]["lr"]), cfg["schedule"]["lr"], int(cfg["train"]["max_epochs"])
        spe = math.ceil(10_000_000 / int(cfg["train"]["batch_size"]))
        lrs[r] = [lr_at((e + 1) * spe - 1, e, base, sched, spe, epochs) for e in range(epochs)]
    for e in range(MAX_EPOCH):
        print(f"  end of epoch {e + 1:2d}: check {lrs[CHECK][e]:.6f}, screen {lrs[SCREEN][e]:.6f} "
              f"({100 * lrs[SCREEN][e] / 0.002:.1f}% of the peak)")

    tc, ec = read_metrics(CHECK)
    ts, es = read_metrics(SCREEN)
    print("\n3. Epoch 1 (shared warm-up)")
    for a, b in zip([t for t in tc if t["epoch"] == 0], [t for t in ts if t["epoch"] == 0]):
        print(f"  training loss at step {a['step']:5d}: check {a['loss']:.12f}, screen {b['loss']:.12f}, "
              f"difference {b['loss'] - a['loss']:+.1e}")
    a, b = ec[1], es[1]
    for k in ("loss", "auc", "auc_ema1", "auc_ema5"):
        print(f"  validation {k}: check {a[k]:.12f}, screen {b[k]:.12f}, difference {b[k] - a[k]:+.1e}")
    wn = [k for k in a if k.startswith("weight_norm")]
    print(f"  weight norms after epoch 1 ({len(wn)} tensors): largest |difference| {max(abs(a[k] - b[k]) for k in wn):.1e}")

    print("\n4. Epochs 1-10: lr logged | val AUC, live weights | val AUC, 1-epoch EMA (check, screen, screen - check)")
    for e in range(1, MAX_EPOCH + 1):
        a, b = ec[e], es.get(e)
        if b is None:
            print(f"  epoch {e:2d}: no screen row yet")
            continue
        print(f"  epoch {e:2d}: {a['lr']:.6f} {b['lr']:.6f} | {a['auc']:.5f} {b['auc']:.5f} {b['auc'] - a['auc']:+.5f}"
              f" | {a['auc_ema1']:.5f} {b['auc_ema1']:.5f} {b['auc_ema1'] - a['auc_ema1']:+.5f}")


if __name__ == "__main__":
    main()
