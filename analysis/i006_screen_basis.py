"""I006, step 3 design basis: late decline in the 40-epoch runs of I003's screen (queue q012), BatchNorm against LayerNorm.

Reads only the logged validation readouts (`metrics.jsonl`) and `summary.json` of the 18 runs of E025 (BatchNorm) and
E024 (LayerNorm), beds A (dropout 0.1, weight decay 1e-4), C (weight decay 4e-2) and D (weight decay 2e-2), seeds 1-3.
For each run: the live weights' best val AUC and its epoch, the val AUC at the final evaluation (epoch 40) and the drop
between them; for LayerNorm, also the 1-epoch EMA's (its readouts are sound; the BatchNorm arms' EMA readouts used the
live network's statistics, issue I005, and are not reported); and the active training time.

    .venv.nosync/bin/python analysis/i006_screen_basis.py
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARMS = {  # (norm, bed): run directory prefix
    ("BatchNorm", "A"): "runs/i003-dropout01-bn/a19bd4bd39",
    ("BatchNorm", "C"): "runs/i003-wd4e-2-bn/66abf80829",
    ("BatchNorm", "D"): "runs/i003-wd2e-2-bn/92e932d6a4",
    ("LayerNorm", "A"): "runs/i003-dropout01-ln/e195d658fc",
    ("LayerNorm", "C"): "runs/i003-wd4e-2-ln/e70557712c",
    ("LayerNorm", "D"): "runs/i003-wd2e-2-ln/489c1e4dce",
}
SEEDS = (1, 2, 3)


def evals(run: Path) -> list[dict]:
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines() if line.strip()]
    rows = [r for r in rows if r.get("kind") == "eval" and r.get("split") == "val"]
    by_epoch: dict[int, dict] = {}
    for r in rows:  # a resumed run may log an epoch twice; keep the last
        by_epoch[int(r["epoch"])] = r
    return [by_epoch[e] for e in sorted(by_epoch)]


def peak_and_drop(rows: list[dict], key: str) -> tuple[float, int, float, float] | None:
    vals = [(r[key], int(r["epoch"])) for r in rows if r.get(key) is not None]
    if not vals:
        return None
    best, best_epoch = max(vals)
    final = vals[-1][0]
    return best, best_epoch, final, best - final


def main() -> None:
    print("arm | seed | live: best (epoch), final, drop | ema1: best (epoch), final, drop | active min")
    summary: dict[tuple[str, str], dict[str, list[float]]] = {}
    for (norm, bed), prefix in ARMS.items():
        acc = summary.setdefault((norm, bed), {"drop": [], "peak_epoch": [], "ema1_drop": [], "minutes": []})
        for seed in SEEDS:
            run = ROOT / f"{prefix}-s{seed}"
            rows = evals(run)
            assert rows and int(rows[-1]["epoch"]) == 40, (run, rows[-1]["epoch"] if rows else None)
            live = peak_and_drop(rows, "auc")
            ema1 = peak_and_drop(rows, "auc_ema1") if norm == "LayerNorm" else None
            minutes = json.loads((run / "summary.json").read_text())["active_seconds"] / 60
            acc["drop"].append(live[3])
            acc["peak_epoch"].append(live[1])
            acc["minutes"].append(minutes)
            ema_txt = "n/a (I005)"
            if ema1 is not None:
                acc["ema1_drop"].append(ema1[3])
                ema_txt = f"{ema1[0]:.5f} ({ema1[1]}), {ema1[2]:.5f}, {ema1[3]:.5f}"
            print(f"{norm} {bed} | s{seed} | {live[0]:.5f} ({live[1]}), {live[2]:.5f}, {live[3]:.5f} | {ema_txt} | "
                  f"{minutes:.1f}")
    print()
    print("arm | live drop mean ± SD | live peak epochs | ema1 drop mean ± SD | active min")
    for (norm, bed), acc in summary.items():
        d = acc["drop"]
        e = acc["ema1_drop"]
        ema_txt = f"{statistics.mean(e):.5f} ± {statistics.stdev(e):.5f}" if e else "n/a"
        print(f"{norm} {bed} | {statistics.mean(d):.5f} ± {statistics.stdev(d):.5f} | "
              f"{', '.join(str(x) for x in acc['peak_epoch'])} | {ema_txt} | "
              f"{min(acc['minutes']):.1f}-{max(acc['minutes']):.1f}")


if __name__ == "__main__":
    main()
