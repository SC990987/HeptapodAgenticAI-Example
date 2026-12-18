"""I005, post hoc readings beside E030 (descriptive; not part of any registered rule).

Reads q013's ten BatchNorm runs (E028: runs/i003-final/1732524321-s4..s8; E029: runs/i003-final-wd4e-2/ece0601371-s4..s8)
and the outputs of two checks already run:
  --e030  E030's readout (analysis/i005_readout_check.py --json): stored statistics and draws D, E per checkpoint;
  --s5    analysis/i003_final_diagnosis.py --json (its section5: the kept 1-epoch EMAs, logged readout and draws A, B, C).
Prints:
  1. the fix's cost per run (stdout.log: "EMA BatchNorm statistics re-estimated N times ... (S s, s each)") against the
     run's active training time (summary.json);
  2. the Welch standard error of the closest comparison of kept EMAs, E028 against E029 (summary.json ema.best.ema1);
  3. how firmly the kept epoch is chosen: per run and EMA, the margin of the best logged readout over the runner-up
     epoch, and the number of epochs whose logged readout lies within twice E030's largest error (2 x 4.43e-5) of the
     best, which other re-estimation rows could have reordered;
  4. the sign of (fresh-draw readout minus stored or logged readout) per checkpoint type: a kept checkpoint chosen as
     the best of many noisy readouts should read lower on fresh rows (selection optimism); the end-of-run ones should
     not;
  5. per draw at epoch 120, in how many runs it reads above the stored readout (a draw's error shared across runs).
No model is evaluated and no test file is opened.

Usage: python analysis/i005_posthoc.py --e030 <e030.json> --s5 <diagnosis.json>
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = {"E028": "runs/i003-final/1732524321", "E029": "runs/i003-final-wd4e-2/ece0601371"}
SEEDS = (4, 5, 6, 7, 8)
E030_MAX = 4.43e-05  # E030's largest ema_readout_error (memory/experiments/E030-..., Results)
COST = re.compile(r"re-estimated (\d+) times in this session \(([\d.]+) s, ([\d.]+) s each\)")


def rd(exp: str, s: int) -> Path:
    return ROOT / f"{RUNS[exp]}-s{s}"


def evals(d: Path) -> list[dict]:
    rows = [json.loads(line) for line in open(d / "metrics.jsonl") if line.strip()]
    return sorted((r for r in rows if r.get("kind") == "eval" and r.get("split", "val") == "val"), key=lambda r: r["epoch"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--e030", type=Path, required=True)
    ap.add_argument("--s5", type=Path, required=True)
    a = ap.parse_args()
    e030 = json.loads(a.e030.read_text())
    s5 = json.loads(a.s5.read_text())["section5"]

    print("1. Cost of the fix per run (stdout.log) against active training time (summary.json)")
    for exp in RUNS:
        for s in SEEDS:
            d = rd(exp, s)
            m = [COST.search(line) for line in open(d / "stdout.log")]
            m = [x for x in m if x]
            assert len(m) == 1, (d, len(m))
            n, sec, each = int(m[0].group(1)), float(m[0].group(2)), float(m[0].group(3))
            act = float(json.loads((d / "summary.json").read_text())["active_seconds"])
            print(f"   {exp} s{s}: {n} re-estimations, {sec:.1f} s ({each:.3f} s each), {100 * sec / act:.2f}% of "
                  f"{act / 3600:.2f} active h")

    print("\n2. Kept 1-epoch EMA val AUC (summary.json ema.best.ema1), E028 against E029")
    v = {exp: np.array([json.loads((rd(exp, s) / "summary.json").read_text())["ema"]["best"]["ema1"]["auc"]
                        for s in SEEDS]) for exp in RUNS}
    for exp, x in v.items():
        print(f"   {exp}: {x.mean():.5f} +- {x.std(ddof=1):.5f}")
    se = float(np.sqrt(v["E028"].var(ddof=1) / 5 + v["E029"].var(ddof=1) / 5))
    print(f"   difference {v['E029'].mean() - v['E028'].mean():+.5f}, Welch SE {se:.2e}; E030's threshold 1e-4 is "
          f"{1e-4 / se:.2f} of it, its largest error {E030_MAX / se:.2f}")

    print(f"\n3. Kept epoch: margin over the runner-up and epochs within {2 * E030_MAX:.2e} (2 x E030's largest error) "
          f"of the best logged readout")
    for k in ("ema1", "ema5"):
        margins, ties = [], []
        for exp in RUNS:
            for s in SEEDS:
                ev = [r for r in evals(rd(exp, s)) if f"auc_{k}" in r]
                x = np.array([r[f"auc_{k}"] for r in ev])
                srt = np.sort(x)[::-1]
                margins.append(srt[0] - srt[1])
                ties.append(int((x >= srt[0] - 2 * E030_MAX).sum()) - 1)
        print(f"   {k}: margin over the runner-up {min(margins):.1e} to {max(margins):.1e}; other epochs within the "
              f"window {min(ties)} to {max(ties)} per run (readouts every epoch: {len(ev)})")

    print("\n4. Fresh-draw readout minus stored (E030) or logged (section 5) readout, by checkpoint type")
    groups = {"ema1_best (section 5, draws A, B, C)": [(r[k][0] - r["logged"][0]) for r in s5.values() for k in "ABC"]}
    for st in ("ema5_best", "ema1", "ema5"):
        groups[f"{st} (E030, draws D, E)"] = [(r[k][0] - r["stored"][0]) for key, r in e030["checkpoints"].items()
                                              if key.split(":")[2] == st for k in "DE"]
    for name, d in groups.items():
        d = np.array(d)
        print(f"   {name}: {len(d)} values, {int((d < 0).sum())} below, mean {d.mean():+.1e}, median "
              f"{np.median(d):+.1e}")

    print("\n5. At epoch 120 (ema1, ema5): runs in which each draw reads above the stored readout")
    for k in "DE":
        for st in ("ema1", "ema5"):
            d = [r[k][0] - r["stored"][0] for key, r in e030["checkpoints"].items() if key.split(":")[2] == st]
            print(f"   draw {k}, {st}: {sum(x > 0 for x in d)} of {len(d)} above")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
