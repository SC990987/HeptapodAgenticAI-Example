"""E003: post-hoc sensitivity of the registered comparison with Table 1 (written after the test readout).

    python analysis/e003_test_sensitivity.py

The registered readout (analysis/e003_test_readout.py, frozen at commit 2d3b217) decides E003. This script asks how
much room its equivalence statement has. It re-runs the same Welch comparison (welch_vs_published) on the five
stored test AUCs while changing one input at a time:
  1. the published SD, given as 0.002 to one significant figure (any value from 0.0015 to 0.0025 rounds to it);
  2. a downward shift of the five-seed mean, the size of a selection bias (analysis/e003_conditioning_bias.py).
It reports the 90% CI of the difference and where its lower bound reaches -0.004. It reads only the eval/test.json
files of the registered evaluation; it evaluates nothing and reads no test rows. Post hoc and descriptive: it
changes neither the decision nor the registered wording.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import optimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e003_test_readout as R  # noqa: E402


def welch(values: list[float], published_sd: float) -> dict:
    old = R.PUBLISHED_SD
    R.PUBLISHED_SD = published_sd
    try:
        return R.welch_vs_published(values)
    finally:
        R.PUBLISHED_SD = old


def main() -> None:
    test, _, info = R.load_inputs(R.ROOT)
    aucs = [test[s]["auc"] for s in R.SEEDS]
    base = welch(aucs, 0.002)
    print(f"registered: mean {base['mean']:.6f}, diff {base['diff']:+.6f}, 90% CI [{base['ci90'][0]:+.5f}, "
          f"{base['ci90'][1]:+.5f}], margin of the lower bound to -0.004: {base['ci90'][0] + R.TOL:+.5f}"
          f"{'' if not info['flags'] else '  FLAGS: ' + '; '.join(info['flags'])}")
    print("\n1. published SD (0.002 to one significant figure):")
    for sd in (0.0015, 0.0020, 0.0024, 0.0025):
        w = welch(aucs, sd)
        print(f"  SD {sd:.4f}: t {w['t']:+.2f}, df {w['df']:.2f}, p {w['p']:.3f}, 95% CI [{w['ci95'][0]:+.5f}, "
              f"{w['ci95'][1]:+.5f}], 90% CI [{w['ci90'][0]:+.5f}, {w['ci90'][1]:+.5f}] -> equivalence "
              f"{'holds' if w['ci90'][0] >= -R.TOL and w['ci90'][1] <= R.TOL else 'fails'}")
    sd_star = optimize.brentq(lambda sd: welch(aucs, sd)["ci90"][0] + R.TOL, 0.002, 0.004)
    print(f"  the lower 90% bound reaches -0.004 at a published SD of {sd_star:.5f}")
    print("\n2. downward shift of the five-seed mean (a selection bias of that size):")
    for shift in (0.0001, 0.0002, 0.0003, 0.0004):
        w = welch(list(np.asarray(aucs) - shift), 0.002)
        print(f"  -{shift:.4f}: mean {w['mean']:.5f}, 90% CI [{w['ci90'][0]:+.5f}, {w['ci90'][1]:+.5f}] -> equivalence "
              f"{'holds' if w['ci90'][0] >= -R.TOL else 'fails'}; within 0.881-0.889: {R.within_tolerance(w['mean'])}")
    shift_star = base["ci90"][0] + R.TOL
    print(f"  the lower 90% bound reaches -0.004 when the mean is lowered by {shift_star:.5f} (the SD is unchanged by a "
          f"shift)")
    worst = welch(list(np.asarray(aucs) - 0.0011), 0.002)
    print(f"  the registered worst-case bias (+0.0011 at a true mean of 0.880) would leave the mean at "
          f"{worst['mean']:.4f}: within 0.881-0.889: {R.within_tolerance(worst['mean'])}; Welch p {worst['p']:.3f}")
    print("\n3. the comparison's standard error, by source:")
    sd5 = float(np.std(aucs, ddof=1))
    ours, theirs = sd5 / np.sqrt(5), R.PUBLISHED_SD / np.sqrt(R.PUBLISHED_N)
    print(f"  ours {ours:.5f} (SD {sd5:.5f} / sqrt 5), published {theirs:.5f} (0.002 / sqrt 5), combined "
          f"{np.hypot(ours, theirs):.5f}; with infinitely many seeds of ours it would fall to {theirs:.5f}")


if __name__ == "__main__":
    main()
