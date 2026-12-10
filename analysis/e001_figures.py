"""E001 (q003) report figure: validation AUC, effective SGD step and L2 term by epoch (read-only).

    python analysis/e001_figures.py [output_base ...]

Writes <output_base>.png and .pdf for each base given (default: the E001 report's figures folder).
Panels share the epoch axis and each shows one measure:
  (a) validation AUC per seed, with the epoch of the first MonitorBased trigger (prop_decrease=1e-5, N=10,
      replayed on the val objective; the checkpoint saved as es_trigger). The released script did not stop
      there: with the authors' pylearn2 it trained for about 1000 epochs (repository README l.10);
  (b) the effective step lr / (1 - momentum) from the logged lr and momentum, and, dashed, its continuation
      past epoch 200 from the schedule formula (lr = 0.05 * 1.0000002^-step, floor 1e-6; momentum held at 0.99),
      which no run has trained;
  (c) the L2 term 1e-5 * sum(W^2) = val objective - val loss, per seed.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e001_curves import DEFAULT, ROOT, load, replay_es  # noqa: E402

from labmind import plots  # noqa: E402

REPORT = ROOT / "reports/E001-reproduce-table-1-dn-complete-under-both/figures/stopping-and-step-size"
STEPS_PER_EPOCH = 100_000  # 10M training rows / batch 100


def projected_step(epochs: np.ndarray) -> np.ndarray:
    lr = np.maximum(0.05 * np.exp(-epochs * STEPS_PER_EPOCH * math.log(1.0000002)), 1e-6)
    return lr / (1.0 - 0.99)


def main(bases: list[Path]) -> None:
    runs = []
    for d in DEFAULT:
        _, val, _ = load(d)
        ep = np.array(sorted(val))
        auc = np.array([val[e]["auc"] for e in ep])
        loss = np.array([val[e]["loss"] for e in ep])
        obj = np.array([val[e]["objective"] for e in ep])
        step = np.array([val[e]["lr"] / (1.0 - val[e]["momentum"]) for e in ep])
        trigger, _, _ = replay_es(list(obj))
        runs.append({"seed": d.name.split("-s")[-1], "ep": ep, "auc": auc, "l2": obj - loss, "step": step,
                     "trigger": trigger})

    with plots.style() as Figure:
        fig = Figure(figsize=(6.4, 7.2), layout="constrained")
        ax_auc, ax_step, ax_l2 = fig.subplots(3, 1, sharex=True)
        for i, r in enumerate(runs):
            c = plots.PALETTE[i]
            ax_auc.plot(r["ep"], r["auc"], color=c, lw=1.2, label=f"seed {r['seed']}")
            t = r["trigger"]
            ax_auc.plot([t], [r["auc"][t - 1]], marker="v", ms=7, color=c, ls="none")
            ax_auc.annotate(f"first MonitorBased trigger\n(epoch {t})", (t, r["auc"][t - 1]),
                            xytext=[(78, 0.834), (168, 0.829)][i], textcoords="data", ha="center", fontsize=8, color=c,
                            arrowprops={"arrowstyle": "-", "color": c, "lw": 0.6})
            ax_l2.plot(r["ep"], r["l2"], color=c, lw=1.2, label=f"seed {r['seed']}")
        ax_auc.axhline(0.885, color=plots.BASELINE_COLOR, lw=1.0, ls="--")
        ax_auc.annotate("Table 1 DN, complete features: test AUC 0.885", (4, 0.885), xytext=(0, -11),
                        textcoords="offset points", fontsize=8, color=plots.BASELINE_COLOR)
        ax_auc.set_ylim(0.82, 0.89)
        ax_auc.set_ylabel("validation AUC\n(higher is better)")
        ax_auc.legend(loc="lower right")
        ax_auc.set_title("(a)", loc="left", fontsize=9)

        r0 = runs[0]  # the schedule is deterministic: both seeds log the same lr and momentum
        ax_step.plot(r0["ep"], r0["step"], color=plots.PALETTE[0], lw=1.5, label="trained (both seeds)")
        proj = np.arange(200, 401)
        ax_step.plot(proj, projected_step(proj), color=plots.BASELINE_COLOR, lw=1.5, ls="--",
                     label="schedule past epoch 200 (not trained)")
        m = int(r0["ep"][np.argmin(r0["step"])])
        ax_step.plot([m], [r0["step"].min()], marker="o", ms=5, color=plots.PALETTE[0])
        ax_step.annotate(f"minimum {r0['step'].min():.3f} at epoch {m}", (m, r0["step"].min()), xytext=(-150, -16),
                         textcoords="offset points", fontsize=8, color=plots.PALETTE[0])
        ax_step.set_yscale("log")
        ax_step.set_ylabel("effective step\nlr / (1 - momentum)")
        ax_step.legend(loc="lower left")
        ax_step.set_title("(b)", loc="left", fontsize=9)

        ax_l2.set_ylim(0.0, 0.025)
        ax_l2.set_ylabel("L2 term in val objective\n1e-5 * sum(W^2)")
        ax_l2.set_xlabel("epoch")
        ax_l2.legend(loc="lower right")
        ax_l2.set_title("(c)", loc="left", fontsize=9)
        ax_l2.set_xlim(0, 402)
        for b in bases:
            Path(b).parent.mkdir(parents=True, exist_ok=True)
            print(plots.save(fig, b))


if __name__ == "__main__":
    main([Path(a) for a in sys.argv[1:]] or [REPORT])
