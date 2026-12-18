"""Structure of the six objects in the UCI HIGGS columns, for the research of 2026-12-17 on object models.

Adapted from the literature scout's two checks of that day. Training rows only (the first 1M of the paper protocol's
training range [0, 10M)); CPU, seconds. Prints:
1. per jet slot: minimum scaled pT, share of rows with zero b-tag (the column's minimum), and whether the slots are
   ordered by scaled pT, by pT and energy under scales inferred from the 20 GeV jet threshold, or by |eta|;
2. the largest ratio of slot-2 to slot-1 scaled pT (a strict pT order would need slot 1's scale at least that many
   times slot 2's);
3. the half-range of each azimuthal column (one shared scale if they agree);
4. whether m_lv equals the lepton-MET transverse mass up to one constant above the W peak, with that shared scale.

Note (2026-12-18): check 1's jet eta scale (each slot's largest |x| read as |eta| = 2.5) is superseded by
analysis/e041_eta_scale_check.py, which measures the jets' edge at 3.0. Check 1's ordering conclusion holds with the
measured units: the jets are not in pT order, as only 31.8% of events have jets 1-4 in descending pT (that script's
check 4). The computations here are left as they were: records quote the numbers this script prints.

    python analysis/research_object_slots.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from higgs.data import FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[1]
N = 1_000_000  # rows [0, 1M): inside the paper protocol's training range [0, 10M)


def col(name: str) -> int:
    return FEATURE_NAMES.index(name)


def main() -> None:
    X = np.load(ROOT / "data" / "processed" / "X.npy", mmap_mode="r")
    A = np.array(X[:N], dtype=np.float64)
    jets = range(1, 5)
    pt = A[:, [col(f"jet{k}_pt") for k in jets]]
    eta = A[:, [col(f"jet{k}_eta") for k in jets]]
    btag = A[:, [col(f"jet{k}_btag") for k in jets]]
    print("1. jet slots 1-4")
    print("   minimum scaled pT:", np.round(pt.min(0), 4))
    print("   share with zero b-tag:", np.round([np.mean(btag[:, k] == btag[:, k].min()) for k in range(4)], 3))
    gev = 20.0 / pt.min(0)  # GeV per scaled unit if each slot reaches the 20 GeV threshold (an inference)
    eta_scale = 2.5 / np.abs(eta).max(0)  # physical eta per scaled unit if each slot reaches |eta| = 2.5
    PT, ETA = pt * gev, eta * eta_scale
    E = PT * np.cosh(ETA)  # massless jets
    print("   inferred GeV per scaled unit of pT:", np.round(gev, 1))
    for name, q in [("scaled pT", pt), ("pT (inferred scales)", PT), ("E (inferred scales)", E),
                    ("|eta| (inferred scales)", np.abs(ETA))]:
        fr = [np.mean(q[:, k] >= q[:, k + 1]) for k in range(3)]
        print(f"   share with slot k >= slot k+1 in {name}: {np.round(fr, 3)}")
    print(f"2. largest scaled pT ratio slot 2 / slot 1: {np.max(pt[:, 1] / pt[:, 0]):.2f}")
    phis = ["lepton_phi", "missing_energy_phi"] + [f"jet{k}_phi" for k in jets]
    half = [0.5 * (A[:, col(c)].max() - A[:, col(c)].min()) for c in phis]
    print("3. half-range of the azimuthal columns:", dict(zip(phis, np.round(half, 4))))
    d = np.pi / float(np.mean(half))  # radians per scaled unit, one shared scale
    ptl, met, mlv = A[:, col("lepton_pt")], A[:, col("missing_energy_magnitude")], A[:, col("m_lv")]
    dphi = d * (A[:, col("lepton_phi")] - A[:, col("missing_energy_phi")])
    q = 2 * ptl * met * (1 - np.cos(dphi))  # transverse mass squared, up to the pT and MET scales
    h, e = np.histogram(mlv, bins=2000, range=(0, 3))
    spike = 0.5 * (e[h.argmax()] + e[h.argmax() + 1])
    sel = (mlv > spike * 1.02) & (q > 0)
    r = np.log(mlv[sel] ** 2 / q[sel])
    iqr = np.subtract(*np.percentile(r, [75, 25]))
    print(f"4. m_lv peak at scaled {spike:.4f} ({np.mean(np.abs(mlv / spike - 1) < 0.002):.3f} of rows within 0.2%); "
          f"above it ({sel.sum()} rows) log(m_lv^2 / transverse-mass^2) has median {np.median(r):.4f}, IQR {iqr:.5f}")


if __name__ == "__main__":
    main()
