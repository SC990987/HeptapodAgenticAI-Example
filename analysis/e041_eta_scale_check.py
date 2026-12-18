"""Physical units of the UCI HIGGS object columns, checked against the file's own masses and the lepton isolation cut.

E041's pair features (higgs.objformer.PairFeatures) first read each pseudorapidity column as eta = x * 2.5 / max|x|,
an assumption to be checked against a mass feature before E041's screen (E041, Setup). This check found the jets' edge
at 3.0 and the lepton's at 2.5, and the jets' pT units; higgs.objformer took them on 2026-12-18, before any run
(ETA_EDGE, PT_UNIT), and analysis/e041_pair_units.py checks them there. This script reads only ETA_MAX and PHI_RANGES
from the module, so its output is the same before and after that correction. Training rows only: rows [0, 1M) of
data/processed/X.npy, inside the paper protocol's training range [0, 10M); CPU, seconds. Azimuths as in
higgs.objformer: phi = (x - c) * pi / h (PHI_RANGES).

1. Jets: eta = x * E / max|x| per jet column, scanned over the edge E. On events whose two b-jets are known (two jets
   at the top b-tag level, the other two untagged), the massless dijet mass of the tagged pair, m^2 = 2 pT_a pT_b
   (cosh(eta_a - eta_b) - cos(phi_a - phi_b)) from the columns, against m_bb, and of the untagged pair against m_jj.
   With the right scales the log ratio is one constant per pair (the pT columns' units): its IQR is printed per E.
2. Jet pT units: from the medians of check 1 at the best E, log(m_bb / m_columns) = (beta_a + beta_b) / 2 for the six
   pairs, solved for each jet's pT unit exp(beta) relative to the mass unit; the least-squares residual, and each
   slot's smallest physical pT (one shared jet threshold if the units are right).
3. Lepton: the lepton is isolated from the jets (a hard floor in dR(lepton, jet) at the right scales). The share of
   events below dR 0.399 for each jet, for the lepton's eta edge 2.5 or 3.0 and the jets' 2.5 or 3.0; and the lowest
   quantiles of the smallest dR(lepton, jet) over a scan of the lepton's scale.
4. With the units of checks 1-2: the share of events whose jets are ordered by pT, by energy, and by |eta|.

    python analysis/e041_eta_scale_check.py
"""
from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np

from higgs import objformer
from higgs.data import FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[1]
N = 1_000_000  # rows [0, 1M): inside the paper protocol's training range [0, 10M)
JETS = (1, 2, 3, 4)
EDGES = (2.50, 2.80, 2.90, 2.95, 2.98, 3.00, 3.02, 3.05, 3.10, 3.20)


def main() -> int:
    X = np.load(ROOT / "data" / "processed" / "X.npy", mmap_mode="r")
    A = np.array(X[:N], dtype=np.float64)
    c = FEATURE_NAMES.index

    def eta_phi(obj: str, edge: float) -> tuple[np.ndarray, np.ndarray]:
        eta = A[:, c(f"{obj}_eta")] * edge / objformer.ETA_MAX[f"{obj}_eta"]
        lo, hi = objformer.PHI_RANGES[f"{obj}_phi"]
        return eta, (A[:, c(f"{obj}_phi")] - (hi + lo) / 2) * np.pi / ((hi - lo) / 2)

    def m_columns(a: int, b: int, edge: float) -> np.ndarray:
        ea, fa = eta_phi(f"jet{a}", edge)
        eb, fb = eta_phi(f"jet{b}", edge)
        pa, pb = A[:, c(f"jet{a}_pt")], A[:, c(f"jet{b}_pt")]
        return np.sqrt(2.0 * pa * pb * (np.cosh(ea - eb) - np.cos(fa - fb)))

    def dr(u: tuple[np.ndarray, np.ndarray], v: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        dphi = np.angle(np.exp(1j * (u[1] - v[1])))
        return np.sqrt((u[0] - v[0]) ** 2 + dphi ** 2)

    btag = {j: A[:, c(f"jet{j}_btag")] for j in JETS}
    level = {j: np.rint(btag[j] / btag[j][btag[j] > 0].min()) for j in JETS}  # 0, 1, 2 (scaled columns)
    print(f"rows [0, {N:,}); b-tag levels per jet slot: "
          + ", ".join(f"jet{j} {dict(zip(*np.unique(level[j], return_counts=True)))}" for j in JETS))

    print("1. jets: eta = x * E / max|x|. IQR of log(m_columns / m_given) on events whose b-jets are known")
    print("   pair  given  events   " + " ".join(f"E={e:.2f}" for e in EDGES) + "   min at")
    best_edges = []
    medians: dict[tuple[int, int], float] = {}
    for a, b in combinations(JETS, 2):
        o = [j for j in JETS if j not in (a, b)]
        sel = (level[a] == 2) & (level[b] == 2) & (level[o[0]] == 0) & (level[o[1]] == 0)
        for (p, q), given in (((a, b), "m_bb"), ((o[0], o[1]), "m_jj")):
            iqr = []
            for e in EDGES:
                r = np.log(m_columns(p, q, e)[sel] / A[sel, c(given)])
                iqr.append(float(np.subtract(*np.percentile(r, [75, 25]))))
            k = int(np.argmin(iqr))
            if iqr[k] < 0.01:
                best_edges.append(EDGES[k])
            if given == "m_bb":
                medians[(p, q)] = float(np.median(np.log(A[sel, c("m_bb")] / m_columns(p, q, 3.0)[sel])))
            print(f"   j{p}j{q}  {given}  {int(sel.sum()):7,}  " + " ".join(f"{v:.4f}" for v in iqr)
                  + f"   {EDGES[k]:.2f}")
    print(f"   edges at the minimum, where the minimum IQR is below 0.01: {sorted(set(best_edges))}")

    M = np.zeros((len(medians), 4))
    y = np.array(list(medians.values()))
    for r, (a, b) in enumerate(medians):
        M[r, a - 1] = M[r, b - 1] = 0.5
    beta = np.linalg.lstsq(M, y, rcond=None)[0]
    unit = np.exp(beta)
    pt = np.stack([A[:, c(f"jet{j}_pt")] for j in JETS], 1) * unit
    print("2. jet pT units relative to the mass unit (from m_bb at E = 3.0): "
          + ", ".join(f"jet{j} {u:.5f}" for j, u in zip(JETS, unit))
          + f"; largest |residual| {float(np.abs(M @ beta - y).max()):.1e}; smallest physical pT per slot "
          + ", ".join(f"{v:.5f}" for v in pt.min(0)))

    print("3. lepton: share of events with dR(lepton, jet) < 0.399, per jet slot (parts per million)")
    for e_lep in (2.5, 3.0):
        lep = eta_phi("lepton", e_lep)
        for e_jet in (2.5, 3.0):
            row = [float(np.mean(dr(lep, eta_phi(f"jet{j}", e_jet)) < 0.399)) * 1e6 for j in JETS]
            print(f"   lepton edge {e_lep}, jet edge {e_jet}: " + " ".join(f"jet{j} {v:7.1f}" for j, v in zip(JETS, row)))
    jets = [eta_phi(f"jet{j}", 3.0) for j in JETS]
    print("   smallest dR(lepton, jet), jets at edge 3.0: quantiles 0.01% / 0.1% / 1% by the lepton's scale")
    for s in (0.95, 1.00, 2.5 / objformer.ETA_MAX["lepton_eta"], 1.06, 1.10, 1.20, 3.0 / objformer.ETA_MAX["lepton_eta"]):
        lo, hi = objformer.PHI_RANGES["lepton_phi"]
        lep = (A[:, c("lepton_eta")] * s, (A[:, c("lepton_phi")] - (hi + lo) / 2) * np.pi / ((hi - lo) / 2))
        m = np.min(np.stack([dr(lep, j) for j in jets], 1), 1)
        print(f"     scale {s:.4f}: " + " / ".join(f"{v:.4f}" for v in np.quantile(m, [0.0001, 0.001, 0.01])))

    eta = np.stack([eta_phi(f"jet{j}", 3.0)[0] for j in JETS], 1)
    energy = pt * np.cosh(eta)
    order = lambda v: float(np.mean(np.all(np.diff(v, axis=1) <= 0, axis=1)))  # noqa: E731
    print(f"4. jets 1-4 in descending order of pT: {order(pt):.4f}; of energy: {order(energy):.4f}; in ascending |eta|: "
          f"{order(-np.abs(eta)):.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
