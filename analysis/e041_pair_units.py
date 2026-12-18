"""Provenance of the constants of E041's pair features (higgs.objformer), from the training rows only.

Reads rows [0, 1M) of data/processed/X.npy, inside the paper protocol's training range [0, 10M) (their angle columns
reach the same extremes as all 10M rows: the azimuths lie on a 1 mrad grid, higgs.symmetry), on the CPU, in seconds.
Prints, beside the values in higgs.objformer:

1. each azimuthal column's range [lo, hi] (one period: phi = (x - c) * pi / h radians, c and h its centre and
   half-range; the half-ranges are those of analysis/research_object_slots.py, check 3);
2. each pseudorapidity column's largest |x| (ETA_MAX) and its edge (ETA_EDGE: eta = x * edge / max|x|), the edge
   tested as analysis/e041_eta_scale_check.py measured it, on a grid from the module's edge - 0.02 to + 0.02 in steps
   of 0.01, with the other columns at their module edges:
   a. each jet: on the events whose b-jets are known (two jets at the top b-tag level, the other two untagged), the
      interquartile range of log(m / m_bb), m the massless mass of the b-jet pair from the columns, in the three pair
      classes with that jet; the module's edge must give the smallest of their largest IQR;
   b. the lepton: the events with Delta R(lepton, jet) < 0.399 for some jet (the lepton is isolated from the jets at
      0.4); the module's edge must give the fewest;
3. the mean and standard deviation of ParT's four pair features (ln Delta R, ln k_T, ln z, ln m^2; higgs.objformer's
   PairFeatures, unstandardized, float32 as in training) over the 15 object pairs, which standardize them; with the
   quantiles, the minima and the count at the 1e-8 floor of the logarithms;
4. the lepton-missing-energy transverse mass in these units against m_lv (check 4 of research_object_slots.py);
5. the jets' pT units (PT_UNIT) reproduced from m_bb as in analysis/e041_eta_scale_check.py, check 2: the median of
   log(m_bb / m) in each of the six b-jet pair classes (m from the pT columns as they are, the jets' eta at their
   module edges), fitted as (beta_a + beta_b) / 2 by least squares, unit exp(beta); the largest residual and each jet
   slot's smallest pT in the module's units; and, through PairFeatures itself (check 3's features), ln m_bb^2 minus
   ln m^2 of each b-jet pair, 0 if the module's units are right.

Exit status 1 if a constant in higgs.objformer differs from the value measured here (ranges and maxima exactly, each
edge as the optimum of its grid, the jets' pT units to 1e-5 with the lepton's and the missing energy's at 1.0, the
standardization constants to their printed 4 decimals), or if the median of ln m_bb^2 - ln m^2 in a b-jet pair class
exceeds 1e-4 in size.

    python analysis/e041_pair_units.py
"""
from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from higgs import objformer
from higgs.data import FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[1]
N = 1_000_000  # rows [0, 1M): inside the paper protocol's training range [0, 10M)
JETS = (1, 2, 3, 4)
STEPS = (-0.02, -0.01, 0.0, 0.01, 0.02)  # check 2's grid around each module edge
ISOLATED = 0.399  # Delta R(lepton, jet) below which the lepton would not be isolated (the cut is at 0.4)
UNIT_TOL = 1e-5  # the jets' pT units, which the module holds to 5 decimals
MBB_TOL = 1e-4  # largest |median of ln m_bb^2 - ln m^2| of a b-jet pair class (the fit's residual: 9e-6 in ln m)


def iqr(v: np.ndarray) -> float:
    return float(np.subtract(*np.percentile(v, [75, 25])))


def main() -> int:
    X = np.load(ROOT / "data" / "processed" / "X.npy", mmap_mode="r")
    A = np.array(X[:N], dtype=np.float32)
    A64 = A.astype(np.float64)  # checks 2 and 5 in float64, as analysis/e041_eta_scale_check.py
    col = FEATURE_NAMES.index
    edge = objformer.ETA_EDGE
    ok = True
    print("1. azimuthal columns: [lo, hi] over the rows, and in higgs.objformer.PHI_RANGES")
    for c in objformer.PHI_COLUMNS:
        lo, hi = float(A[:, col(c)].min()), float(A[:, col(c)].max())
        mine = objformer.PHI_RANGES[c]
        same = np.float32(mine[0]) == np.float32(lo) and np.float32(mine[1]) == np.float32(hi)
        ok &= bool(same)
        print(f"   {c:20s} [{lo:.7f}, {hi:.7f}] half-range {(hi - lo) / 2:.4f}  module {mine}  {'ok' if same else 'DIFFERS'}")

    def phi(obj: str, rows=slice(None)) -> np.ndarray:  # radians
        lo, hi = objformer.PHI_RANGES[f"{obj}_phi"]
        return (A64[rows, col(f"{obj}_phi")] - (hi + lo) / 2) * np.pi / ((hi - lo) / 2)

    def eta(obj: str, e: float, rows=slice(None)) -> np.ndarray:  # at edge e
        return A64[rows, col(f"{obj}_eta")] * e / objformer.ETA_MAX[f"{obj}_eta"]

    def m_columns(a: int, b: int, rows: np.ndarray, ea: float, eb: float) -> np.ndarray:
        """The massless mass of jets a and b on ``rows`` from the pT columns as they are, their eta at edges ea, eb."""
        pa, pb = A64[rows, col(f"jet{a}_pt")], A64[rows, col(f"jet{b}_pt")]
        deta = eta(f"jet{a}", ea, rows) - eta(f"jet{b}", eb, rows)
        return np.sqrt(2.0 * pa * pb * (np.cosh(deta) - np.cos(phi(f"jet{a}", rows) - phi(f"jet{b}", rows))))

    def dr(u: tuple[np.ndarray, np.ndarray], v: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        return np.sqrt((u[0] - v[0]) ** 2 + np.angle(np.exp(1j * (u[1] - v[1]))) ** 2)

    print("2. pseudorapidity columns: largest |x| over the rows, and in higgs.objformer.ETA_MAX; the module's edge "
          "(ETA_EDGE) and eta scale")
    for c in objformer.ETA_MAX:
        m = float(np.abs(A[:, col(c)]).max())
        same = np.float32(objformer.ETA_MAX[c]) == np.float32(m)
        ok &= bool(same)
        print(f"   {c:20s} {m:.7f}  module {objformer.ETA_MAX[c]}  {'ok' if same else 'DIFFERS'};  edge {edge[c]} "
              f"(eta scale {edge[c] / m:.5f})")
    level = {}
    for j in JETS:
        b = A64[:, col(f"jet{j}_btag")]
        level[j] = np.rint(b / b[b > 0].min())  # 0, 1, 2: the b-tag levels of the scaled column
    known = {}  # per b-jet pair: the events with those two jets at the top b-tag level and the other two untagged
    for a, b in combinations(JETS, 2):
        o = [j for j in JETS if j not in (a, b)]
        known[(a, b)] = np.flatnonzero((level[a] == 2) & (level[b] == 2) & (level[o[0]] == 0) & (level[o[1]] == 0))
    print("   a. jets: largest IQR of log(m / m_bb) over the three b-pair classes with the jet, by the jet's edge (the "
          "others at the module's)")
    for j in JETS:
        c = f"jet{j}_eta"
        grid = [round(edge[c] + s, 2) for s in STEPS]
        worst = []
        for e in grid:
            spread = []
            for (a, b), rows in known.items():
                if j in (a, b):
                    ea, eb = (e if a == j else edge[f"jet{a}_eta"]), (e if b == j else edge[f"jet{b}_eta"])
                    spread.append(iqr(np.log(m_columns(a, b, rows, ea, eb) / A64[rows, col("m_bb")])))
            worst.append(max(spread))
        best = grid[int(np.argmin(worst))]
        same = best == edge[c]
        ok &= same
        print(f"      {c}: " + "  ".join(f"{e:.2f} {w:.5f}" for e, w in zip(grid, worst))
              + f"   smallest at {best:.2f}, module {edge[c]}  {'ok' if same else 'DIFFERS'}")
    at_module = {p: iqr(np.log(m_columns(*p, rows, edge[f"jet{p[0]}_eta"], edge[f"jet{p[1]}_eta"])
                               / A64[rows, col("m_bb")])) for p, rows in known.items()}
    print("      at the module's edges, IQR per b-pair class (events): "
          + ", ".join(f"j{a}j{b} {v:.5f} ({len(known[(a, b)]):,})" for (a, b), v in at_module.items()))
    print(f"   b. lepton: events per million with Delta R(lepton, jet) < {ISOLATED} for some jet, by the lepton's edge "
          "(the jets at the module's)")
    jets = [(eta(f"jet{j}", edge[f"jet{j}_eta"]), phi(f"jet{j}")) for j in JETS]
    lepton_phi = phi("lepton")
    c = "lepton_eta"
    grid = [round(edge[c] + s, 2) for s in STEPS]
    below = []
    for e in grid:
        lepton = (eta("lepton", e), lepton_phi)
        d = np.stack([dr(lepton, jet) for jet in jets], 1)
        below.append(float(np.mean(d.min(1) < ISOLATED)) * 1e6)
        if e == edge[c]:
            per_jet = (d < ISOLATED).mean(0) * 1e6
    best = grid[int(np.argmin(below))]
    same = best == edge[c]
    ok &= same
    print(f"      {c}: " + "  ".join(f"{e:.2f} {v:.0f}" for e, v in zip(grid, below))
          + f"   fewest at {best:.2f}, module {edge[c]}  {'ok' if same else 'DIFFERS'}; at the module's edges, per jet "
          + "slot: " + ", ".join(f"jet{j} {v:.0f}" for j, v in zip(JETS, per_jet)))

    feats = objformer.PairFeatures(standardize=False)
    with torch.no_grad():
        f = torch.cat([feats(torch.from_numpy(A[i:i + 100_000])) for i in range(0, N, 100_000)]).numpy()
    print("3. pair features over the 15 pairs (float32): mean, sd (module), quantiles 0.001/1/50/99/99.999%, min, "
          "at the floor")
    floor = np.float32(np.log(np.float32(objformer.LOG_FLOOR)))
    for j, name in enumerate(objformer.FEATURES):
        v = f[:, :, j].astype(np.float64).ravel()
        mean, sd = float(v.mean()), float(v.std())
        same = (round(mean, 4) == objformer.FEATURE_MEAN[j]) and (round(sd, 4) == objformer.FEATURE_SD[j])
        ok &= bool(same)
        q = np.percentile(v, [0.001, 1, 50, 99, 99.999])
        print(f"   {name:10s} mean {mean:.4f} sd {sd:.4f} (module {objformer.FEATURE_MEAN[j]}, {objformer.FEATURE_SD[j]}: "
              f"{'ok' if same else 'DIFFERS'})  quantiles {np.round(q, 2).tolist()}  min {v.min():.2f}  "
              f"at floor {int((f[:, :, j] <= floor).sum())}")
    met = [p for p, pair in enumerate(objformer.PAIRS) if objformer.OBJECTS.index("missing_energy") in pair]
    rest = [p for p in range(len(objformer.PAIRS)) if p not in met]
    for label, idx in (("with the missing energy", met), ("without it", rest)):
        g = f[:, idx, :].reshape(-1, len(objformer.FEATURES))
        q1 = [round(float(v), 2) for v in np.percentile(g, 1, axis=0)]
        print(f"   pairs {label}: 1% quantiles {q1}, minima {[round(float(v), 2) for v in g.min(0)]}")
    p_lm = objformer.PAIRS.index((0, 1))  # lepton, missing energy
    mt2 = np.exp(f[:, p_lm, 3].astype(np.float64))
    mlv = A[:, col("m_lv")].astype(np.float64)
    sel = (mlv > 0.9878 * 1.02) & (f[:, p_lm, 3] > floor)  # above the m_lv peak, as research_object_slots.py
    r = np.log(mlv[sel] ** 2 / mt2[sel])
    print(f"4. above the m_lv peak ({sel.sum()} rows): log(m_lv^2 / m_T^2) median {np.median(r):.5f}, IQR "
          f"{np.subtract(*np.percentile(r, [75, 25])):.5f}")

    print("5. the jets' pT units (PT_UNIT) from m_bb as analysis/e041_eta_scale_check.py check 2, the jets' eta at the "
          "module's edges")
    medians = {(a, b): float(np.median(np.log(A64[rows, col("m_bb")]
                                              / m_columns(a, b, rows, edge[f"jet{a}_eta"], edge[f"jet{b}_eta"]))))
               for (a, b), rows in known.items()}
    M = np.zeros((len(medians), len(JETS)))
    y = np.array(list(medians.values()))
    for r_, (a, b) in enumerate(medians):
        M[r_, a - 1] = M[r_, b - 1] = 0.5
    beta = np.linalg.lstsq(M, y, rcond=None)[0]
    for j, u in zip(JETS, np.exp(beta)):
        mine = objformer.PT_UNIT[f"jet{j}_pt"]
        same = abs(u - mine) <= UNIT_TOL
        ok &= bool(same)
        print(f"   jet{j}_pt unit {u:.7f}  module {mine}  {'ok' if same else 'DIFFERS'}")
    fixed = {c: objformer.PT_UNIT[c] for c in ("lepton_pt", "missing_energy_magnitude")}
    same = all(v == 1.0 for v in fixed.values())
    ok &= same
    pt_min = [float((A64[:, col(f"jet{j}_pt")] * objformer.PT_UNIT[f"jet{j}_pt"]).min()) for j in JETS]
    print(f"   largest |residual| of the fit {float(np.abs(M @ beta - y).max()):.1e}; the lepton's and the missing "
          f"energy's units {fixed} (not measured: their columns' units)  {'ok' if same else 'DIFFERS'}; smallest pT "
          "per jet slot in the module's units: " + ", ".join(f"{v:.5f}" for v in pt_min))
    print("   through PairFeatures (check 3's features): ln m_bb^2 - ln m^2 per b-pair class, median and IQR")
    parts = []
    for (a, b), rows in known.items():
        p = objformer.PAIRS.index((objformer.OBJECTS.index(f"jet{a}"), objformer.OBJECTS.index(f"jet{b}")))
        d = 2.0 * np.log(A64[rows, col("m_bb")]) - f[rows, p, 3].astype(np.float64)
        med = float(np.median(d))
        same = abs(med) <= MBB_TOL
        ok &= same
        parts.append(f"j{a}j{b} {med:+.6f} {iqr(d):.5f}{'' if same else ' DIFFERS'}")
    print("      " + ", ".join(parts))
    print("constants in higgs.objformer:", "all match" if ok else "SOME DIFFER")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
