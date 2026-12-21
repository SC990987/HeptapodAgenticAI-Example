"""E005's inputs on E004's five runs, before its script exists: an inventory, not the probe.

    python analysis/e005_inputs_check.py

E005 (memory/experiments/E005-validate-the-late-checkpoint-weight-aver.md) names, per seed of
baldi2014-dn6-all-published/0e71ceec0f-s1..s5: the snapshots checkpoints/epoch_XXXX.pt kept every 10 epochs; pair (i)
epoch_0180.pt and epoch_0200.pt; pair (ii) epoch_{E-20} and epoch_E with E the largest multiple of 10 not after the
2014-rule stop (summary.json stopping.stop_epoch); a weight average over all parameters of a network without
normalization layers or buffers; and the noise scale s, the SD over the five seeds of the val AUC at the protocol
checkpoint (E004's validation readout). For each seed this lists the snapshots and their epochs, checks that each
stored epoch (state.epoch) equals its file name, looks for iCloud conflict copies ("<stem> <n>.<ext>") and evicted
(dataless) files, and prints the model's state keys. Checkpoints are opened with mmap (tensors are not read); nothing
is evaluated and nothing is written.
"""
from __future__ import annotations

import json
import os
import re
import stat
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SEEDS = ("s1", "s2", "s3", "s4", "s5")
RUNS = {s: ROOT / f"runs/baldi2014-dn6-all-published/0e71ceec0f-{s}" for s in SEEDS}
READOUT = ROOT / "reports/E004-6-layer-dn-5-hidden-layers-of-300-under/tables/e004_validation_readout.json"
SF_DATALESS = getattr(stat, "SF_DATALESS", 0x40000000)
COPY = re.compile(r"^(?P<stem>.+) (?P<n>\d+)(?P<ext>\.[^.]+)?$")
SNAP = re.compile(r"epoch_(\d{4})\.pt")


def main() -> int:
    ok = True
    if READOUT.is_file():
        sd = json.loads(READOUT.read_text())["readout"]["rule"]["sd"][0]
        print(f"noise scale s (SD of E004's five val AUCs at the protocol checkpoint, {READOUT.relative_to(ROOT)}): "
              f"{sd:.7f}; 0.25 s = {0.25 * sd:.7f}, 0.05 s = {0.05 * sd:.7f}")
    else:
        ok = False
        print(f"missing {READOUT.relative_to(ROOT)}: run analysis/e004_test_readout.py --validation --json <it> first")
    total, model_keys = 0, None
    for s in SEEDS:
        d = RUNS[s]
        stop = json.loads((d / "summary.json").read_text())["stopping"]["stop_epoch"]
        cfg = (d / "config.yaml").read_text()
        every = re.search(r"snapshot_every_epochs:\s*(\d+)", cfg)
        keep = re.search(r"keep_snapshots:\s*(\d+)", cfg)
        files = sorted((d / "checkpoints").iterdir())
        snaps = [p for p in files if SNAP.fullmatch(p.name)]
        eps = [int(SNAP.fullmatch(p.name).group(1)) for p in snaps]
        copies = [p.name for p in files if COPY.match(p.name)]
        dataless = [p.name for p in files if os.lstat(p).st_flags & SF_DATALESS]
        E = stop // 10 * 10
        expected = list(range(10, E + 1, 10))
        mism = []
        for p, e in zip(snaps, eps):
            ck = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
            if int(ck["state"]["epoch"]) != e:
                mism.append((p.name, int(ck["state"]["epoch"])))
            if model_keys is None:
                model_keys, top = sorted(ck["model"]), sorted(ck)
        pairs = {"(i)": (180, 200), "(ii)": (E - 20, E)}
        present = {k: all((d / "checkpoints" / f"epoch_{e:04d}.pt").is_file() for e in v) for k, v in pairs.items()}
        good = eps == expected and not mism and all(present.values()) and not copies and not dataless
        ok &= good
        total += len(snaps)
        print(f"{s}: 2014-rule stop {stop}, E = {E}; config snapshot_every_epochs {every and every.group(1)}, keep_snapshots "
              f"{keep and keep.group(1)}; {len(snaps)} snapshots, epochs {eps[0]}-{eps[-1]}, every 10 from 10 to E: "
              f"{eps == expected} (missing {sorted(set(expected) - set(eps))}, extra {sorted(set(eps) - set(expected))}); "
              f"stored epoch equals the name in all: {not mism} {mism[:3]}; pair (i) {pairs['(i)']} present "
              f"{present['(i)']}, pair (ii) {pairs['(ii)']} present {present['(ii)']}; conflict copies {copies}; "
              f"dataless {dataless}")
    print(f"snapshots in all: {total}; checkpoint keys {top}; model state keys ({len(model_keys)}): {model_keys}")
    print(f"E005's inputs complete: {ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
