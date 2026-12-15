"""analysis/i002_confirm_readout.py, the pre-registered readout of the I002 confirmation (E019-E021, queue q010), on
fake run directories in tmp_path: every outcome of E019's removal-or-delay rule and of the common rule of E020 and
E021 against E014 (with each failure condition), the "no verdict" case of a constant output, failed, diverged and
pending runs, the choice of the final configuration with its AUC floor and tie rule, the check of E014's stated
values, the checks that stop the readout, and the checkpoint path on tiny networks with synthetic rows. No real run
directory and no HIGGS data are read."""
import copy
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from labmind.config import dump_yaml, load_config

REPO = Path(__file__).resolve().parents[1]


def _load(name: str):
    path = REPO / "analysis" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses look their module up while the class is built
    spec.loader.exec_module(mod)
    return mod


cro = _load("i002_confirm_readout")
N = cro.N_VAL

# ---------------------------------------------------------------- fake runs
# E014's final weights (runs/i002-wd2e-2/87a97516e5-s1..s3, eval/val.json): val BCE 0.42623 +- 0.00081, val AUC
# 0.88374 +- 0.00038, so the E020/E021 threshold is a mean val BCE below 0.42461, the AUC floor 0.88336, the tie band
# 0.00162 (the values the records state).
E014 = {1: (0.42635091796875, 0.8836865316828946), 2: (0.42536723046875, 0.8841522816497496),
        3: (0.42697865625, 0.883396149947865)}
CONFIG_FILES = {"E014": "i002_wd2e-2.yaml", "E019": "i002_wd2e-2_120ep.yaml", "E020": "i002_wd4e-2.yaml",
                "E021": "i002_wd2e-2_symmetry.yaml"}
_CONFIGS: dict[str, dict] = {}


def shifted(d_bce: float, d_auc: float = 0.0) -> dict:
    """E014's values moved by (d_bce, d_auc) in every seed."""
    return {s: (b + d_bce, a + d_auc) for s, (b, a) in E014.items()}


def arm_config(key: str, seed: int, changes: dict | None = None) -> dict:
    """The arm's resolved config, as Run.start writes it to config.yaml, with optional dotted changes."""
    if key not in _CONFIGS:
        _CONFIGS[key] = load_config(REPO / "configs" / "modern" / CONFIG_FILES[key])
    cfg = copy.deepcopy(_CONFIGS[key])
    cfg["seed"] = seed
    for dotted, value in (changes or {}).items():
        *path, last = dotted.split(".")
        cur = cfg
        for p in path:
            cur = cur.setdefault(p, {})
        cur[last] = value
    return cfg


def make_run(runs: Path, key: str, seed: int, bce: float, auc: float, *, d_bce: float = 0.0004,
             d_auc: float = 0.0001, state: str = "completed", constant: bool = False, run_hash: str | None = None,
             val: dict | None = None, cfg: dict | None = None, drop_epoch: int | None = None,
             last_loss: float | None = None, scores: bool = True, ema: bool = True) -> Path:
    """A run directory with the files the readout reads. The curve: val AUC rises to auc + d_auc and val BCE falls to
    bce - d_bce at epoch `last - 10`, then both move linearly to the final values (bce, auc) at the last epoch."""
    arm = cro.ARMS[key]
    last = arm.epochs
    d = runs / arm.name / f"{run_hash or arm.hash}-s{seed}"
    d.mkdir(parents=True)
    (d / "status.json").write_text(json.dumps({"state": state}))
    if state != "completed":
        return d
    dump_yaml(arm_config(key, seed, cfg), d / "config.yaml")
    top, peak, low = last - 10, auc + d_auc, bce - d_bce
    lines = []
    for e in range(1, last + 1):
        if e <= top:
            a, lo = peak - 0.03 * (top - e) / (top - 1), low + 0.05 * (top - e) / (top - 1)
        else:
            t = (e - top) / (last - top)
            a, lo = peak - d_auc * t, low + d_bce * t
        if e == last:
            a, lo = auc, (bce if last_loss is None else last_loss)
        if e == drop_epoch:
            continue
        lines.append(json.dumps({"kind": "train", "epoch": e - 1, "step": e * 9765 - 1765, "loss": 0.4}))
        lines.append(json.dumps({"kind": "eval", "split": "val", "epoch": e, "step": e * 9765, "loss": lo, "auc": a}))
    (d / "metrics.jsonl").write_text("\n".join(lines) + "\n")
    (d / "eval").mkdir()
    (d / "eval" / "val.json").write_text(json.dumps({"n": N, "auc": auc, "loss": bce, "checkpoint": "final",
                                                     "epoch": last, **(val or {})}))
    if scores:  # one value, or two (compressed to a few kB either way)
        s = np.full(N, 0.5299241, np.float32) if constant else np.repeat(np.array([0.25, 0.75], np.float32), N // 2)
        np.savez_compressed(d / "eval" / "val_scores.npz", y=np.zeros(N, np.uint8), score=s)
    if ema:
        for name in cro.EMAS:
            (d / "eval" / f"val@{name}.json").write_text(json.dumps(
                {"n": N, "auc": auc - 0.0001, "loss": bce - 0.0002, "checkpoint": name, "epoch": last}))
    return d


def build(runs: Path, arms: dict | None = None, e014: dict = E014) -> Path:
    """E014's three runs and the given arms, {key: {seed: (bce, auc) or a dict of make_run's keyword arguments}}."""
    for s, (b, a) in e014.items():
        make_run(runs, "E014", s, b, a)
    for key, seeds in (arms or {}).items():
        for s, v in seeds.items():
            if isinstance(v, dict):
                make_run(runs, key, s, **v)
            else:
                make_run(runs, key, s, *v)
    return runs


def verdicts(res: dict) -> dict:
    return {k: v["verdict"] for k, v in res["rules"].items()}


def failed(rule: dict) -> list[str]:
    return [k for k, ok in rule["conditions"].items() if not ok]


# A complete batch: E019 supported (removal), E020 supported, E021 refuted; the final choice is E020.
E019_REMOVAL = shifted(-0.0010, +0.0002)  # every seed 0.0004 above its lowest val BCE, 0.0001 below its peak AUC
E020_PASS = shifted(-0.0030, +0.0003)  # mean drop 0.0030 > 0.00162, lower in every seed, AUC above the floor
E021_FAIL = shifted(+0.0004, -0.0001)  # mean val BCE above E014's
BATCH = {"E019": E019_REMOVAL, "E020": E020_PASS, "E021": E021_FAIL}


# ---------------------------------------------------------------- the batch on fake numbers
def test_a_complete_batch(tmp_path):
    res = cro.readout(build(tmp_path / "runs", BATCH), json_only=True)
    assert verdicts(res) == {"E019": "supported", "E020": "supported", "E021": "refuted"}
    c = res["comparator"]  # E014, read from its runs
    assert c["bce_mean"] == pytest.approx(0.4262323, abs=1e-7) and c["bce_sd"] == pytest.approx(0.0008122, abs=1e-7)
    assert c["auc_mean"] == pytest.approx(0.8837450, abs=1e-7) and c["auc_sd"] == pytest.approx(0.0003814, abs=1e-7)
    assert (c["threshold"], c["floor"], c["band"]) == pytest.approx((0.4246078, 0.8833635, 0.0016245), abs=1e-7)
    r = res["rules"]["E019"]
    assert r["bce_final_minus_lowest"] == pytest.approx([0.0004] * 3) and r["auc_peak_minus_final"] == \
        pytest.approx([0.0001] * 3)
    x = res["runs"]["E019"][2]
    assert x["run_id"] == "i002-wd2e-2-120ep/e436bf34ef-s2" and x["lowest_epoch"] == 110 and x["peak_epoch"] == 110
    assert x["curve"]["epoch"] == list(range(1, 121)) and x["constant"] is False
    r = res["rules"]["E020"]
    assert r["bce_pairs"] == pytest.approx([-0.0030] * 3) and r["bce_drop"] == pytest.approx(0.0030)
    assert r["control_bce_mean"] == pytest.approx(c["bce_mean"]) and r["auc_floor"] == pytest.approx(c["floor"])
    ch = res["final_choice"]
    assert ch["choice"] == "E020" and ch["lowest"] == "E020" and ch["tied"] == ["E020"] and not ch["by_tie_rule"]
    assert ch["eligible"] == ["E014", "E019", "E020", "E021"] and ch["left_out"] == {}  # refuted arms stay in
    assert res["created"] == [] and "checkpoint" not in x  # --json-only reads no checkpoint


@pytest.mark.parametrize("d_bce,d_auc,verdict,failing", [
    ([0.0019] * 3, [0.0004] * 3, "supported", []),
    ([0.0060] * 3, [0.0001] * 3, "refuted", ["every seed BCE within 0.002"]),  # mean final - lowest 0.006 > 0.005
    ([0.0010] * 3, [0.0012] * 3, "refuted", ["every seed AUC within 0.0005"]),  # mean peak - final 0.0012 > 0.001
    ([0.0010, 0.0030, 0.0010], [0.0001] * 3, "inconclusive", ["every seed BCE within 0.002"]),  # seed 2 only
    ([0.0005] * 3, [0.0001, 0.0001, 0.0008], "inconclusive", ["every seed AUC within 0.0005"]),  # seed 3 only
    ([0.0040] * 3, [0.0001] * 3, "inconclusive", ["every seed BCE within 0.002"]),  # beyond 0.002, mean below 0.005
])
def test_e019_removal_or_delay(tmp_path, d_bce, d_auc, verdict, failing):
    arms = {"E019": {s: {"bce": b, "auc": a, "d_bce": d_bce[s - 1], "d_auc": d_auc[s - 1]}
                     for s, (b, a) in E014.items()}}
    res = cro.readout(build(tmp_path / "runs", arms), json_only=True)
    r = res["rules"]["E019"]
    assert r["verdict"] == verdict
    assert r["bce_final_minus_lowest"] == pytest.approx(d_bce) and r["auc_peak_minus_final"] == pytest.approx(d_auc)
    assert [k for k in ("every seed BCE within 0.002", "every seed AUC within 0.0005") if not r["conditions"][k]] == \
        failing
    assert r["conditions"]["mean BCE difference > 0.005"] == (np.mean(d_bce) > 0.005)
    assert r["conditions"]["mean AUC difference > 0.001"] == (np.mean(d_auc) > 0.001)
    assert verdicts(res)["E020"] == "pending (seed 1 pending, seed 2 pending, seed 3 pending)"
    assert res["final_choice"]["status"].startswith("pending (E020 pending")


def test_e019_bounds():
    # exact binary arithmetic: the differences equal the bounds ("within" includes them, "exceeds" does not)
    zero = [0.0] * 3
    assert cro.removal_rule([0.002] * 3, zero, zero, [0.0005] * 3)["verdict"] == "supported"
    assert cro.removal_rule([0.005] * 3, zero, zero, zero)["verdict"] == "inconclusive"  # mean 0.005, not above
    assert cro.removal_rule([0.0051] * 3, zero, zero, zero)["verdict"] == "refuted"
    assert cro.removal_rule(zero, zero, zero, [0.001] * 3)["verdict"] == "inconclusive"  # mean 0.001, not above
    assert cro.removal_rule(zero, zero, zero, [0.0011] * 3)["verdict"] == "refuted"
    assert cro.removal_rule([0.0021, 0.0, 0.0], zero, zero, zero)["verdict"] == "inconclusive"
    with pytest.raises(ValueError):
        cro.removal_rule([0.0] * 2, zero, zero, zero)


@pytest.mark.parametrize("key", ["E020", "E021"])
@pytest.mark.parametrize("values,verdict,failing", [
    (shifted(-0.0030, +0.0002), "supported", []),
    (shifted(+0.0005), "refuted", ["mean margin", "seed pairs"]),
    (shifted(0.0), "refuted", ["mean margin", "seed pairs"]),  # equal means: "not below"
    (shifted(-0.0010), "inconclusive", ["mean margin"]),  # drop 0.0010 < 0.00162
    ({1: (E014[1][0] - 0.0040, E014[1][1]), 2: (E014[2][0] - 0.0040, E014[2][1]),
      3: (E014[3][0] + 0.0005, E014[3][1])}, "inconclusive", ["seed pairs"]),  # drop 0.0025, seed 3 higher
    ({s: (b - 0.0030, 0.8830) for s, (b, _) in E014.items()}, "inconclusive", ["AUC guard"]),  # 0.8830 < 0.88336
])
def test_e020_and_e021_against_e014(tmp_path, key, values, verdict, failing):
    res = cro.readout(build(tmp_path / "runs", {key: values}), json_only=True)
    r = res["rules"][key]
    assert r["verdict"] == verdict and failed(r) == failing
    assert r["bce_pairs"] == pytest.approx([values[s][0] - E014[s][0] for s in (1, 2, 3)], abs=1e-12)


def test_a_constant_output_gives_its_arm_no_verdict(tmp_path):
    arms = copy.deepcopy(BATCH)
    arms["E020"][2] = {"bce": 0.6913195, "auc": 0.5, "constant": True}  # one score for every validation row
    arms["E019"][1] = {"bce": 0.6913200, "auc": 0.5, "constant": True, "d_auc": 0.0}
    res = cro.readout(build(tmp_path / "runs", arms), json_only=True)
    assert verdicts(res) == {"E019": "no verdict (seed 1 gives one score for every validation row)",
                             "E020": "no verdict (seed 2 gives one score for every validation row)",
                             "E021": "refuted"}
    assert res["runs"]["E020"][2]["constant"] is True and res["runs"]["E020"][1]["constant"] is False
    ch = res["final_choice"]  # left out of the choice; E021 (refuted) stays a candidate
    assert set(ch["left_out"]) == {"E019", "E020"} and ch["eligible"] == ["E014", "E021"]
    assert ch["choice"] == "E014" and ch["tied"] == ["E014", "E021"]  # E021 is 0.0004 above: tied, but costlier


def test_failed_diverged_and_pending_runs(tmp_path):
    arms = copy.deepcopy(BATCH)
    arms["E021"][3] = {"bce": 0.0, "auc": 0.0, "state": "diverged"}
    arms["E020"][1] = {"bce": 0.0, "auc": 0.0, "state": "failed"}
    arms["E019"][2] = {"bce": 0.0, "auc": 0.0, "state": "running"}
    res = cro.readout(build(tmp_path / "runs", arms), json_only=True)
    assert verdicts(res) == {"E019": "pending (seed 2 running)", "E020": "no verdict (seed 1 failed)",
                             "E021": "no verdict (seed 3 diverged)"}
    assert res["final_choice"] == {"choice": None, "status": "pending (E019 pending (seed 2 running))"}
    del arms["E019"][2]  # no run directory yet
    res = cro.readout(build(tmp_path / "runs2", arms), json_only=True)
    assert verdicts(res)["E019"] == "pending (seed 2 pending)" and res["final_choice"]["choice"] is None


def test_the_tie_rule_through_the_readout(tmp_path):
    # E019 has the lowest mean val BCE, 0.0010 below E014's: within the band (0.00162), so the cheaper E014 is chosen
    arms = {"E019": shifted(-0.0010, +0.0001), "E020": shifted(+0.0010), "E021": shifted(+0.0020)}
    res = cro.readout(build(tmp_path / "runs", arms), json_only=True)
    ch = res["final_choice"]
    assert ch["lowest"] == "E019" and ch["tied"] == ["E014", "E019"] and ch["choice"] == "E014" and ch["by_tie_rule"]


# ---------------------------------------------------------------- the final choice as a pure function
FLOOR, BAND = 0.88336, 0.00162


def arms_with(**bce_auc) -> dict:
    """E014 at its values, the other arms far above it in val BCE, except those given."""
    out = {k: {"status": "", "bce_mean": 0.4300, "auc_mean": 0.8840} for k in cro.CHOICE_ARMS}
    out["E014"] = {"status": "", "bce_mean": 0.42623, "auc_mean": 0.88374}
    for k, v in bce_auc.items():
        out[k] = v if isinstance(v, dict) else {"status": "", "bce_mean": v[0], "auc_mean": v[1]}
    return out


@pytest.mark.parametrize("arms,choice,tied", [
    (arms_with(E020=(0.4220, 0.8845), E019=(0.4245, 0.8840)), "E020", ["E020"]),  # the lowest, nothing tied
    (arms_with(E019=(0.4220, 0.8845), E021=(0.4230, 0.8840)), "E021", ["E019", "E021"]),  # 40 epochs before 120
    (arms_with(E021=(0.4220, 0.8845), E020=(0.4235, 0.8840)), "E020", ["E020", "E021"]),  # one switch before two
    (arms_with(E019=(0.4250, 0.8845)), "E014", ["E014", "E019"]),  # E014 0.00123 above: tied and cheaper
    (arms_with(E020=(0.4255, 0.8840)), "E014", ["E014", "E020"]),  # equal cost: E014, the comparator, is kept
    (arms_with(E020=(0.4270, 0.8840), E014=(0.4262, 0.8837)), "E014", ["E014", "E020"]),
    (arms_with(E021=(0.4200, 0.8830), E020=(0.4230, 0.8845)), "E020", ["E020"]),  # E021 below the floor
    (arms_with(E020={"status": "no verdict (seed 2 gives one score for every validation row)"},
               E021=(0.4230, 0.8840)), "E021", ["E021"]),  # a no-verdict arm is left out
    (arms_with(E019={"status": "no verdict (seed 1 diverged)"}, E020={"status": "no verdict (seed 3 failed)"},
               E021={"status": "no verdict (seed 2 failed)"}), "E014", ["E014"]),
])
def test_final_choice(arms, choice, tied):
    ch = cro.final_choice(arms, FLOOR, BAND)
    assert ch["status"] == "chosen" and ch["choice"] == choice and ch["tied"] == tied
    assert ch["by_tie_rule"] == (choice != ch["lowest"])
    assert all(k not in ch["eligible"] for k in ch["left_out"])


def test_final_choice_bounds_and_pending():
    # exact binary arithmetic: 0.75 - 0.5 equals the band, so the arms are tied ("within" includes the bound)
    arms = arms_with(E014=(2.0, 1.0), E020=(2.0, 1.0), E019=(0.5, 1.0), E021=(0.75, 1.0))
    assert cro.final_choice(arms, 1.0, 0.25)["choice"] == "E021"  # the AUC floor is met exactly too
    arms["E021"]["bce_mean"] = 0.7500001
    assert cro.final_choice(arms, 1.0, 0.25)["choice"] == "E019"
    arms["E019"]["auc_mean"] = 0.9999999  # below the floor
    assert cro.final_choice(arms, 1.0, 0.25)["choice"] == "E021"
    arms = arms_with(E019={"status": "pending (seed 3 running)"}, E020=(0.40, 0.89))
    assert cro.final_choice(arms, FLOOR, BAND) == {"choice": None,
                                                   "status": "pending (E019 pending (seed 3 running))"}


# ---------------------------------------------------------------- E014, the comparator
def test_e014_must_have_the_values_the_records_state(tmp_path):
    e014 = {**E014, 3: (E014[3][0] + 0.0010, E014[3][1])}  # mean 0.42657, SD 0.00133
    with pytest.raises(cro.ReadoutError, match=r"val BCE mean 0\.42657 \(records: 0\.42623\); val BCE SD 0\.00132"):
        cro.readout(build(tmp_path / "runs", BATCH, e014=e014), json_only=True)
    e014 = {**E014, 1: (E014[1][0], E014[1][1] - 0.0002)}  # the AUC floor moves
    with pytest.raises(cro.ReadoutError, match="val AUC mean 0.88368"):
        cro.readout(build(tmp_path / "runs2", BATCH, e014=e014), json_only=True)
    with pytest.raises(cro.ReadoutError, match="comparator.*seed 3 pending"):
        cro.readout(build(tmp_path / "runs3", BATCH, e014={s: E014[s] for s in (1, 2)}), json_only=True)


# ---------------------------------------------------------------- checks that stop the readout
@pytest.mark.parametrize("damage,message", [
    ("second_run", "exactly one is required"),
    ("wrong_hash", r"is not the queued configuration \(i002-wd2e-2-symmetry/5d777b19e9-s1, queue/q010"),
    ("best_checkpoint", "'best' checkpoint, not 'final'"),
    ("e019_epoch_119", "from epoch 119, not 120"),
    ("e019_min_epochs", "train.early_stopping.min_epochs is 40, not 120"),
    ("weight_decay", "optim.weight_decay is 0.02, not 0.04"),
    ("symmetry_off", "train.augment.symmetry is False, not True"),
    ("missing_epoch", "119 records, epochs 1-120, not one 'eval' record for each epoch 1-120"),
    ("log_mismatch", "differs from the last 'eval' record"),
    ("constant_but_auc", "one score for every validation row, but val AUC 0.884"),
    ("auc_half_not_constant", "rounds to 0.5000, but the scores are not one value"),
    ("no_scores", "eval/val_scores.npz is missing"),
    ("val_limit", "data.val_limit is 20000, not None"),
])
def test_checks_stop_the_readout(tmp_path, damage, message):
    runs = tmp_path / "runs"
    arms = copy.deepcopy(BATCH)
    kw = {"second_run": ("E020", 2, {}), "wrong_hash": ("E021", 1, {"run_hash": "0123456789"}),
          "best_checkpoint": ("E020", 2, {"val": {"checkpoint": "best"}}),
          "e019_epoch_119": ("E019", 2, {"val": {"epoch": 119}}),
          "e019_min_epochs": ("E019", 1, {"cfg": {"train.early_stopping.min_epochs": 40}}),
          "weight_decay": ("E020", 3, {"cfg": {"optim.weight_decay": 0.02}}),
          "symmetry_off": ("E021", 1, {"cfg": {"train.augment.symmetry": False}}),
          "missing_epoch": ("E019", 3, {"drop_epoch": 57}),
          "log_mismatch": ("E020", 1, {"last_loss": E020_PASS[1][0] + 1e-4}),
          "constant_but_auc": ("E020", 2, {"constant": True}),
          "auc_half_not_constant": ("E021", 2, {"auc": 0.50001}),
          "no_scores": ("E020", 1, {"scores": False}),
          "val_limit": ("E021", 3, {"cfg": {"data.val_limit": 20000}})}[damage]
    key, seed, change = kw
    b, a = arms[key][seed]
    arms[key][seed] = {"bce": b, "auc": a, **change}
    build(runs, arms)
    if damage == "second_run":
        make_run(runs, "E020", 2, b, a, run_hash="0123456789")
    with pytest.raises(cro.ReadoutError, match=message):
        cro.readout(runs, json_only=True)
    assert cro.main(["--runs-dir", str(runs), "--json-only"]) == 2


def test_cli_prints_the_verdicts_and_writes_json(tmp_path, capsys):
    runs = build(tmp_path / "runs", BATCH)
    out = tmp_path / "readout.json"
    assert cro.main(["--runs-dir", str(runs), "--json-only", "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "E019 -> SUPPORTED (removal)" in text
    assert "-> SUPPORTED" in text.split("E020 weight decay 4e-2, 40 epochs (i002-wd4e-2):")[1].splitlines()[0]
    assert "-> REFUTED" in text.split("E021 weight decay 2e-2 + symmetry copies")[1].splitlines()[0]
    assert "final configuration -> E020 (i002-wd4e-2): the lowest mean val BCE" in text
    assert "seed 2: e20 " in text and "e120 0.88435 / 0.42437" in text  # E019's curve, every 20 epochs
    saved = json.loads(out.read_text())
    assert {k: v["verdict"] for k, v in saved["rules"].items()} == verdicts(cro.readout(runs, json_only=True))
    assert saved["final_choice"]["choice"] == "E020" and len(saved["runs"]["E019"]["1"]["curve"]["auc"]) == 120


# ---------------------------------------------------------------- the checkpoint path (tiny networks, synthetic rows)
def test_checkpoint_readouts_and_a_missing_ema_of_the_120_epoch_arm(tmp_path, monkeypatch):
    import higgs.evaluate
    from higgs.model import build_model

    runs = tmp_path / "runs"
    tiny = {"model.widths": [8, 8]}
    arms = {k: {s: {"bce": b, "auc": a, "cfg": tiny} for s, (b, a) in v.items()} for k, v in BATCH.items()}
    arms["E019"][1]["ema"] = False  # created through higgs.evaluate (patched below) and read back at epoch 120
    for s, (b, a) in E014.items():
        make_run(runs, "E014", s, b, a, cfg=tiny)
    build(runs, arms, e014={})
    for i, d in enumerate(sorted(runs.glob("*/*-s*"))):  # a different tiny network in every run
        torch.manual_seed(i)
        (d / "checkpoints").mkdir()
        torch.save({"model": build_model(28, arm_config("E014", 1, tiny)["model"]).state_dict()},
                   d / "checkpoints" / "last.pt")
    rng = np.random.default_rng(0)
    xv, xt = rng.normal(size=(600, 28)).astype(np.float32), rng.normal(size=(500, 28)).astype(np.float32)
    yv, yt = (rng.random(600) < 0.53).astype(np.float64), (rng.random(500) < 0.53).astype(np.float64)
    monkeypatch.setattr(cro.screen, "load_rows", lambda rows: (xv, yv) if isinstance(rows, tuple) else (xt, yt))
    monkeypatch.setattr(cro.screen, "training_subset_rows", lambda: np.arange(500))
    made = []

    def fake_evaluate(run_dir, split, checkpoint, device):
        assert (split, device) == ("val", "cpu")
        made.append(checkpoint)
        (Path(run_dir) / "eval" / f"val@{checkpoint}.json").write_text(json.dumps(
            {"n": N, "auc": 0.88, "loss": 0.43, "checkpoint": checkpoint, "epoch": 120}))

    monkeypatch.setattr(higgs.evaluate, "evaluate_run", fake_evaluate)
    threads = torch.get_num_threads()
    res = cro.readout(runs, json_only=False, threads=2)
    assert torch.get_num_threads() == threads  # restored
    assert made == ["ema1", "ema5"] and res["created"] == ["i002-wd2e-2-120ep/e436bf34ef-s1 val@ema1",
                                                          "i002-wd2e-2-120ep/e436bf34ef-s1 val@ema5"]
    assert res["runs"]["E019"][1]["ema"]["ema5"] == {"loss": 0.43, "auc": 0.88}
    for key in cro.ARMS:
        for s in (1, 2, 3):
            ck = res["runs"][key][s]["checkpoint"]
            assert ck["gap"] == pytest.approx(ck["val_bce"] - ck["train_bce"])
            assert ck["val_bce_isotonic"] <= ck["val_bce"] + 1e-12
    sec = res["secondary"]
    for key in cro.NEW_ARMS:
        iso = [res["runs"][key][s]["checkpoint"]["val_bce_isotonic"]
               - res["runs"]["E014"][s]["checkpoint"]["val_bce_isotonic"] for s in (1, 2, 3)]
        assert sec[key]["isotonic_pairs"] == pytest.approx(iso) and sec[key]["isotonic_diff"] == pytest.approx(
            np.mean(iso))
    assert "gain_disappears_after_recalibration" in sec["E020"]  # its mean val BCE is below E014's
    assert "gain_disappears_after_recalibration" not in sec["E021"]  # above
    assert sec["E019"]["n"] == 3 and sec["E019"]["lowest_epochs"] == [110] * 3
    assert verdicts(res) == {"E019": "supported", "E020": "supported", "E021": "refuted"}


# ---------------------------------------------------------------- the registration
QUOTED = {  # the rules as the records word them; the readout's docstring quotes them
    "E019-weight-decay-2e-2-at-120-epochs-the-regi": [
        "Decision rule (removal or delay), read from each run's per-epoch 'eval' records in `metrics.jsonl` (epochs "
        "1-120) and its final weights (`eval/val.json`, epoch 120), the peak being the first epoch with the highest "
        "val AUC, as in the screen readout:",
        "- supported (removal) if in all 3 seeds the final-weights val BCE is within 0.002 of the run's lowest "
        "per-epoch val BCE and the final-weights val AUC within 0.0005 of the run's peak val AUC;",
        "- refuted (delay) if the 3-seed mean of the final-weights val BCE minus the run's lowest val BCE exceeds "
        "0.005, or the 3-seed mean of the peak val AUC minus the final-weights val AUC exceeds 0.001;",
        "- inconclusive otherwise.",
        "A run whose final weights give one score for every validation row (val AUC 0.5000) gives its arm no verdict "
        "(rigor review of the screen, 2026-12-14).",
        "Choice of the final configuration (I002 step 5), common to E019, E020 and E021 and fixed before their runs: "
        "among E014, E019, E020 and E021, leaving out arms with no verdict, the arm with the lowest 3-seed mean "
        "final-weights val BCE whose mean val AUC is no lower than E014's mean minus one E014 val AUC seed SD "
        "(0.88336). An arm within twice E014's val BCE seed SD (0.00162) of the lowest is tied with it, and a tie "
        "goes to the cheaper arm (40 epochs before 120, one switch before two); a tie between E014 and E020, which "
        "cost the same, goes to E014, the comparator. The final model trains that "
        "configuration with fresh seeds.",
    ],
    "E020-weight-decay-4e-2-against-2e-2-for-the-l": [
        "Decision rule: the screen's common rule (E011) with E014 as the comparator, on the same seeds. E014's values "
        "come from its `eval/val.json` (I002 screen readout of 2026-12-14): val BCE 0.42623 ± 0.00081, val AUC "
        "0.88374 ± 0.00038 (sample SD, ddof 1). Supported if the 3-seed mean final-weights val BCE is below E014's by "
        "more than twice E014's val BCE seed SD (below 0.42461), lower than E014's in all 3 seed pairs, and the mean "
        "val AUC is no lower than E014's mean minus one E014 val AUC seed SD (0.88336); refuted if the mean val BCE "
        "is not below E014's; inconclusive otherwise. A run whose final weights give one score for every validation "
        "row (val AUC 0.5000) gives its arm no verdict. Choice of the final configuration: as E019.",
    ],
    "E021-symmetry-copies-on-top-of-weight-decay-2": [
        "Decision rule: as E020, with E014 as the comparator on the same seeds. Choice of the final configuration: "
        "as E019.",
    ],
}


def _words(text: str) -> str:
    return " ".join(text.split())


@pytest.mark.parametrize("record", sorted(QUOTED))
def test_the_docstring_quotes_the_registered_rules(record):
    text = _words((REPO / "memory" / "experiments" / f"{record}.md").read_text())
    doc = _words(cro.__doc__)
    for quote in QUOTED[record]:
        assert _words(quote) in text, (record, quote[:60])
        assert _words(quote) in doc, (record, quote[:60])
    assert "before any run of q010" in doc and "The test split is never read" in doc
    records = " ".join((REPO / "memory" / "experiments" / f"{r}.md").read_text() for r in QUOTED)
    assert all(v in records and v in doc for v in cro.STATED.values())  # E014's values as stated
