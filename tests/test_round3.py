"""
Round 3: horizon / cost labels, purge, metrics, stride / seq_len slicing, the validation-only sweep guard,
and sweep.py / final.py end to end on synthetic data (CPU only, no database).
"""

import csv
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import backtest as B
import evaluate as EV
import export_sequences as E
import final
import sweep
import synthetic
import train as T
from config import (
    COST_FEE_BP_PER_SIDE, HORIZONS, PURGE_ROWS, ALL_LABELS, MIN_CLASS_SHARE, FEATURE_COLUMNS, FEATURE_SETS,
)


# labels

def test_cost_label_matches_touch_fill_forced_exit_sign():
    rng = np.random.default_rng(3)
    n, H = 400, 7
    bid = np.round(100 + np.cumsum(rng.normal(0, 0.01, n)), 2)
    ask = bid + 0.01
    mid = (bid + ask) / 2
    seg = np.zeros(n, dtype=np.int64)
    fee = 2 * COST_FEE_BP_PER_SIDE * 1e-4
    y = E.label_cost_horizon(bid, ask, seg, H)
    end_row = np.arange(n)
    seen = set()
    for t in range(0, n - H - 1):
        for direction in (1, -1):
            sig = np.zeros(n, dtype=np.int64)
            sig[t] = direction
            r = B.run_engine(sig, end_row, mid, seg, hold=H, fill="touch", bid=bid, ask=ask)
            assert len(r["gross_return"]) == 1 and r["exit_row"][0] - r["entry_row"][0] == H
            assert r["entry_row"][0] == t + 1
            if direction == 1:
                assert (y[t] == 1) == (r["gross_return"][0] > fee)
            else:
                assert (y[t] == -1) == (r["gross_return"][0] > fee)
        seen.add(y[t])
    assert seen == {-1.0, 0.0, 1.0}                 # the path exercises all three classes
    assert np.isnan(y[n - H - 1:]).all() and not np.isnan(y[:n - H - 1]).any()


def test_cost_label_hand_built_path():
    # fee = 2 bp = 2e-4; long from ask 100.01 to bid 100.04 -> +2.9999e-4 > fee -> UP
    bid = np.array([100.00, 100.00, 100.02, 100.04, 99.90, 99.90])
    ask = bid + 0.01
    y = E.label_cost_horizon(bid, ask, np.zeros(6, dtype=np.int64), 2)
    assert y[0] == 1.0                              # entry row 1 ask 100.01, exit row 3 bid 100.04
    # short at t=2: entry row 3 bid 100.04, exit row 5 ask 99.91 -> (100.04-99.91)/100.04 = 13 bp -> DOWN
    assert y[2] == -1.0
    assert np.isnan(y[3:]).all()


def test_label_whose_future_window_crosses_a_segment_is_invalid():
    seg = np.array([0] * 10 + [1] * 10)
    mid = 100.0 + np.arange(20) * 0.1
    bid, ask = mid - 0.005, mid + 0.005
    H = 3
    for y in (E.label_from_mid_horizon(mid, seg, H), E.label_cost_horizon(bid, ask, seg, H)):
        # rows t .. t+1+H must be in t's segment: t <= 5 in segment 0, 10 <= t <= 15 in segment 1
        assert not np.isnan(y[[0, 5, 10, 15]]).any()
        assert np.isnan(y[[6, 7, 8, 9, 16, 17, 18, 19]]).all()
    assert E.horizon_valid_mask(np.array([-1, -1, -1, -1, -1, -1]), 1).sum() == 0


def test_from_mid_horizon_value():
    mid = np.array([100.0, 101.0, 102.0, 100.0, 100.0, 100.0])
    y = E.label_from_mid_horizon(mid, np.zeros(6, dtype=np.int64), 2)
    assert y[0] == 1.0          # mean(101, 102) = 101.5 > 100 (1.5% > 0.5 bp)
    assert y[1] == 0.0          # mean(102, 100) = 101 == mid -> FLAT
    assert y[2] == -1.0         # mean(100, 100) = 100 < 102
    assert np.isnan(y[3:]).all()     # t + 1 + H must be <= last row (5)


# purge

def test_purge_uses_purge_rows():
    assert PURGE_ROWS == max(HORIZONS) + 1
    n, L = 6000, 20
    ends = np.arange(L - 1, n)
    sp = E.assign_splits(ends, n, L)                # default purge = PURGE_ROWS
    c1, c2 = E.cut_points(n)
    assert sp["train"].max() == c1 - PURGE_ROWS - 1
    assert sp["val"].max() == c2 - PURGE_ROWS - 1
    assert sp["val"].min() == c1 + L - 1 and sp["test"].min() == c2 + L - 1
    d = E.split_drop_counts(ends, n, L)
    assert d["purge_train"] == PURGE_ROWS


def test_exported_sequences_keep_every_label_window_inside_its_block(tmp_path):
    m = synthetic.build(str(tmp_path), n=8000)
    c1, c2 = m["c1"], m["c2"]
    tr, va = np.load(tmp_path / "end_row_train.npy"), np.load(tmp_path / "end_row_val.npy")
    assert tr.max() + 1 + max(HORIZONS) < c1 and va.max() + 1 + max(HORIZONS) < c2
    for split in ("train", "val", "test"):
        n = m["sequences"][split]
        for lab in ALL_LABELS:                       # one X per split, every label valid, values in {0,1,2}
            y = np.load(tmp_path / f"y_{split}_{lab}.npy")
            assert len(y) == n and y.min() >= 0 and y.max() <= 2
    assert m["splits"]["train"]["class_balance"]["cost_h300"]["mean_spread_bp"] > 0


# metrics

def test_metrics_on_hand_made_confusion_matrix():
    labels = np.array([0, 0, 1, 1, 1, 1, 2, 2, 2, 2])
    preds = np.array([0, 1, 1, 1, 1, 2, 2, 2, 0, 1])
    s = EV.summarize(preds, labels)
    assert s["accuracy"] == pytest.approx(0.6)
    assert s["balanced_accuracy"] == pytest.approx((0.5 + 0.75 + 0.5) / 3)
    f1 = [0.5, 2 * 0.6 * 0.75 / 1.35, 2 * (2 / 3) * 0.5 / (2 / 3 + 0.5)]
    assert s["macro_f1"] == pytest.approx(np.mean(f1))
    assert s["precision_down"] == pytest.approx(0.5) and s["recall_down"] == pytest.approx(0.5)
    assert s["precision_up"] == pytest.approx(2 / 3) and s["recall_up"] == pytest.approx(0.5)
    # UP/DOWN predictions with a non-FLAT truth: idx0 right, idx6 right, idx7 right, idx8 wrong (idx5 is FLAT)
    assert s["directional_precision"] == pytest.approx(0.75)
    assert np.array(s["confusion_matrix"]).tolist() == [[1, 1, 0], [0, 3, 1], [1, 1, 2]]


def test_always_flat_scores_low_on_balanced_metrics():
    labels = np.array([0] * 10 + [1] * 80 + [2] * 10)
    s = EV.summarize(np.ones(100, dtype=np.int64), labels)
    assert s["accuracy"] == pytest.approx(0.8)
    assert s["balanced_accuracy"] == pytest.approx(1 / 3)
    assert s["macro_f1"] < 0.4
    assert np.isnan(s["directional_precision"])     # never predicts UP/DOWN


def test_calibration_and_ece_toy_example():
    probs = np.array([[0.95, 0.03, 0.02], [0.95, 0.03, 0.02], [0.25, 0.65, 0.10], [0.25, 0.65, 0.10]])
    labels = np.array([0, 1, 1, 0])                 # one right and one wrong in each confidence group
    cal = EV.calibration(probs, labels)
    bins = cal["bins"]
    assert len(bins) == 10 and sum(b["count"] for b in bins) == 4
    assert bins[9]["count"] == 2 and bins[9]["accuracy"] == pytest.approx(0.5)
    assert bins[9]["mean_confidence"] == pytest.approx(0.95)
    assert bins[6]["count"] == 2 and bins[6]["mean_confidence"] == pytest.approx(0.65)
    assert cal["ece"] == pytest.approx(0.5 * 0.45 + 0.5 * 0.15)
    perfect = EV.calibration(np.array([[1.0, 0, 0], [0, 1.0, 0]]), np.array([0, 1]))
    assert perfect["ece"] == pytest.approx(0.0)


# stride / seq_len / names

@pytest.fixture
def xy_dir(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(25, 100, len(FEATURE_COLUMNS))).astype(np.float32)
    for split, n in (("train", 25), ("val", 25)):
        np.save(tmp_path / f"X_{split}.npy", X[:n])
        np.save(tmp_path / f"y_{split}_cost_h300.npy", rng.integers(0, 3, size=n).astype(np.int64))
    return str(tmp_path), X


def test_stride_and_seq_len_slicing_shapes(xy_dir):
    d, X = xy_dir
    out = T.load_inputs(d, "train", feature_set="core3", seq_len=50, stride=10)
    assert out.shape == (3, 50, 3)                  # rows 0, 10, 20
    idx = [FEATURE_COLUMNS.index(c) for c in FEATURE_SETS["core3"]]
    assert np.array_equal(out, X[::10, -50:, :][..., idx])
    assert T.load_inputs(d, "val", feature_set="all6", seq_len=100).shape == (25, 100, 6)
    assert T.load_inputs(d, "val", seq_len=50).shape == (25, 50, len(FEATURE_COLUMNS))   # no feature set: all stored columns
    ds = T.LOBDataset("train", "cost_h300", d, "all6", seq_len=50, stride=10)
    assert len(ds) == len(ds.y) == 3
    x, y = ds[1]
    assert tuple(x.shape) == (50, 6) and np.array_equal(x.numpy(), X[10, -50:, :6])
    with pytest.raises(ValueError):
        T.LOBDataset("val", "cost_h300", d, "all6", stride=2)
    with pytest.raises(ValueError):
        T.load_inputs(d, "train", seq_len=150)


def test_run_name_roundtrip_and_checkpoint_name():
    name = T.run_name("cost_h300", "core3", "small", 10, 50)
    assert name == "cost_h300_core3_small_s10_L50"
    assert T.run_name("cost_h300", "core3", "small", 10, 50, 2) == name + "_seed2"
    assert T.parse_run_name(name) == {"label": "cost_h300", "feature_set": "core3", "model_size": "small",
                                      "stride": 10, "seq_len": 50}
    assert T.parse_run_name("from_mid_all6_base_s1_L100")["label"] == "from_mid"
    ck = T.checkpoint_path("models", "cost_h300", "core3", "small", 10, 50, 2).replace("\\", "/")
    assert ck == "models/cost_h300_core3_small_s10_L50_seed2.pt"
    with pytest.raises(ValueError):
        T.parse_run_name("nope_core3_small_s10_L50")
    with pytest.raises(ValueError):
        T.parse_run_name("cost_h300_core3_huge_s10_L50")


def test_model_sizes_build_and_run_on_both_seq_lens():
    import torch
    big = sum(p.numel() for p in T.build_model(3, "base").parameters())
    small_m = T.build_model(3, "small")
    assert sum(p.numel() for p in small_m.parameters()) < big
    for L in (100, 50):
        assert tuple(small_m.eval()(torch.zeros(2, L, 3)).shape) == (2, 3)


# sweep guard

@pytest.fixture
def forbid_reset():
    yield
    T.forbid_test(False)


def test_sweep_guard_blocks_every_test_split_read(xy_dir, forbid_reset):
    d, X = xy_dir
    np.save(os.path.join(d, "X_test.npy"), X)
    np.save(os.path.join(d, "y_test_cost_h300.npy"), np.zeros(25, dtype=np.int64))
    np.save(os.path.join(d, "end_row_test.npy"), np.arange(25))
    assert T.load_inputs(d, "test").shape[0] == 25           # works before the guard is on
    sweep.enable_guard()
    with pytest.raises(RuntimeError):
        T.load_inputs(d, "test")
    with pytest.raises(RuntimeError):
        T.load_inputs(d, "test", feature_set="core3", seq_len=50)
    with pytest.raises(RuntimeError):
        T.LOBDataset("test", "cost_h300", d, "all6")
    with pytest.raises(RuntimeError):
        T.load_labels(d, "test", "cost_h300")
    with pytest.raises(RuntimeError):
        T.load_end_rows(d, "test")
    assert T.load_inputs(d, "val").shape[0] == 25            # train / val stay readable
    assert len(T.LOBDataset("train", "cost_h300", d, "all6")) == 25


def test_min_class_guard(tmp_path):
    y = np.array([1] * 98 + [2] * 2 + [0] * 0, dtype=np.int64)    # DOWN 0%, FLAT 98%, UP 2%
    np.save(tmp_path / "y_train_cost_h50.npy", y)
    reason = T.min_class_guard(str(tmp_path), "cost_h50")
    assert reason.startswith("<2% class in train") and "DOWN=0.00%" in reason
    y2 = np.array([0] * 30 + [1] * 40 + [2] * 30, dtype=np.int64)
    np.save(tmp_path / "y_train_cost_h50.npy", y2)
    assert T.min_class_guard(str(tmp_path), "cost_h50") is None
    assert MIN_CLASS_SHARE == 0.02


# end to end on synthetic data (CPU)

@pytest.fixture(scope="module")
def synth_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("synth")
    synthetic.build(str(d / "data"), n=8000)
    # make cost_h50 train labels almost all FLAT so the min-class guard skips it
    y = np.load(d / "data" / "y_train_cost_h50.npy")
    y[:] = 1
    y[:10] = 2
    np.save(d / "data" / "y_train_cost_h50.npy", y)
    return d


def test_sweep_validation_only_end_to_end_and_resume(synth_dir, forbid_reset):
    d = synth_dir
    # the sweep must work with NO test files at all
    for f in (d / "data").glob("*_test*.npy"):
        f.rename(str(f) + ".hidden")
    for f in (d / "data").glob("X_test.npy"):
        f.rename(str(f) + ".hidden")
    args = ["--feature-set", "core3", "--labels", "from_mid_h300", "cost_h50", "--variants", "small_s10_L50",
            "--epochs", "1", "--data-dir", str(d / "data"), "--models-dir", str(d / "models"),
            "--runs-dir", str(d / "runs")]
    sweep.main(args)
    assert T.FORBID_TEST is False                              # flag restored after the run
    path = d / "runs" / "sweep_core3.csv"
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    assert [r["run_name"] for r in rows] == ["from_mid_h300_core3_small_s10_L50_seed0",
                                             "cost_h50_core3_small_s10_L50_seed0"]
    ok, skipped = rows
    assert ok["status"] == "ok" and int(ok["horizon"]) == 300 and ok["model_balanced_accuracy"] != ""
    assert skipped["status"] == "skipped" and skipped["reason"].startswith("<2% class in train")
    assert not (d / "models" / "cost_h50_core3_small_s10_L50_seed0.pt").exists()
    assert (d / "models" / "from_mid_h300_core3_small_s10_L50_seed0.pt").exists()
    mtime = os.path.getmtime(path)
    sweep.main(args)                                           # resume: nothing re-run, no duplicate rows
    assert os.path.getmtime(path) == mtime
    assert len(list(csv.DictReader(open(path, encoding="utf-8")))) == 2


def test_final_end_to_end(synth_dir):
    d = synth_dir
    for f in (d / "data").glob("*.hidden"):                    # test files back for the final run
        f.rename(str(f)[:-len(".hidden")])
    out = d / "runs" / "final_x.json"
    res = final.main(["--config", "from_mid_h300_core3_small_s10_L50", "--seeds", "0", "1", "--epochs", "1",
                      "--data-dir", str(d / "data"), "--models-dir", str(d / "models"),
                      "--runs-dir", str(d / "runs"), "--out", str(out)])
    assert res["status"] == "ok" and set(res["per_seed"]) == {"0", "1"}
    j = json.load(open(out, encoding="utf-8"))
    assert j["hold"] == 300 and "gross_mean_bp" in j["backtest_aggregate"]
    assert j["metrics_aggregate"]["balanced_accuracy"]["n"] == 2
    skipped = final.main(["--config", "cost_h50_core3_small_s10_L50", "--seeds", "0",
                          "--data-dir", str(d / "data"), "--models-dir", str(d / "models"),
                          "--runs-dir", str(d / "runs"), "--out", str(d / "runs" / "final_skip.json")])
    assert skipped["status"] == "skipped"
