import numpy as np
import pytest

from export_sequences import (
    assign_splits, cut_points, valid_window_ends, window_ok_mask, split_drop_counts,
)

L, K = 20, 10


def make_data(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    seg = np.zeros(n, dtype=np.int64)
    breaks = [400, 1100, 1105, 2000]
    for b in breaks:
        seg[b:] += 1
    isnull = np.zeros(n, dtype=bool)
    isnull[[0] + breaks] = True            # first row of each segment
    label_ok = rng.random(n) > 0.05
    return seg, isnull, label_ok


def test_valid_ends_never_cross_segment_or_include_null_return():
    seg, isnull, label_ok = make_data()
    ends = valid_window_ends(seg, isnull, label_ok, L)
    assert len(ends) > 0
    for e in ends:
        s = e - L + 1
        assert s >= 0
        assert len(set(seg[s:e + 1])) == 1
        assert not isnull[s:e + 1].any()
        assert label_ok[e]


def test_valid_ends_complete():
    seg, isnull, label_ok = make_data()
    ends = set(valid_window_ends(seg, isnull, label_ok, L).tolist())
    for e in range(len(seg)):
        s = e - L + 1
        expect = (s >= 0 and len(set(seg[s:e + 1])) == 1
                  and not isnull[s:e + 1].any() and label_ok[e])
        assert (e in ends) == expect


def test_short_segment_yields_no_window():
    seg, isnull, label_ok = make_data()
    ends = valid_window_ends(seg, isnull, np.ones_like(label_ok), L)
    # segment starting at 1100 has 5 rows -> no window ends inside rows 1100..1104
    assert not np.any((ends >= 1100) & (ends < 1105))


def test_window_ok_mask_short_array():
    assert not window_ok_mask(np.zeros(5), np.zeros(5, bool), L).any()


@pytest.fixture
def splits_setup():
    n = 3000
    seg, isnull, label_ok = make_data(n)
    ends = valid_window_ends(seg, isnull, label_ok, L)
    sp = assign_splits(ends, n, L, K, 0.7, 0.15)
    c1, c2 = cut_points(n, 0.7, 0.15)
    return n, ends, sp, c1, c2


def test_no_label_future_window_reaches_next_block(splits_setup):
    n, ends, sp, c1, c2 = splits_setup
    assert len(sp["train"]) and len(sp["val"]) and len(sp["test"])
    assert np.all(sp["train"] + K < c1)
    assert np.all(sp["val"] + K < c2)


def test_embargo_window_start_inside_block(splits_setup):
    n, ends, sp, c1, c2 = splits_setup
    assert np.all(sp["val"] - L + 1 >= c1)
    assert np.all(sp["test"] - L + 1 >= c2)


def test_splits_disjoint_and_time_ordered(splits_setup):
    n, ends, sp, c1, c2 = splits_setup
    tr, va, te = sp["train"], sp["val"], sp["test"]
    assert not (set(tr) & set(va)) and not (set(va) & set(te)) and not (set(tr) & set(te))
    assert tr.max() + K < va.min() - L + 1  # and train labels end before val inputs start
    assert va.max() + K < te.min() - L + 1
    for a in (tr, va, te):
        assert np.all(np.diff(a) > 0)


def test_drop_counts_account_for_all_valid_windows(splits_setup):
    n, ends, sp, c1, c2 = splits_setup
    d = split_drop_counts(ends, n, L, K, 0.7, 0.15)
    kept = sum(len(v) for v in sp.values())
    assert kept + sum(d.values()) == len(ends)
