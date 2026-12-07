"""
Order-flow imbalance features (synthetic arrays, no database).
"""

import numpy as np
import pytest

from config import OFI_BASE_COLUMNS, OFI_CLIP, OFI_FEATURE_COLUMNS, OFI_INT_COLUMNS, OFI_LEVELS
from export_sequences import (fit_ofi_pca, integrated_ofi, ofi_features, ofi_level, ofi_norm_levels,
                              segment_start_mask)


def e1(bid_p, bid_q, ask_p, ask_q):
    """e(t) for t = 1 given two rows (t-1, t) of one level."""
    return ofi_level(bid_p, bid_q, ask_p, ask_q)[1]


# (a) event e_i on hand-built cases

def test_bid_price_up_adds_new_bid_volume():
    assert e1([100.0, 100.01], [5.0, 3.0], [101.0, 101.0], [4.0, 4.0]) == pytest.approx(3.0)


def test_bid_price_unchanged_volume_change():
    assert e1([100.0, 100.0], [5.0, 8.0], [101.0, 101.0], [4.0, 4.0]) == pytest.approx(3.0)
    assert e1([100.0, 100.0], [5.0, 2.0], [101.0, 101.0], [4.0, 4.0]) == pytest.approx(-3.0)


def test_bid_price_down_removes_old_bid_volume():
    assert e1([100.0, 99.99], [5.0, 3.0], [101.0, 101.0], [4.0, 4.0]) == pytest.approx(-5.0)


def test_ask_price_down_is_selling_pressure():
    # new, lower ask appears with volume 3: -Qa(t)
    assert e1([100.0, 100.0], [5.0, 5.0], [101.0, 100.99], [4.0, 3.0]) == pytest.approx(-3.0)


def test_ask_price_unchanged_volume_change():
    # ask volume grows 4 -> 9: -(Qa(t) - Qa(t-1))
    assert e1([100.0, 100.0], [5.0, 5.0], [101.0, 101.0], [4.0, 9.0]) == pytest.approx(-5.0)
    assert e1([100.0, 100.0], [5.0, 5.0], [101.0, 101.0], [4.0, 1.0]) == pytest.approx(3.0)


def test_ask_price_up_removes_old_ask_volume():
    # best ask moves away: +Qa(t-1)
    assert e1([100.0, 100.0], [5.0, 5.0], [101.0, 101.01], [4.0, 3.0]) == pytest.approx(4.0)


def test_both_sides_combine_and_row0_is_nan():
    out = ofi_level([100.0, 100.01], [5.0, 3.0], [101.0, 100.99], [4.0, 6.0])
    assert np.isnan(out[0])
    assert out[1] == pytest.approx(3.0 - 6.0)


# helper: one-level book arrays [N, L] with equal prices / constant volumes unless overridden

def book(n, bid_q1=None, ask_q1=None, levels=OFI_LEVELS):
    bp = np.tile(100.0 - 0.01 * np.arange(levels), (n, 1))
    ap = np.tile(100.5 + 0.01 * np.arange(levels), (n, 1))
    bq = np.full((n, levels), 2.0)
    aq = np.full((n, levels), 2.0)
    if bid_q1 is not None:
        bq[:, 0] = bid_q1
    if ask_q1 is not None:
        aq[:, 0] = ask_q1
    return bp, bq, ap, aq


# (b) normalisation and clipping

def test_normalisation_by_previous_depth():
    # level-1 bid volume 2 -> 5 at t=1 (price unchanged): e_1 = 3, depth(t-1) = 2 + 2 = 4
    bp, bq, ap, aq = book(3, bid_q1=[2.0, 5.0, 5.0])
    f, info = ofi_features(bp, bq, ap, aq, np.zeros(3, dtype=int))
    assert f[1, 0] == pytest.approx(3.0 / 4.0)
    assert f[2, 0] == pytest.approx(0.0)
    assert f[:, 1].tolist()[1:] == [0.0, 0.0]            # deeper levels unchanged
    assert info["zero_denominator"] == {"ofi_l1": 0, "ofi_l2_5": 0}


def test_deeper_levels_sum_over_levels_2_to_5():
    bp, bq, ap, aq = book(2)
    bq[1, 1] = 4.0          # level 2 bid volume 2 -> 4: e_2 = +2
    aq[1, 4] = 0.5          # level 5 ask volume 2 -> 0.5: e_5 = +1.5
    f, _ = ofi_features(bp, bq, ap, aq, np.zeros(2, dtype=int))
    depth_prev_2_5 = 4 * (2.0 + 2.0)
    assert f[1, 1] == pytest.approx((2.0 + 1.5) / depth_prev_2_5)
    assert f[1, 0] == pytest.approx(0.0)


def test_clipping_and_raw_values_kept_in_info():
    bp, bq, ap, aq = book(3, bid_q1=[0.1, 100.0, 100.0], ask_q1=[0.1, 0.1, 0.1])
    f, info = ofi_features(bp, bq, ap, aq, np.zeros(3, dtype=int))
    raw = (100.0 - 0.1) / 0.2
    assert info["raw"][1, 0] == pytest.approx(raw)
    assert raw > OFI_CLIP
    assert f[1, 0] == OFI_CLIP
    assert np.nanmax(np.abs(f)) <= OFI_CLIP


def test_zero_denominator_gives_zero_and_is_counted():
    bp, bq, ap, aq = book(4)
    bq[1, 0] = 0.0
    aq[1, 0] = 0.0          # depth of level 1 at t=1 is zero -> row 2 has a zero denominator
    bq[2, 0] = 1.0
    f, info = ofi_features(bp, bq, ap, aq, np.zeros(4, dtype=int))
    assert f[2, 0] == 0.0
    assert info["zero_denominator"]["ofi_l1"] == 1
    assert np.isfinite(f[1:]).all()


# (c) segment starts and the 10-row sum

def test_segment_start_is_nan_in_all_columns():
    seg = np.array([0, 0, 0, 1, 1, 2])
    assert segment_start_mask(seg).tolist() == [True, False, False, True, False, True]
    bp, bq, ap, aq = book(6, bid_q1=[1, 2, 3, 4, 5, 6])
    f, _ = ofi_features(bp, bq, ap, aq, seg)
    assert np.isnan(f[[0, 3, 5]]).all()
    assert np.isfinite(f[[1, 2, 4]]).all()


def test_sum10_never_crosses_segment_boundary_and_is_a_past_window():
    n = 30
    seg = np.r_[np.zeros(12, dtype=int), np.ones(18, dtype=int)]
    rng = np.random.default_rng(1)
    bp, bq, ap, aq = book(n, bid_q1=rng.uniform(1, 4, n), ask_q1=rng.uniform(1, 4, n))
    f, _ = ofi_features(bp, bq, ap, aq, seg)
    l1 = f[:, 0]
    for t in range(n):
        if t in (0, 12):
            assert np.isnan(f[t, 2])
            continue
        start = 0 if t < 12 else 12
        lo = max(t - 9, start)
        assert f[t, 2] == pytest.approx(np.nansum(np.clip(l1[lo:t + 1], -OFI_CLIP, OFI_CLIP)))
    # a row right after the boundary sees only its own segment: row 13 = l1[13] (row 12 is the NaN start)
    assert f[13, 2] == pytest.approx(l1[13])
    # later rows never include rows of the earlier segment: row 21 covers 12..21 only
    assert f[21, 2] == pytest.approx(np.nansum(l1[12:22]))
    # perturbing the first segment changes nothing in the second
    bq2 = bq.copy()
    bq2[:12, 0] += 50.0
    f2, _ = ofi_features(bp, bq2, ap, aq, seg)
    assert np.allclose(f2[13:, 2], f[13:, 2])


def test_feature_column_order():
    assert OFI_BASE_COLUMNS == ["ofi_l1", "ofi_l2_5", "ofi_l1_sum10"]
    assert OFI_INT_COLUMNS == ["ofi_int", "ofi_int_sum10"]
    assert OFI_FEATURE_COLUMNS == OFI_BASE_COLUMNS + OFI_INT_COLUMNS
    bp, bq, ap, aq = book(3)
    f, _ = ofi_features(bp, bq, ap, aq, np.zeros(3, dtype=int))
    assert f.shape == (3, len(OFI_BASE_COLUMNS))


# (d) integrated OFI (first principal component of the per-level OFIs)

def synth_levels(n=400, seed=0, common=True):
    """[N, 5] per-level OFIs: one shared signal (common) or independent noise per level."""
    rng = np.random.default_rng(seed)
    if common:
        return np.tile(rng.normal(size=(n, 1)), (1, OFI_LEVELS))
    return rng.normal(size=(n, OFI_LEVELS))


def test_norm_levels_matches_ofi_l1_and_masks_segment_starts():
    n = 30
    seg = np.r_[np.zeros(12, dtype=int), np.ones(18, dtype=int)]
    rng = np.random.default_rng(3)
    bp, bq, ap, aq = book(n, bid_q1=rng.uniform(1, 4, n), ask_q1=rng.uniform(1, 4, n))
    bq[:, 2] = rng.uniform(1, 4, n)
    nl = ofi_norm_levels(bp, bq, ap, aq, seg)
    f, _ = ofi_features(bp, bq, ap, aq, seg)
    assert nl.shape == (n, OFI_LEVELS)
    assert np.allclose(nl[:, 0], f[:, 0], equal_nan=True)
    assert np.isnan(nl[[0, 12]]).all() and np.isfinite(nl[[1, 13]]).all()


def test_pca_fit_uses_training_rows_only():
    x = synth_levels(common=False)
    x[:, 0] *= 3.0                                      # level 1 dominates the variance
    mask = np.zeros(len(x), dtype=bool)
    mask[:250] = True
    w1, s1 = fit_ofi_pca(x, mask)
    x2 = x.copy()
    x2[250:] = np.random.default_rng(9).normal(size=(150, OFI_LEVELS)) * 50.0   # change val/test rows
    x2[250:, 4] += 1e3
    w2, s2 = fit_ofi_pca(x2, mask)
    assert np.array_equal(w1, w2) and s1 == s2


def test_pca_ignores_nan_rows_inside_training_mask():
    x = synth_levels(common=False)
    mask = np.ones(len(x), dtype=bool)
    x_nan = x.copy()
    x_nan[0] = np.nan                                   # a segment start
    w_a, _ = fit_ofi_pca(x_nan, mask)
    w_b, _ = fit_ofi_pca(x[1:], mask[1:])
    assert np.allclose(w_a, w_b)


def test_pca_identical_levels_give_equal_weights_and_full_variance():
    x = synth_levels(common=True)
    w, share = fit_ofi_pca(x, np.ones(len(x), dtype=bool))
    assert np.allclose(w, 1.0 / OFI_LEVELS, atol=1e-8)
    assert share == pytest.approx(1.0, abs=1e-8)


def test_pca_sign_convention_and_l1_norm():
    rng = np.random.default_rng(5)
    base = rng.normal(size=(500, 1))
    x = np.hstack([base * c for c in (1.0, 0.8, 0.6, 0.4, 0.2)]) + rng.normal(scale=0.05, size=(500, 5))
    mask = np.ones(500, dtype=bool)
    w, share = fit_ofi_pca(x, mask)
    assert w.sum() > 0 and np.abs(w).sum() == pytest.approx(1.0)
    assert share > 0.9
    w_neg, _ = fit_ofi_pca(-x, mask)                    # flipping the data flips the raw eigenvector
    assert np.allclose(w, w_neg) and w_neg.sum() > 0


def test_integrated_ofi_is_weighted_sum_and_sum10_stays_in_segment():
    n = 30
    seg = np.r_[np.zeros(12, dtype=int), np.ones(18, dtype=int)]
    rng = np.random.default_rng(1)
    x = rng.normal(size=(n, OFI_LEVELS))
    x[[0, 12]] = np.nan
    w = np.array([0.4, 0.3, 0.15, 0.1, 0.05])
    out = integrated_ofi(x, w, seg)
    assert out.shape == (n, len(OFI_INT_COLUMNS))
    assert np.isnan(out[[0, 12]]).all()
    ok = np.setdiff1d(np.arange(n), [0, 12])
    assert np.allclose(out[ok, 0], x[ok] @ w)
    for t in ok:
        start = 0 if t < 12 else 12
        lo = max(t - 9, start)
        assert out[t, 1] == pytest.approx(np.clip(np.nansum(out[lo:t + 1, 0]), -OFI_CLIP, OFI_CLIP))
    assert out[21, 1] == pytest.approx(np.nansum(out[12:22, 0]))      # row 21 covers 12..21 only
    # perturbing the first segment changes nothing in the second; later rows are not read (past window)
    x2 = x.copy()
    x2[:12] += 50.0
    x2[22:] += 50.0
    out2 = integrated_ofi(x2, w, seg)
    assert np.allclose(out2[13:22], out[13:22])


def test_integrated_ofi_sum10_is_clipped():
    n = 20
    x = np.full((n, OFI_LEVELS), OFI_CLIP)
    x[0] = np.nan
    out = integrated_ofi(x, np.full(OFI_LEVELS, 1.0 / OFI_LEVELS), np.zeros(n, dtype=int))
    assert out[1, 0] == pytest.approx(OFI_CLIP)
    assert out[5, 1] == OFI_CLIP and np.nanmax(out[:, 1]) == OFI_CLIP
