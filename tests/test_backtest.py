"""
Synthetic tests of the backtest engine (no database, no model, no torch).
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import backtest as B
from config import MIN_TRADES_FOR_SELECTION


def make_path(n, seed=0):
    rng = np.random.default_rng(seed)
    return 100.0 * np.exp(np.cumsum(rng.normal(0, 1e-4, n)))


def one_segment(n):
    return np.zeros(n, dtype=np.int64)


def sig_at(n_seq, end_row, spec):
    """signals array aligned to end_row; spec = {decision_row: +1/-1}."""
    s = np.zeros(len(end_row), dtype=np.int64)
    pos = {int(d): i for i, d in enumerate(end_row)}
    for d, v in spec.items():
        s[pos[d]] = v
    return s


def test_entry_and_exit_strictly_after_decision_random():
    rng = np.random.default_rng(1)
    n = 3000
    mid = make_path(n)
    seg = np.repeat(np.arange(4), n // 4)
    # sparse, increasing decision rows (gaps like outages)
    end_row = np.sort(rng.choice(np.arange(100, n - 1), size=1200, replace=False))
    signals = rng.choice([-1, 0, 0, 1], size=len(end_row))
    for hold in (10, 50, 400):
        r = B.run_engine(signals, end_row, mid, seg, hold)
        assert len(r["entry_row"]) > 0
        assert np.all(r["entry_row"] > r["decision_row"])
        assert np.all(r["exit_row"] > r["entry_row"])
        assert np.all(r["exit_row"] <= n - 1)


@pytest.mark.parametrize("jump_row_offset", [0, 1])
def test_price_jump_at_decision_row_gives_zero_gross(jump_row_offset):
    # mid = 100 before the jump row, 110 from it on. A trade decided at d=50 enters at row 51,
    # after the jump, so it earns nothing. Entering at d or d-1 would have captured the jump.
    n, d = 120, 50
    mid = np.full(n, 100.0)
    mid[d + jump_row_offset:] = 110.0
    end_row = np.arange(40, 100)
    r = B.run_engine(sig_at(len(end_row), end_row, {d: 1}), end_row, mid, one_segment(n), hold=10)
    assert len(r["entry_row"]) == 1
    assert r["entry_row"][0] == d + 1
    assert r["gross_return"][0] == 0.0


def test_jump_after_entry_is_captured():
    n, d = 120, 50
    mid = np.full(n, 100.0)
    mid[d + 3:] = 110.0
    end_row = np.arange(40, 100)
    r = B.run_engine(sig_at(len(end_row), end_row, {d: 1}), end_row, mid, one_segment(n), hold=10)
    assert r["gross_return"][0] == pytest.approx(0.10)
    r = B.run_engine(sig_at(len(end_row), end_row, {d: -1}), end_row, mid, one_segment(n), hold=10)
    assert r["gross_return"][0] == pytest.approx(-0.10)


def test_no_trade_crosses_segment_boundary():
    n = 100
    mid = make_path(n)
    seg = np.repeat([0, 1], 50)            # rows 0..49, 50..99
    end_row = np.arange(10, 99)

    # forced exit would be 46 + 1 + 30 = 77 -> cut to the last row of segment 0
    r = B.run_engine(sig_at(len(end_row), end_row, {46: 1}), end_row, mid, seg, hold=30)
    assert r["entry_row"].tolist() == [47] and r["exit_row"].tolist() == [49]
    assert r["exit_reason"].tolist() == [B.EXIT_CUT]

    # decision on the last row of a segment: entry would be in the next segment -> skipped
    r = B.run_engine(sig_at(len(end_row), end_row, {49: 1}), end_row, mid, seg, hold=30)
    assert len(r["entry_row"]) == 0 and r["skipped_boundary"] == 1

    # decision one row before the end: cut exit == entry row -> skipped, no room
    r = B.run_engine(sig_at(len(end_row), end_row, {48: 1}), end_row, mid, seg, hold=30)
    assert len(r["entry_row"]) == 0 and r["skipped_no_room"] == 1

    # an opposite signal in the NEXT segment must not close the trade
    r = B.run_engine(sig_at(len(end_row), end_row, {40: 1, 55: -1}), end_row, mid, seg, hold=30)
    assert r["exit_row"][0] == 49 and r["exit_reason"][0] == B.EXIT_CUT

    # random check: decision, entry and exit always in one segment
    rng = np.random.default_rng(3)
    n = 2000
    mid = make_path(n)
    seg = np.repeat(np.arange(20), n // 20)
    end_row = np.arange(0, n - 1)
    signals = rng.choice([-1, 0, 0, 0, 1], size=len(end_row))
    r = B.run_engine(signals, end_row, mid, seg, hold=60)
    assert np.all(seg[r["decision_row"]] == seg[r["entry_row"]])
    assert np.all(seg[r["decision_row"]] == seg[r["exit_row"]])


def test_unknown_segment_and_end_of_data_skipped():
    n = 60
    mid = make_path(n)
    seg = one_segment(n)
    seg[20:30] = -1
    end_row = np.arange(0, n)
    r = B.run_engine(sig_at(len(end_row), end_row, {25: 1, n - 1: 1}), end_row, mid, seg, hold=5)
    assert len(r["entry_row"]) == 0
    assert r["skipped_boundary"] == 2


def test_opposite_signal_exits_at_next_row_after_its_decision():
    n = 200
    mid = make_path(n)
    end_row = np.arange(0, n - 1)
    sig = sig_at(len(end_row), end_row, {10: 1, 15: -1})
    r = B.run_engine(sig, end_row, mid, one_segment(n), hold=50)
    assert r["decision_row"][0] == 10 and r["entry_row"][0] == 11
    assert r["exit_row"][0] == 16
    assert r["exit_reason"][0] == B.EXIT_SIGNAL
    # the opposite signal's own sequence cannot open a trade (d must exceed the exit decision row)
    assert len(r["entry_row"]) == 1

    # opposite signal beyond the hold window does not exit early
    sig = sig_at(len(end_row), end_row, {10: 1, 61: -1})
    r = B.run_engine(sig, end_row, mid, one_segment(n), hold=50)
    assert r["exit_row"][0] == 10 + 1 + 50 and r["exit_reason"][0] == B.EXIT_FORCED

    # opposite signal exactly at d + hold is still inside the window
    sig = sig_at(len(end_row), end_row, {10: 1, 60: -1})
    r = B.run_engine(sig, end_row, mid, one_segment(n), hold=50)
    assert r["exit_row"][0] == 61 and r["exit_reason"][0] == B.EXIT_SIGNAL


def test_forced_exit_at_decision_plus_one_plus_hold():
    n = 200
    mid = make_path(n)
    end_row = np.arange(0, n - 1)
    for hold in (5, 50, 100):
        r = B.run_engine(sig_at(len(end_row), end_row, {20: -1}), end_row, mid, one_segment(n), hold=hold)
        assert r["exit_row"].tolist() == [20 + 1 + hold]
        assert r["exit_reason"].tolist() == [B.EXIT_FORCED]
    # same-direction signals inside the window neither exit nor extend the trade
    r = B.run_engine(sig_at(len(end_row), end_row, {20: 1, 22: 1, 24: 1}), end_row, mid, one_segment(n), hold=10)
    assert r["exit_row"][0] == 31


def test_no_overlapping_trades():
    n = 500
    mid = make_path(n)
    end_row = np.arange(0, n - 1)
    # dense same-direction signals: trades run back to back, each starting at the first d >= exit_row
    r = B.run_engine(np.ones(len(end_row), dtype=np.int64), end_row, mid, one_segment(n), hold=5)
    assert r["decision_row"][:3].tolist() == [0, 6, 12]
    assert np.all(r["entry_row"][1:] > r["exit_row"][:-1])

    rng = np.random.default_rng(7)
    signals = rng.choice([-1, 0, 1], size=len(end_row))
    r = B.run_engine(signals, end_row, mid, one_segment(n), hold=20)
    assert np.all(r["entry_row"][1:] > r["exit_row"][:-1])
    assert np.all(r["decision_row"][1:] > r["exit_row"][:-1] - 1)


def test_non_increasing_end_row_rejected():
    with pytest.raises(ValueError):
        B.run_engine(np.array([1, 1]), np.array([5, 5]), make_path(20), one_segment(20), hold=3)


def test_stats_selection_and_bootstrap():
    rng = np.random.default_rng(0)
    x = rng.normal(2.0, 5.0, 400)
    lo, hi = B.block_bootstrap_ci(x)
    assert lo < x.mean() < hi
    assert B.block_bootstrap_ci(x) == (lo, hi)          # fixed seed -> reproducible

    mid = make_path(300)
    end_row = np.arange(0, 299)
    r = B.run_engine(sig_at(len(end_row), end_row, {10: 1, 40: -1, 80: 1}), end_row, mid, one_segment(300), hold=20)
    s = B.trade_stats(r)
    assert s["n_trades"] == 3
    assert s["break_even_fee_bp_per_side"] == pytest.approx(s["gross_mean_bp"] / 2)
    assert s["net_mean_bp_by_tier"]["zero"] == pytest.approx(s["gross_mean_bp"])

    grid = {0.5: {"n_trades": MIN_TRADES_FOR_SELECTION + 1, "gross_mean_bp": 0.1},
            0.6: {"n_trades": MIN_TRADES_FOR_SELECTION + 1, "gross_mean_bp": 0.4},
            0.9: {"n_trades": 5, "gross_mean_bp": 9.0}}
    assert B.select_threshold(grid) == (0.6, True)
    assert B.select_threshold({0.5: {"n_trades": 1}, 0.6: {"n_trades": 0}}) == (0.5, False)


def test_forward_returns_stay_in_segment():
    mid = np.arange(1.0, 101.0)
    seg = np.repeat([0, 1], 50)
    r, valid = B.forward_returns(mid, seg, np.array([10, 45, 49, 60]), k=10)
    assert valid.tolist() == [True, False, False, True]
    assert r[0] == pytest.approx((mid[20] - mid[10]) / mid[10])


# Fill model

def flat_book(n, mid_px=100.0, spread=0.01):
    mid = np.full(n, mid_px)
    return mid, mid - spread / 2, mid + spread / 2


@pytest.mark.parametrize("direction", [1, -1])
def test_touch_fill_pays_the_spread_on_a_flat_path(direction):
    n, spread = 120, 0.01
    mid, bid, ask = flat_book(n, 100.0, spread)
    end_row = np.arange(40, 100)
    sig = sig_at(len(end_row), end_row, {50: direction})
    touch = B.run_engine(sig, end_row, mid, one_segment(n), hold=10, fill="touch", bid=bid, ask=ask)
    assert len(touch["gross_return"]) == 1
    # long: (bid - ask) / ask ; short: -(ask - bid) / bid ; both are -spread / price
    expected = -spread / (ask[0] if direction == 1 else bid[0])
    assert touch["gross_return"][0] == pytest.approx(expected, rel=1e-12)
    assert touch["gross_return"][0] == pytest.approx(-spread / 100.0, rel=1e-3)
    mid_fill = B.run_engine(sig, end_row, mid, one_segment(n), hold=10, fill="mid")
    assert mid_fill["gross_return"][0] == 0.0
    assert touch["fill"] == "touch" and mid_fill["fill"] == "mid"


def test_touch_fill_uses_entry_and_exit_rows_and_correct_side():
    # bid/ask differ by row so the fills are identifiable
    n = 60
    mid = np.full(n, 100.0)
    bid = 99.0 + np.arange(n) * 0.001
    ask = 101.0 + np.arange(n) * 0.001
    end_row = np.arange(10, 50)
    seg = one_segment(n)
    r = B.run_engine(sig_at(len(end_row), end_row, {20: 1}), end_row, mid, seg, hold=10,
                     fill="touch", bid=bid, ask=ask)
    e, x = int(r["entry_row"][0]), int(r["exit_row"][0])
    assert (e, x) == (21, 31)
    assert r["gross_return"][0] == pytest.approx((bid[x] - ask[e]) / ask[e])
    r = B.run_engine(sig_at(len(end_row), end_row, {20: -1}), end_row, mid, seg, hold=10,
                     fill="touch", bid=bid, ask=ask)
    assert r["gross_return"][0] == pytest.approx(-(ask[x] - bid[e]) / bid[e])


def test_touch_fill_requires_book_and_unknown_fill_rejected():
    n = 30
    mid = np.full(n, 100.0)
    end_row = np.arange(5, 20)
    sig = np.zeros(len(end_row), dtype=np.int64)
    with pytest.raises(ValueError):
        B.run_engine(sig, end_row, mid, one_segment(n), hold=5, fill="touch")
    with pytest.raises(ValueError):
        B.run_engine(sig, end_row, mid, one_segment(n), hold=5, fill="bogus")
    with pytest.raises(ValueError):
        B.run_engine(sig, end_row, mid, one_segment(n), hold=5, fill="touch", bid=mid[:-1], ask=mid)
