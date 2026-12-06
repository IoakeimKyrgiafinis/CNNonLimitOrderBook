"""
Synthetic limit-order-book data in the layout of export_sequences.fetch_rows(), so the whole
export -> train -> evaluate -> sweep -> final pipeline can run without a database.

    python tests/synthetic.py OUT_DIR [N_ROWS]      # writes OUT_DIR/{rows.npz, X_*.npy, y_*.npy, ...}
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import export_sequences as E
from config import DB_FEATURE_COLUMNS, K_WINDOW, LABEL_MODES, OFI_LEVELS


def make_fetch_matrix(n: int = 24_000, breaks=None, seed: int = 0) -> np.ndarray:
    """float64 [n, ...] with the columns fetch_rows() returns (NaN = NULL)."""
    rng = np.random.default_rng(seed)
    breaks = [n // 3, 2 * n // 3] if breaks is None else list(breaks)
    seg = np.zeros(n, dtype=np.int64)
    for b in breaks:
        seg[b:] += 1

    signal = np.zeros(n)                          # AR(1) order imbalance that weakly predicts the next return
    for t in range(1, n):
        signal[t] = 0.95 * signal[t - 1] + 0.3 * rng.normal()
    ret = 2e-5 * rng.normal(size=n) + 2e-5 * np.roll(signal, 1) * 0.3
    price = 70_000.0 * np.exp(np.cumsum(ret))
    bid = np.floor(price * 100) / 100              # one-tick spread
    ask = bid + 0.01
    mid = (bid + ask) / 2

    mid_return = np.full(n, np.nan)
    mid_return[1:] = np.diff(mid) / mid[:-1]
    first = np.r_[True, seg[1:] != seg[:-1]]
    mid_return[first] = np.nan
    spread = ask - bid
    feats = {
        "mid_return": mid_return, "spread": spread, "order_imbalance": np.tanh(signal),
        "microprice": spread / mid / 2 * np.tanh(signal), "depth_imbalance": np.tanh(0.5 * signal + rng.normal(size=n)),
        "relative_spread": spread / mid,
    }
    F = np.column_stack([feats[c] for c in DB_FEATURE_COLUMNS])

    # DB-style labels: smoothed (past/future average of K_WINDOW rows) and from_mid
    K = K_WINDOW
    cs = np.concatenate([[0.0], np.cumsum(mid - mid.mean())])
    t = np.arange(n)
    run_end = E.run_end_per_row(seg)
    run_start = np.r_[0, np.flatnonzero(seg[1:] != seg[:-1]) + 1]
    start_of = run_start[np.searchsorted(run_start, t, side="right") - 1]
    past_ok = t - K + 1 >= start_of
    fut_ok = t + K <= run_end
    past_avg = np.full(n, np.nan)
    idx = np.flatnonzero(past_ok)
    past_avg[idx] = (cs[idx + 1] - cs[idx + 1 - K]) / K + mid.mean()
    fut_avg = np.full(n, np.nan)
    idx = np.flatnonzero(fut_ok)
    fut_avg[idx] = (cs[idx + K + 1] - cs[idx + 1]) / K + mid.mean()
    thr = 5e-5
    sm = (fut_avg - past_avg) / past_avg
    fm = (fut_avg - mid) / mid
    lab = {}
    for name, r in (("smoothed", sm), ("from_mid", fm)):
        y = np.where(r > thr, 1.0, np.where(r < -thr, -1.0, 0.0))
        lab[name] = np.where(np.isnan(r), np.nan, y)
    label_cols = np.column_stack([lab[m] for m in LABEL_MODES])

    received = 1.7e9 + t * 0.1 + seg * 60.0

    # raw book levels 1..OFI_LEVELS (BOOK_COLUMNS order: bid price, bid vol, ask price, ask vol, grouped)
    L = OFI_LEVELS
    ticks = np.arange(L)
    bid_p = bid[:, None] - 0.01 * ticks
    ask_p = ask[:, None] + 0.01 * ticks
    bid_q = rng.exponential(1.0, size=(n, L)) + 0.01
    ask_q = rng.exponential(1.0, size=(n, L)) + 0.01
    return np.column_stack([np.arange(n, dtype=np.float64), mid, F, label_cols, seg.astype(np.float64),
                            past_avg, received, bid, ask, bid_p, bid_q, ask_p, ask_q])


def build(out_dir: str, n: int = 24_000, seed: int = 0) -> dict:
    """Run the real export pipeline on synthetic data; returns the manifest."""
    return E.build_and_save(make_fetch_matrix(n, seed=seed), out_dir, verbose=False)


if __name__ == "__main__":
    out = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 24_000
    m = build(out, n)
    print("sequences:", m["sequences"])
    for lab, b in m["splits"]["train"]["class_balance"].items():
        print(lab, b["pct"])
