"""
Lookahead audit for the ORIGINAL pipeline (GitHub commit fe37b80).

Uses the original exported arrays and checkpoint (kept locally in
data/original_fe37b80/ and models/original_fe37b80/), and the original feature
and label tables (backed up in Postgres as lob_features_fe37b80 and
lob_labels_fe37b80 before they were recomputed). It runs the backtest twice on
the same signals:

  1. "original": prices taken as all_prices[int(0.85 * N):] exactly as the old
     backtest.py did. With N = 588,017 those prices sit 15 rows BEFORE the
     model's decision row, so "enter at i + 1" entered 14 rows in the past.
  2. "aligned":  price index k is the decision row of test sequence k, and the
     trade enters on the row after it.

It also reports test-set accuracy next to two baselines, so the only thing that
changes between rows of the output is the thing being audited.

Usage:
    python audit/lookahead_audit.py \
        --checkpoint models/original_fe37b80/best_model.pt \
        --data-dir data/original_fe37b80
"""

import argparse
import json
import os
import sys

import numpy as np
import psycopg2
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DB_CONFIG, SYMBOL  # noqa: E402
from model import LOBTransformer  # noqa: E402

SEQ_LEN = 100
TEST_START_FRAC = 0.85
FEE_RATE = 0.001
THRESHOLD = 0.00005


def load_rows():
    """Same row set and order the original export and backtest used."""
    conn = psycopg2.connect(**DB_CONFIG)
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT f.mid_price, l.past_avg_mid, l.label
            FROM lob_features_fe37b80 f
            JOIN lob_labels_fe37b80 l ON l.snapshot_id = f.snapshot_id
            WHERE f.symbol = %s
              AND l.label IS NOT NULL
              AND f.mid_return IS NOT NULL
            ORDER BY f.exchange_ts
            """,
            (SYMBOL,),
        )
        rows = cur.fetchall()
    conn.close()
    mid = np.array([float(r[0]) for r in rows], dtype=np.float64)
    past_avg = np.array([float(r[1]) for r in rows], dtype=np.float64)
    label = np.array([int(r[2]) for r in rows], dtype=np.int64) + 1  # -1/0/1 -> 0/1/2
    return mid, past_avg, label


def predict(checkpoint, X, device):
    model = LOBTransformer().to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 1024):
            xb = torch.from_numpy(np.array(X[i : i + 1024])).to(device)
            out.append(torch.softmax(model(xb), dim=1).cpu().numpy())
    return np.concatenate(out)


def signals_from_probs(probs, conf):
    pred = probs.argmax(1)
    ok = probs.max(1) >= conf
    s = np.zeros(len(probs), dtype=np.int64)
    s[ok & (pred == 2)] = 1
    s[ok & (pred == 0)] = -1
    return s


def backtest(signals, prices, max_hold, entry_offset):
    """Original engine; entry_offset=1 means 'enter one index after the signal'."""
    n = len(signals)
    gross, holds = [], []
    i = 0
    while i < n - max_hold - 2:
        if signals[i] != 0:
            d = signals[i]
            entry = prices[i + entry_offset]
            exit_idx = None
            for j in range(i + 1, min(i + 1 + max_hold, n - 2)):
                if signals[j] == -d:
                    exit_idx = j
                    break
            if exit_idx is None:
                exit_idx = min(i + max_hold, n - 2)
            exit_p = prices[exit_idx + entry_offset]
            gross.append(d * (exit_p - entry) / entry)
            holds.append(exit_idx - i)
            i = exit_idx
        else:
            i += 1
    g = np.array(gross)
    if len(g) == 0:
        return {"n_trades": 0}
    return {
        "n_trades": int(len(g)),
        "gross_win_rate": float((g > 0).mean()),
        "gross_avg_bp": float(g.mean() * 1e4),
        "net_avg_bp": float((g - 2 * FEE_RATE).mean() * 1e4),
        "t_stat_naive": float(g.mean() / (g.std(ddof=1) / np.sqrt(len(g)))) if len(g) > 1 else None,
        "avg_hold_rows": float(np.mean(holds)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="best_model.pt")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="audit/lookahead_audit.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_test = np.load(os.path.join(args.data_dir, "X_test.npy"), mmap_mode="r")
    y_test = np.load(os.path.join(args.data_dir, "y_test.npy"))
    mid, past_avg, label = load_rows()
    N = len(mid)
    n_seq = N - SEQ_LEN + 1
    test_seq0 = int(n_seq * TEST_START_FRAC)
    assert n_seq - test_seq0 == len(X_test), "DB rows changed since the original export"

    decision_rows = test_seq0 + np.arange(len(X_test)) + SEQ_LEN - 1
    assert np.array_equal(label[decision_rows], y_test), "label/row alignment check failed"

    orig_start = int(N * TEST_START_FRAC)
    offset = orig_start - decision_rows[0]
    print(f"N rows={N:,}  test sequences={len(X_test):,}")
    print(f"Original price index 0 = row {orig_start:,}; decision row of sequence 0 = {decision_rows[0]:,}")
    print(f"=> original prices are {offset:+d} rows relative to the decision row")

    probs = predict(args.checkpoint, X_test, device)
    pred = probs.argmax(1)

    # accuracy + baselines on TEST
    majority = np.bincount(y_test).argmax()
    rule = np.where(
        (mid[decision_rows] - past_avg[decision_rows]) / past_avg[decision_rows] > THRESHOLD, 2,
        np.where((mid[decision_rows] - past_avg[decision_rows]) / past_avg[decision_rows] < -THRESHOLD, 0, 1),
    )
    acc = {
        "model": float((pred == y_test).mean()),
        "majority_class": float((y_test == majority).mean()),
        "rule_sign_mid_minus_past_avg": float((rule == y_test).mean()),
    }
    print("\nTest accuracy:", json.dumps(acc, indent=2))

    prices_orig = mid[orig_start:].astype(np.float32).astype(np.float64)  # old code used float32
    prices_aligned = mid[decision_rows[0] :]  # index k == decision row of sequence k

    results = {"offset_rows": int(offset), "test_accuracy": acc, "backtests": []}
    for conf in (0.8,):
        sig = signals_from_probs(probs, conf)
        for hold in (400, 50):
            for name, prices in (("original", prices_orig), ("aligned", prices_aligned)):
                r = backtest(sig, prices, hold, entry_offset=1)
                r.update({"prices": name, "confidence": conf, "max_hold": hold})
                results["backtests"].append(r)
                print(r)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
