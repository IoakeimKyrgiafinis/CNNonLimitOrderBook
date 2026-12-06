"""
Pulls ALL lob_features rows (LEFT JOIN lob_labels) from Postgres, builds
sliding-window sequences of length SEQ_LEN and saves them split by TIME.

Row index r = position in the exchange_ts-ordered array (0..N-1). A window
ending at row e covers rows s..e with s = e - SEQ_LEN + 1. It is valid iff
    - s >= 0
    - all rows s..e share one segment_id (never crosses a stream outage)
    - no row s..e has NULL mid_return (first row of a segment)
    - both labels at e are non-NULL

Splits are cut by ROW position: c1 = int(N * TRAIN_FRAC),
c2 = int(N * (TRAIN_FRAC + VAL_FRAC)).
    train: e + K_WINDOW < c1           (purge: label future window stays in train)
    val  : s >= c1 and e + K_WINDOW < c2   (embargo after c1, purge before c2)
    test : s >= c2                     (embargo after c2)

Output files (in DATA_DIR):
    rows.npz               snapshot_id, mid_price, past_avg_mid (NaN if NULL),
                           segment_id (-1 if NULL), bid_price_1, ask_price_1
                           (float64), one entry per row
    scaler.json            per-feature mean / std fitted on the rows covered by
                           TRAIN windows only (see fit_scaler)
    X_{split}.npy          float32 [n, SEQ_LEN, NUM_FEATURES], standardised with
                           the train-only scaler: (x - mean) / std
    y_{split}_{mode}.npy   int64 in {0,1,2} = {DOWN, FLAT, UP}, per LABEL_MODES
    end_row_{split}.npy    int64 [n], row index of each sequence's last row
    manifest.json          counts, drops, class balance, time spans, scaler, config
"""

import hashlib
import json
import os
from datetime import datetime, timezone

import numpy as np
import psycopg2
from numpy.lib.stride_tricks import sliding_window_view

from config import (
    DB_CONFIG, SYMBOL, SEQ_LEN, K_WINDOW, LABEL_THRESHOLD, GAP_UPDATE_IDS,
    LABEL_MODES, TRAIN_FRAC, VAL_FRAC, FEATURE_COLUMNS, NUM_FEATURES, DATA_DIR,
)

SPLITS = ("train", "val", "test")
CHUNK = 20_000


# Pure functions (no DB)

def cut_points(n_rows: int, train_frac: float = TRAIN_FRAC, val_frac: float = VAL_FRAC):
    c1 = int(n_rows * train_frac)
    c2 = int(n_rows * (train_frac + val_frac))
    return c1, c2


def window_ok_mask(segment_id, mid_return_isnull, seq_len: int = SEQ_LEN) -> np.ndarray:
    """
    bool [N]: True where the window of seq_len rows ending at that row exists,
    lies inside one segment and contains no NULL mid_return.
    """
    segment_id = np.asarray(segment_id)
    isnull = np.asarray(mid_return_isnull, dtype=bool)
    n = len(segment_id)
    ok = np.zeros(n, dtype=bool)
    if n < seq_len:
        return ok
    seg_win = sliding_window_view(segment_id, seq_len)             # [n-L+1, L]
    same_seg = seg_win.min(axis=1) == seg_win.max(axis=1)
    csum = np.concatenate([[0], np.cumsum(isnull, dtype=np.int64)])
    n_null = csum[seq_len:] - csum[:-seq_len]                      # nulls in each window
    ok[seq_len - 1:] = same_seg & (n_null == 0)
    return ok


def valid_window_ends(segment_id, mid_return_isnull, label_ok, seq_len: int = SEQ_LEN) -> np.ndarray:
    """Row indices e of every valid window (see module docstring)."""
    ok = window_ok_mask(segment_id, mid_return_isnull, seq_len) & np.asarray(label_ok, dtype=bool)
    return np.flatnonzero(ok).astype(np.int64)


def assign_splits(valid_end_rows, n_rows: int, seq_len: int = SEQ_LEN, k_window: int = K_WINDOW,
                  train_frac: float = TRAIN_FRAC, val_frac: float = VAL_FRAC) -> dict:
    """Split window-end rows into train / val / test with purge and embargo."""
    e = np.asarray(valid_end_rows, dtype=np.int64)
    s = e - seq_len + 1
    c1, c2 = cut_points(n_rows, train_frac, val_frac)
    return {
        "train": e[e + k_window < c1],
        "val": e[(s >= c1) & (e + k_window < c2)],
        "test": e[s >= c2],
    }


def split_drop_counts(valid_end_rows, n_rows: int, seq_len: int = SEQ_LEN, k_window: int = K_WINDOW,
                      train_frac: float = TRAIN_FRAC, val_frac: float = VAL_FRAC) -> dict:
    """
    Valid windows removed by the split rules, bucketed by the block their end
    row falls in. 'embargo' = window starts before its block; 'purge' = label
    future window reaches the next block. Embargo is counted first.
    """
    e = np.asarray(valid_end_rows, dtype=np.int64)
    s = e - seq_len + 1
    c1, c2 = cut_points(n_rows, train_frac, val_frac)
    in_train, in_val, in_test = e < c1, (e >= c1) & (e < c2), e >= c2
    val_embargo = in_val & (s < c1)
    test_embargo = in_test & (s < c2)
    return {
        "purge_train": int((in_train & (e + k_window >= c1)).sum()),
        "embargo_val": int(val_embargo.sum()),
        "purge_val": int((in_val & ~val_embargo & (e + k_window >= c2)).sum()),
        "embargo_test": int(test_embargo.sum()),
    }


STD_FLOOR = 1e-12


def train_window_rows(train_end_rows, seq_len: int, n_rows: int) -> np.ndarray:
    """bool [n_rows]: True for every row s..e of some training window (s = e - seq_len + 1)."""
    e = np.asarray(train_end_rows, dtype=np.int64)
    diff = np.zeros(n_rows + 1, dtype=np.int64)
    np.add.at(diff, e - seq_len + 1, 1)
    np.add.at(diff, e + 1, -1)
    return np.cumsum(diff[:-1]) > 0


def fit_scaler(feature_matrix, train_end_rows, seq_len: int = SEQ_LEN) -> dict:
    """
    Per-feature mean and std (float64, population std, floored at STD_FLOOR) over the
    rows covered by training windows only: the union of rows s..e, s = e - seq_len + 1,
    over all training end rows e. Rows outside (val, test, purged/embargoed) never
    contribute, so nothing from the future leaks into the statistics.

    feature_matrix : [N, F] row-level features (NaN allowed outside training windows)
    Returns {"mean": [F], "std": [F], "n_rows_used": int, "row_range_used": [first, last]}.
    """
    feats = np.asarray(feature_matrix, dtype=np.float64)
    mask = train_window_rows(train_end_rows, seq_len, len(feats))
    if not mask.any():
        raise ValueError("no training windows: cannot fit scaler")
    used = feats[mask]
    if not np.isfinite(used).all():
        raise ValueError("non-finite feature values inside training windows")
    rows_idx = np.flatnonzero(mask)
    return {
        "mean": used.mean(axis=0),
        "std": np.maximum(used.std(axis=0), STD_FLOOR),
        "n_rows_used": int(mask.sum()),
        "row_range_used": [int(rows_idx[0]), int(rows_idx[-1])],
    }


def apply_scaler(x, mean, std) -> np.ndarray:
    """(x - mean) / std over the last axis, computed in float64, returned as float32."""
    x = np.asarray(x, dtype=np.float64)
    return ((x - np.asarray(mean, dtype=np.float64)) / np.asarray(std, dtype=np.float64)).astype(np.float32)


def build_sequences(features: np.ndarray, end_rows: np.ndarray, seq_len: int = SEQ_LEN,
                    out: np.ndarray = None) -> np.ndarray:
    """features [N, F] float32 -> [n, seq_len, F]; chunked to bound memory."""
    n_feat = features.shape[1]
    if out is None:
        out = np.empty((len(end_rows), seq_len, n_feat), dtype=np.float32)
    win = sliding_window_view(features, seq_len, axis=0)           # [N-L+1, F, L] view
    starts = end_rows - seq_len + 1
    for i in range(0, len(end_rows), CHUNK):
        out[i:i + CHUNK] = win[starts[i:i + CHUNK]].transpose(0, 2, 1)
    return out


# DB

def fetch_rows():
    cols = ", ".join(f"f.{c}::float8" for c in FEATURE_COLUMNS)
    label_cols = ", ".join(f"l.{c}::float8" for c in LABEL_MODES.values())
    sql = f"""
        SELECT
            f.snapshot_id,
            f.mid_price::float8,
            {cols},
            {label_cols},
            l.segment_id::float8,
            l.past_avg_mid::float8,
            EXTRACT(EPOCH FROM s.received_at)::float8,
            s.bid_price_1::float8,
            s.ask_price_1::float8
        FROM lob_features f
        LEFT JOIN lob_labels l
               ON l.snapshot_id = f.snapshot_id
        JOIN lob_snapshots s
               ON s.id = f.snapshot_id
        WHERE f.symbol = %s
        ORDER BY f.exchange_ts, f.snapshot_id
    """
    conn = psycopg2.connect(**DB_CONFIG)
    with conn.cursor() as cur:
        cur.execute(sql, (SYMBOL,))
        rows = cur.fetchall()
    conn.close()
    return np.array(rows, dtype=np.float64)   # None -> NaN


# Main

def iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def main():
    print(f"Fetching rows for {SYMBOL}...")
    data = fetch_rows()
    n = len(data)
    n_lab = len(LABEL_MODES)

    snapshot_id = data[:, 0].astype(np.int64)
    mid_price = data[:, 1].astype(np.float64)
    feats64 = data[:, 2:2 + NUM_FEATURES]
    label_cols = data[:, 2 + NUM_FEATURES:2 + NUM_FEATURES + n_lab]
    seg_raw = data[:, 2 + NUM_FEATURES + n_lab]
    past_avg_mid = data[:, 3 + NUM_FEATURES + n_lab].astype(np.float64)
    received = data[:, 4 + NUM_FEATURES + n_lab]
    bid_price_1 = data[:, 5 + NUM_FEATURES + n_lab].astype(np.float64)
    ask_price_1 = data[:, 6 + NUM_FEATURES + n_lab].astype(np.float64)

    segment_id = np.where(np.isnan(seg_raw), -1, seg_raw).astype(np.int64)
    mid_return_isnull = np.isnan(feats64[:, FEATURE_COLUMNS.index("mid_return")])
    label_ok = ~np.isnan(label_cols).any(axis=1)
    labels = {mode: label_cols[:, j] for j, mode in enumerate(LABEL_MODES)}

    # window validity and drop accounting
    struct_ok = window_ok_mask(segment_id, mid_return_isnull, SEQ_LEN)
    valid_ends = valid_window_ends(segment_id, mid_return_isnull, label_ok, SEQ_LEN)
    n_windows_possible = max(n - SEQ_LEN + 1, 0)
    n_struct_ok = int(struct_ok.sum())
    n_valid = len(valid_ends)

    splits = assign_splits(valid_ends, n)
    drops = split_drop_counts(valid_ends, n)
    c1, c2 = cut_points(n)

    # standardise with statistics from the rows inside training windows only
    scaler = fit_scaler(feats64, splits["train"], SEQ_LEN)
    features = apply_scaler(feats64, scaler["mean"], scaler["std"])   # float32 [N, F]

    os.makedirs(DATA_DIR, exist_ok=True)
    scaler_path = os.path.join(DATA_DIR, "scaler.json")
    with open(scaler_path, "w") as f:
        json.dump({
            "feature_names": FEATURE_COLUMNS,
            "mean": scaler["mean"].tolist(),
            "std": scaler["std"].tolist(),
            "n_rows_used": scaler["n_rows_used"],
            "row_range_used": scaler["row_range_used"],
        }, f, indent=2)
    with open(scaler_path, "rb") as f:
        scaler_sha256 = hashlib.sha256(f.read()).hexdigest()

    np.savez(os.path.join(DATA_DIR, "rows.npz"), snapshot_id=snapshot_id, mid_price=mid_price,
             past_avg_mid=past_avg_mid, segment_id=segment_id,
             bid_price_1=bid_price_1, ask_price_1=ask_price_1)

    manifest_splits = {}
    for name in SPLITS:
        e = splits[name]
        X = build_sequences(features, e, SEQ_LEN)
        np.save(os.path.join(DATA_DIR, f"X_{name}.npy"), X)
        np.save(os.path.join(DATA_DIR, f"end_row_{name}.npy"), e)
        balance = {}
        for mode in LABEL_MODES:
            y = (labels[mode][e] + 1).astype(np.int64)
            np.save(os.path.join(DATA_DIR, f"y_{name}_{mode}.npy"), y)
            counts = np.bincount(y, minlength=3)
            balance[mode] = {
                "counts": {"DOWN": int(counts[0]), "FLAT": int(counts[1]), "UP": int(counts[2])},
                "pct": {k: round(100.0 * v / max(len(y), 1), 2)
                        for k, v in zip(("DOWN", "FLAT", "UP"), counts)},
            }
        del X

        first_row, last_row = int(e.min() - SEQ_LEN + 1), int(e.max())
        rec = received[first_row:last_row + 1]
        seg = segment_id[first_row:last_row + 1]
        same_seg = seg[1:] == seg[:-1]
        active_s = float(np.diff(rec)[same_seg].sum())
        manifest_splits[name] = {
            "n_sequences": int(len(e)),
            "row_range": [first_row, last_row],
            "snapshot_id_range": [int(snapshot_id[first_row]), int(snapshot_id[last_row])],
            "received_at_min": iso(float(rec.min())),
            "received_at_max": iso(float(rec.max())),
            "hours_spanned": round((float(rec.max()) - float(rec.min())) / 3600.0, 2),
            "hours_active_within_segments": round(active_s / 3600.0, 2),
            "class_balance": balance,
        }

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "symbol": SYMBOL,
        "n_rows": n,
        "c1": c1,
        "c2": c2,
        "n_segments": int(len(np.unique(segment_id[segment_id >= 0]))),
        "sequences": {name: manifest_splits[name]["n_sequences"] for name in SPLITS},
        "dropped": {
            "windows_possible": n_windows_possible,
            "no_full_history_s_lt_0": n - n_windows_possible,
            "cross_segment_or_null_mid_return": n_windows_possible - n_struct_ok,
            "null_label_at_end_row": n_struct_ok - n_valid,
            "valid_windows": n_valid,
            "purge_train": drops["purge_train"],
            "embargo_val": drops["embargo_val"],
            "purge_val": drops["purge_val"],
            "embargo_test": drops["embargo_test"],
        },
        "scaler": {
            "file": "scaler.json",
            "sha256": scaler_sha256,
            "fit_on": "rows covered by train windows only",
            "feature_names": FEATURE_COLUMNS,
            "mean": scaler["mean"].tolist(),
            "std": scaler["std"].tolist(),
            "n_rows_used": scaler["n_rows_used"],
            "row_range_used": scaler["row_range_used"],
        },
        "splits": manifest_splits,
        "config": {
            "SEQ_LEN": SEQ_LEN, "K_WINDOW": K_WINDOW, "LABEL_THRESHOLD": LABEL_THRESHOLD,
            "GAP_UPDATE_IDS": GAP_UPDATE_IDS, "LABEL_MODES": LABEL_MODES,
            "TRAIN_FRAC": TRAIN_FRAC, "VAL_FRAC": VAL_FRAC,
            "FEATURE_COLUMNS": FEATURE_COLUMNS,
        },
    }
    with open(os.path.join(DATA_DIR, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"N={n:,} segments={manifest['n_segments']} c1={c1:,} c2={c2:,} "
          f"valid={n_valid:,} train/val/test="
          f"{len(splits['train']):,}/{len(splits['val']):,}/{len(splits['test']):,}")


if __name__ == "__main__":
    main()
