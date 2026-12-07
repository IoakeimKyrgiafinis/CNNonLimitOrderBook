"""
Pulls ALL lob_features rows (LEFT JOIN lob_labels) from Postgres, builds
sliding-window sequences of length SEQ_LEN and saves them split by TIME.

Row index r = position in the exchange_ts-ordered array (0..N-1). A window
ending at row e covers rows s..e with s = e - SEQ_LEN + 1. It is valid iff
    - s >= 0
    - all rows s..e share one segment_id (never crosses a stream outage)
    - no row s..e has NULL mid_return (first row of a segment)
    - both DB labels (LABEL_MODES) at e are non-NULL
    - every horizon label (config.HORIZON_LABELS) at e is valid, i.e. rows e .. e+1+H all
      lie in e's segment (one X per split: a sequence is kept iff ALL labels are valid)

Splits are cut by ROW position: c1 = int(N * TRAIN_FRAC),
c2 = int(N * (TRAIN_FRAC + VAL_FRAC)).
    train: e + PURGE_ROWS < c1         (purge: label future window stays in train)
    val  : s >= c1 and e + PURGE_ROWS < c2   (embargo after c1, purge before c2)
    test : s >= c2                     (embargo after c2)
PURGE_ROWS = max(HORIZONS) + 1 (config), so even the longest label's window stays in its block.

Features: DB_FEATURE_COLUMNS come from lob_features; OFI_FEATURE_COLUMNS (order-flow imbalance + integrated OFI,
see config.py) are computed here in numpy from the raw book levels 1..OFI_LEVELS of lob_snapshots.
X holds all of FEATURE_COLUMNS = DB features + OFI features.

Output files (in DATA_DIR):
    rows.npz               snapshot_id, mid_price, past_avg_mid (NaN if NULL),
                           segment_id (-1 if NULL), bid_price_1, ask_price_1
                           (float64), one entry per row
    scaler.json            per-feature mean / std fitted on the rows covered by
                           TRAIN windows only (see fit_scaler)
    X_{split}.npy          float32 [n, SEQ_LEN, NUM_FEATURES], standardised with
                           the train-only scaler: (x - mean) / std
    y_{split}_{label}.npy  int64 in {0,1,2} = {DOWN, FLAT, UP}, one per label in ALL_LABELS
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
    HORIZONS, HORIZON_LABELS, ALL_LABELS, COST_FEE_BP_PER_SIDE, PURGE_ROWS,
    DB_FEATURE_COLUMNS, OFI_BASE_COLUMNS, OFI_INT_COLUMNS, OFI_LEVELS, OFI_CLIP, OFI_SUM_WINDOW,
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


def assign_splits(valid_end_rows, n_rows: int, seq_len: int = SEQ_LEN, purge_rows: int = PURGE_ROWS,
                  train_frac: float = TRAIN_FRAC, val_frac: float = VAL_FRAC) -> dict:
    """Split window-end rows into train / val / test with purge and embargo."""
    e = np.asarray(valid_end_rows, dtype=np.int64)
    s = e - seq_len + 1
    c1, c2 = cut_points(n_rows, train_frac, val_frac)
    return {
        "train": e[e + purge_rows < c1],
        "val": e[(s >= c1) & (e + purge_rows < c2)],
        "test": e[s >= c2],
    }


def split_drop_counts(valid_end_rows, n_rows: int, seq_len: int = SEQ_LEN, purge_rows: int = PURGE_ROWS,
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
        "purge_train": int((in_train & (e + purge_rows >= c1)).sum()),
        "embargo_val": int(val_embargo.sum()),
        "purge_val": int((in_val & ~val_embargo & (e + purge_rows >= c2)).sum()),
        "embargo_test": int(test_embargo.sum()),
    }


def run_end_per_row(segment_id) -> np.ndarray:
    """int64 [N]: last row index of the run of equal segment_id that each row belongs to."""
    seg = np.asarray(segment_id)
    n = len(seg)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    change = np.flatnonzero(seg[1:] != seg[:-1])
    ends = np.concatenate([change, [n - 1]]).astype(np.int64)
    starts = np.concatenate([[0], change + 1]).astype(np.int64)
    return np.repeat(ends, ends - starts + 1)


def horizon_valid_mask(segment_id, horizon: int) -> np.ndarray:
    """
    bool [N]: True where rows t .. t+1+horizon all exist and lie in the segment of t
    (segment_id >= 0). Both horizon label kinds read exactly these rows.
    """
    seg = np.asarray(segment_id)
    if len(seg) == 0:
        return np.zeros(0, dtype=bool)
    t = np.arange(len(seg), dtype=np.int64)
    return (seg >= 0) & (t + 1 + horizon <= run_end_per_row(seg))


def _to_class(up, down, valid) -> np.ndarray:
    """float64 [N] in {-1, 0, +1}, NaN where not valid (same convention as the DB labels)."""
    out = np.zeros(len(valid), dtype=np.float64)
    out[up] = 1.0
    out[down] = -1.0
    out[~valid] = np.nan
    return out


def label_from_mid_horizon(mid, segment_id, horizon: int, threshold: float = LABEL_THRESHOLD) -> np.ndarray:
    """
    from_mid_h{H}: r = (mean(mid[t+1 .. t+H]) - mid[t]) / mid[t]; +1 if r > threshold,
    -1 if r < -threshold, else 0. NaN where the window t .. t+1+H leaves the segment.
    """
    mid = np.asarray(mid, dtype=np.float64)
    n = len(mid)
    valid = horizon_valid_mask(segment_id, horizon) & np.isfinite(mid)
    c = mid - mid.mean()                       # centre before cumsum to keep float64 error tiny
    cs = np.concatenate([[0.0], np.cumsum(c)])
    t = np.arange(n, dtype=np.int64)
    hi = np.minimum(t + horizon + 1, n)        # clipped; invalid rows are overwritten below
    lo = np.minimum(t + 1, n)
    fut_mean_c = (cs[hi] - cs[lo]) / horizon
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (fut_mean_c - c) / mid
    r = np.where(valid, r, 0.0)
    return _to_class(r > threshold, r < -threshold, valid)


def cost_returns(bid, ask, segment_id, horizon: int):
    """
    Round-trip returns at the touch with entry at row t+1 and a forced exit at row t+1+H:
        long_ret  = bid[t+1+H] / ask[t+1] - 1
        short_ret = (bid[t+1] - ask[t+1+H]) / bid[t+1]
    Returns (long_ret, short_ret, valid), arrays [N]; NaN where not valid.
    """
    bid = np.asarray(bid, dtype=np.float64)
    ask = np.asarray(ask, dtype=np.float64)
    n = len(bid)
    valid = horizon_valid_mask(segment_id, horizon) & np.isfinite(bid) & np.isfinite(ask)
    t = np.arange(n, dtype=np.int64)
    e = np.minimum(t + 1, n - 1)
    x = np.minimum(t + 1 + horizon, n - 1)
    long_ret = bid[x] / ask[e] - 1.0
    short_ret = (bid[e] - ask[x]) / bid[e]
    long_ret = np.where(valid, long_ret, np.nan)
    short_ret = np.where(valid, short_ret, np.nan)
    return long_ret, short_ret, valid


def label_cost_horizon(bid, ask, segment_id, horizon: int,
                       fee_bp_per_side: float = COST_FEE_BP_PER_SIDE) -> np.ndarray:
    """
    cost_h{H}: +1 if long_ret > fee, -1 if short_ret > fee, else 0, fee = 2 * fee_bp_per_side * 1e-4.
    NaN where not valid. Both conditions cannot hold at once when bid <= ask (asserted).
    """
    long_ret, short_ret, valid = cost_returns(bid, ask, segment_id, horizon)
    fee = 2.0 * fee_bp_per_side * 1e-4
    with np.errstate(invalid="ignore"):
        up = valid & (long_ret > fee)
        down = valid & (short_ret > fee)
    assert not (up & down).any(), "a row is both UP and DOWN: the book must be crossed (bid > ask)"
    return _to_class(up, down, valid)


def horizon_labels(mid, bid, ask, segment_id) -> dict:
    """{name: float64 [N] in {-1, 0, +1, NaN}} for every label in config.HORIZON_LABELS."""
    out = {}
    for name, (kind, h) in HORIZON_LABELS.items():
        if kind == "from_mid":
            out[name] = label_from_mid_horizon(mid, segment_id, h)
        else:
            out[name] = label_cost_horizon(bid, ask, segment_id, h)
    return out


def ofi_level(bid_p, bid_q, ask_p, ask_q) -> np.ndarray:
    """
    Order-flow event e(t) of one book level (Cont, Kukanov & Stoikov 2014), float64 [N] from the
    best-quote price / volume series of that level. Row 0 is NaN (no previous row); the caller
    masks segment starts.
        e(t) =  Qb(t)*[Pb(t) >= Pb(t-1)] - Qb(t-1)*[Pb(t) <= Pb(t-1)]
              - Qa(t)*[Pa(t) <= Pa(t-1)] + Qa(t-1)*[Pa(t) >= Pa(t-1)]
    """
    bp, bq, ap, aq = (np.asarray(a, dtype=np.float64) for a in (bid_p, bid_q, ask_p, ask_q))
    e = np.full(len(bp), np.nan)
    if len(bp) < 2:
        return e
    bp0, bp1, bq0, bq1 = bp[:-1], bp[1:], bq[:-1], bq[1:]
    ap0, ap1, aq0, aq1 = ap[:-1], ap[1:], aq[:-1], aq[1:]
    e[1:] = (bq1 * (bp1 >= bp0) - bq0 * (bp1 <= bp0)
             - aq1 * (ap1 <= ap0) + aq0 * (ap1 >= ap0))
    return e


def segment_start_mask(segment_id) -> np.ndarray:
    """bool [N]: True for the first row of every run of equal segment_id (and row 0)."""
    seg = np.asarray(segment_id)
    first = np.ones(len(seg), dtype=bool)
    first[1:] = seg[1:] != seg[:-1]
    return first


def ofi_features(bid_p, bid_q, ask_p, ask_q, segment_id, clip: float = OFI_CLIP,
                 sum_window: int = OFI_SUM_WINDOW):
    """
    OFI features from the book levels 1..L, each argument float64 [N, L] (level 1 first).
        ofi_l1       = e_1(t) / (Qb_1(t-1) + Qa_1(t-1))
        ofi_l2_5     = sum_{i>=2} e_i(t) / sum_{i>=2} (Qb_i(t-1) + Qa_i(t-1))
        ofi_l1_sum10 = sum of ofi_l1 over rows t-sum_window+1 .. t inside the segment of t
                       (partial sum near a segment start, never reads another segment)
    A zero denominator gives 0 for that row (counted). The first row of each segment is NaN in all
    three columns. Everything is clipped to [-clip, clip] (the sum is clipped after summing the
    clipped ofi_l1 values).
    Returns (features [N, 3] float64 in OFI_BASE_COLUMNS order, info dict) where info holds the
    unclipped values ("raw", [N, 3]; ofi_l1_sum10 raw = sum of the clipped ofi_l1) and
    "zero_denominator" {column: count}.
    """
    bp, bq, ap, aq = (np.asarray(a, dtype=np.float64) for a in (bid_p, bid_q, ask_p, ask_q))
    n, n_lev = bp.shape
    start = segment_start_mask(segment_id)

    e = np.column_stack([ofi_level(bp[:, i], bq[:, i], ap[:, i], aq[:, i]) for i in range(n_lev)])
    depth_prev = np.full((n, n_lev), np.nan)
    depth_prev[1:] = bq[:-1] + aq[:-1]

    def ratio(num, den):
        zero = (den == 0) & ~start
        with np.errstate(invalid="ignore", divide="ignore"):
            out = np.where(zero, 0.0, num / den)
        out[start] = np.nan
        return out, int(zero.sum())

    l1, z1 = ratio(e[:, 0], depth_prev[:, 0])
    l25, z25 = ratio(e[:, 1:].sum(axis=1), depth_prev[:, 1:].sum(axis=1))

    # rolling sum of the clipped ofi_l1 over the last sum_window rows of the same segment
    l1c = np.clip(l1, -clip, clip)
    cs = np.concatenate([[0.0], np.cumsum(np.nan_to_num(l1c, nan=0.0))])
    t = np.arange(n, dtype=np.int64)
    seg_first = np.maximum.accumulate(np.where(start, t, 0))     # first row of the segment of t
    lo = np.maximum(t - sum_window + 1, seg_first)
    sum10 = cs[t + 1] - cs[lo]
    sum10[start] = np.nan

    raw = np.column_stack([l1, l25, sum10])
    return np.clip(raw, -clip, clip), {"raw": raw, "zero_denominator": {"ofi_l1": z1, "ofi_l2_5": z25}}


def ofi_norm_levels(bid_p, bid_q, ask_p, ask_q, segment_id, clip: float = OFI_CLIP) -> np.ndarray:
    """
    Per-level normalised OFI n_i(t) = e_i(t) / (Qb_i(t-1) + Qa_i(t-1)), float64 [N, L], clipped to
    [-clip, clip]. Same rules as ofi_l1: NaN at segment starts, 0 for a zero denominator.
    Arguments are float64 [N, L] (level 1 first).
    """
    bp, bq, ap, aq = (np.asarray(a, dtype=np.float64) for a in (bid_p, bid_q, ask_p, ask_q))
    n, n_lev = bp.shape
    start = segment_start_mask(segment_id)
    e = np.column_stack([ofi_level(bp[:, i], bq[:, i], ap[:, i], aq[:, i]) for i in range(n_lev)])
    depth_prev = np.full((n, n_lev), np.nan)
    depth_prev[1:] = bq[:-1] + aq[:-1]
    zero = (depth_prev == 0) & ~start[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(zero, 0.0, e / depth_prev)
    out[start] = np.nan
    return np.clip(out, -clip, clip)


def fit_ofi_pca(norm_levels, train_row_mask):
    """
    First principal component of the per-level OFIs (Cont, Cucuringu & Zhang 2023), fitted on the
    rows where train_row_mask is True (and all levels are finite) only. The rows are centred with
    their own mean; PC1 = eigenvector of the largest eigenvalue of the covariance matrix.
    Weights: sign chosen so that sum(w) > 0, then divided by their L1 norm.
    Returns (weights [L], explained_share) with explained_share = lambda_1 / sum(lambda).
    """
    x = np.asarray(norm_levels, dtype=np.float64)
    rows = np.asarray(train_row_mask, dtype=bool) & np.isfinite(x).all(axis=1)
    if rows.sum() < 2:
        raise ValueError("too few training rows to fit the OFI PCA")
    xc = x[rows] - x[rows].mean(axis=0)
    cov = xc.T @ xc / len(xc)
    vals, vecs = np.linalg.eigh(cov)             # ascending eigenvalues
    w = vecs[:, -1]
    if w.sum() < 0:
        w = -w
    w = w / np.abs(w).sum()
    total = vals.sum()
    return w, float(vals[-1] / total) if total > 0 else float("nan")


def integrated_ofi(norm_levels, weights, segment_id, clip: float = OFI_CLIP,
                   sum_window: int = OFI_SUM_WINDOW) -> np.ndarray:
    """
    Integrated OFI features [N, 2] float64 in OFI_INT_COLUMNS order:
        ofi_int       = sum_i w_i * n_i(t)
        ofi_int_sum10 = sum of ofi_int over rows t-sum_window+1 .. t inside the segment of t
                        (only past rows; partial near a segment start, never reads another segment),
                        clipped to [-clip, clip]
    Both are NaN at segment starts (n_i is NaN there). ofi_int needs no clipping: |w|_1 = 1 and
    |n_i| <= clip.
    """
    n_lev = np.asarray(norm_levels, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    n = len(n_lev)
    start = segment_start_mask(segment_id)
    ofi_int = n_lev @ w
    ofi_int[start] = np.nan
    cs = np.concatenate([[0.0], np.cumsum(np.nan_to_num(ofi_int, nan=0.0))])
    t = np.arange(n, dtype=np.int64)
    seg_first = np.maximum.accumulate(np.where(start, t, 0))
    lo = np.maximum(t - sum_window + 1, seg_first)
    sum10 = cs[t + 1] - cs[lo]
    sum10[start] = np.nan
    return np.column_stack([ofi_int, np.clip(sum10, -clip, clip)])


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

# Raw book columns appended at the END of every fetch_rows() row (4 * OFI_LEVELS columns, grouped):
# bid_price_1..L, bid_vol_1..L, ask_price_1..L, ask_vol_1..L
BOOK_COLUMNS = [f"{side}_{kind}_{i}" for side, kind in (("bid", "price"), ("bid", "vol"),
                                                       ("ask", "price"), ("ask", "vol"))
                for i in range(1, OFI_LEVELS + 1)]


def fetch_rows():
    cols = ", ".join(f"f.{c}::float8" for c in DB_FEATURE_COLUMNS)
    book_cols = ", ".join(f"s.{c}::float8" for c in BOOK_COLUMNS)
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
            s.ask_price_1::float8,
            {book_cols}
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


def build_and_save(data: np.ndarray, data_dir: str = DATA_DIR, verbose: bool = True) -> dict:
    """
    data: the float64 matrix returned by fetch_rows() (columns: snapshot_id, mid, DB_FEATURE_COLUMNS,
    LABEL_MODES columns, segment_id, past_avg_mid, received_at epoch, bid_1, ask_1, then the
    BOOK_COLUMNS (bid_price 1..L, bid_vol 1..L, ask_price 1..L, ask_vol 1..L); NaN = NULL).
    The OFI features are computed here (ofi_features) and appended to the DB features, giving the
    FEATURE_COLUMNS (NUM_FEATURES) of the stored arrays.
    Computes the horizon labels, splits, scaler and sequences, writes everything to data_dir and
    returns the manifest dict.
    """
    n = len(data)
    n_lab = len(LABEL_MODES)
    n_db = len(DB_FEATURE_COLUMNS)

    snapshot_id = data[:, 0].astype(np.int64)
    mid_price = data[:, 1].astype(np.float64)
    db_feats = data[:, 2:2 + n_db]
    label_cols = data[:, 2 + n_db:2 + n_db + n_lab]
    seg_raw = data[:, 2 + n_db + n_lab]
    past_avg_mid = data[:, 3 + n_db + n_lab].astype(np.float64)
    received = data[:, 4 + n_db + n_lab]
    bid_price_1 = data[:, 5 + n_db + n_lab].astype(np.float64)
    ask_price_1 = data[:, 6 + n_db + n_lab].astype(np.float64)
    book = data[:, 7 + n_db + n_lab:7 + n_db + n_lab + len(BOOK_COLUMNS)]
    L = OFI_LEVELS

    segment_id = np.where(np.isnan(seg_raw), -1, seg_raw).astype(np.int64)
    ofi, ofi_info = ofi_features(book[:, 0:L], book[:, L:2 * L], book[:, 2 * L:3 * L], book[:, 3 * L:4 * L],
                                 segment_id)
    norm_levels = ofi_norm_levels(book[:, 0:L], book[:, L:2 * L], book[:, 2 * L:3 * L], book[:, 3 * L:4 * L],
                                  segment_id)
    mid_return_isnull = np.isnan(db_feats[:, DB_FEATURE_COLUMNS.index("mid_return")])
    labels = {mode: label_cols[:, j] for j, mode in enumerate(LABEL_MODES)}
    labels.update(horizon_labels(mid_price, bid_price_1, ask_price_1, segment_id))
    assert tuple(labels) == tuple(ALL_LABELS)

    old_label_ok = ~np.isnan(label_cols).any(axis=1)
    horizon_ok = np.all([~np.isnan(labels[k]) for k in HORIZON_LABELS], axis=0)
    label_ok = old_label_ok & horizon_ok     # one X per split: keep a sequence iff ALL labels are valid

    # window validity and drop accounting
    struct_ok = window_ok_mask(segment_id, mid_return_isnull, SEQ_LEN)
    valid_ends = valid_window_ends(segment_id, mid_return_isnull, label_ok, SEQ_LEN)
    n_windows_possible = max(n - SEQ_LEN + 1, 0)
    n_struct_ok = int(struct_ok.sum())
    n_old_label_ok = int((struct_ok & old_label_ok).sum())
    n_valid = len(valid_ends)

    splits = assign_splits(valid_ends, n)
    drops = split_drop_counts(valid_ends, n)
    c1, c2 = cut_points(n)

    # integrated OFI: PCA weights fitted on the rows inside training windows only (same rows as the scaler)
    train_rows = train_window_rows(splits["train"], SEQ_LEN, n)
    pca_w, pca_share = fit_ofi_pca(norm_levels, train_rows)
    ofi_int = integrated_ofi(norm_levels, pca_w, segment_id)
    train_idx = np.flatnonzero(train_rows)
    ofi_int_info = {
        "weights": pca_w.tolist(), "explained_variance_share_pc1": pca_share,
        "levels": OFI_LEVELS, "fit_on": "rows covered by train windows only (finite rows)",
        "n_train_rows": int(train_rows.sum()), "train_row_range": [int(train_idx[0]), int(train_idx[-1])],
    }
    feats64 = np.column_stack([db_feats, ofi, ofi_int])              # [N, NUM_FEATURES] = FEATURE_COLUMNS
    assert feats64.shape[1] == NUM_FEATURES

    # standardise with statistics from the rows inside training windows only
    scaler = fit_scaler(feats64, splits["train"], SEQ_LEN)
    features = apply_scaler(feats64, scaler["mean"], scaler["std"])   # float32 [N, F]

    # OFI diagnostics over the rows covered by training windows (same rows the scaler uses)
    ofi_stats = {"columns": list(OFI_BASE_COLUMNS), "levels": OFI_LEVELS, "clip": OFI_CLIP,
                 "sum_window": OFI_SUM_WINDOW,
                 "zero_denominator_rows": ofi_info["zero_denominator"],
                 "n_train_rows": int(train_rows.sum()), "train_rows": {}}
    for j, name in enumerate(OFI_BASE_COLUMNS):
        raw = ofi_info["raw"][train_rows, j]
        raw = raw[np.isfinite(raw)]
        ofi_stats["train_rows"][name] = {
            "min": float(raw.min()), "max": float(raw.max()),
            "p0.1": float(np.percentile(raw, 0.1)), "p99.9": float(np.percentile(raw, 99.9)),
            "share_clipped": float((np.abs(raw) > OFI_CLIP).mean()),
            "share_zero": float((raw == 0).mean()),
        }

    os.makedirs(data_dir, exist_ok=True)
    scaler_path = os.path.join(data_dir, "scaler.json")
    with open(scaler_path, "w") as f:
        json.dump({
            "feature_names": FEATURE_COLUMNS,
            "mean": scaler["mean"].tolist(),
            "std": scaler["std"].tolist(),
            "n_rows_used": scaler["n_rows_used"],
            "row_range_used": scaler["row_range_used"],
            "ofi_int": ofi_int_info,
        }, f, indent=2)
    with open(scaler_path, "rb") as f:
        scaler_sha256 = hashlib.sha256(f.read()).hexdigest()

    np.savez(os.path.join(data_dir, "rows.npz"), snapshot_id=snapshot_id, mid_price=mid_price,
             past_avg_mid=past_avg_mid, segment_id=segment_id,
             bid_price_1=bid_price_1, ask_price_1=ask_price_1)

    with np.errstate(invalid="ignore", divide="ignore"):
        spread_bp_row = (ask_price_1 - bid_price_1) / mid_price * 1e4

    manifest_splits = {}
    for name in SPLITS:
        e = splits[name]
        X = build_sequences(features, e, SEQ_LEN)
        np.save(os.path.join(data_dir, f"X_{name}.npy"), X)
        np.save(os.path.join(data_dir, f"end_row_{name}.npy"), e)
        balance = {}
        for label in ALL_LABELS:
            y = (labels[label][e] + 1).astype(np.int64)
            np.save(os.path.join(data_dir, f"y_{name}_{label}.npy"), y)
            counts = np.bincount(y, minlength=3)
            balance[label] = {
                "counts": {"DOWN": int(counts[0]), "FLAT": int(counts[1]), "UP": int(counts[2])},
                "pct": {k: round(100.0 * v / max(len(y), 1), 2)
                        for k, v in zip(("DOWN", "FLAT", "UP"), counts)},
            }
            if label.startswith("cost_"):
                balance[label]["mean_spread_bp"] = float(spread_bp_row[e + 1].mean()) if len(e) else None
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

    finite_spread = spread_bp_row[np.isfinite(spread_bp_row)]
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
            "null_label_at_end_row": n_struct_ok - n_old_label_ok,
            "horizon_label_window_leaves_segment": n_old_label_ok - n_valid,
            "valid_windows": n_valid,
            "purge_train": drops["purge_train"],
            "embargo_val": drops["embargo_val"],
            "purge_val": drops["purge_val"],
            "embargo_test": drops["embargo_test"],
        },
        "spread_bp": {
            "mean_all_rows": float(finite_spread.mean()) if len(finite_spread) else None,
            "min_all_rows": float(finite_spread.min()) if len(finite_spread) else None,
            "share_crossed_book": float((ask_price_1 < bid_price_1).mean()),
            "mean_by_split_at_entry_row": {nm: manifest_splits[nm]["class_balance"]["cost_h50"]["mean_spread_bp"]
                                           for nm in SPLITS},
        },
        "ofi": ofi_stats,
        "ofi_int": ofi_int_info,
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
            "HORIZONS": list(HORIZONS), "COST_FEE_BP_PER_SIDE": COST_FEE_BP_PER_SIDE,
            "PURGE_ROWS": PURGE_ROWS, "ALL_LABELS": list(ALL_LABELS),
            "TRAIN_FRAC": TRAIN_FRAC, "VAL_FRAC": VAL_FRAC,
            "FEATURE_COLUMNS": FEATURE_COLUMNS, "OFI_LEVELS": OFI_LEVELS, "OFI_CLIP": OFI_CLIP,
        },
    }
    with open(os.path.join(data_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    if verbose:
        print(f"N={n:,} segments={manifest['n_segments']} c1={c1:,} c2={c2:,} "
              f"valid={n_valid:,} train/val/test="
              f"{len(splits['train']):,}/{len(splits['val']):,}/{len(splits['test']):,}")
    return manifest


def main():
    print(f"Fetching rows for {SYMBOL}...")
    data = fetch_rows()
    build_and_save(data, DATA_DIR)


if __name__ == "__main__":
    main()
