"""
Backtest of the model's UP/DOWN signals on the held-out test split.

    python backtest.py --label cost_h300 --feature-set core3 --model-size small --train-stride 10 \
                       --seq-len 50 --fill touch [--diagnose]

The hold of a horizon label is its horizon (cost_h300 -> 300 rows); smoothed / from_mid keep
config.HOLD_PERIODS (first one = K_WINDOW).

Timing convention (row time, rows are the time-ordered entries of rows.npz):
  * A sequence k has decision row d_k = end_row[k] (its last input row).
  * The position is entered at row d_k + 1 at mid[d_k + 1]; the model's inputs
    and the decision itself never see that row.
  * Exit at the first LATER sequence j with the opposite signal and
    d_j - d_k <= hold, at row d_j + 1; otherwise at row d_k + 1 + hold.
  * A trade never crosses a segment boundary (stream outage): if the exit row
    would leave the decision row's segment, the exit is cut to the segment's
    last row; if that leaves no room (<= entry row) the trade is skipped.
  * After a trade closes, the next one can only start from a sequence with
    d > exit_row - 1 (the exit decision row): no overlapping positions.
  * Fill model (--fill):
      mid    both legs at the mid price (no spread paid);
      touch  the spread is crossed: a long enters at ask[entry_row] and exits at
             bid[exit_row], a short enters at bid[entry_row] and exits at ask[exit_row]
             (bid/ask = best bid_price_1 / ask_price_1 stored in rows.npz).
    gross return = direction * (exit fill - entry fill) / entry fill.
    A fee of FEE_RATE per side is charged for the net columns.

Threshold selection uses the VAL split only (hold = first hold of the label, same fill mode
as the test run, highest mean gross return per trade among thresholds with
>= MIN_TRADES_FOR_SELECTION trades). TEST is then evaluated with that threshold, and at 0.8 for continuity
with earlier reports.

run_engine() is a pure numpy function (no torch import at module level).
"""

import argparse
import os

import numpy as np

from config import (
    DATA_DIR, MODELS_DIR, RUNS_DIR, SEEDS, K_WINDOW,
    FEE_RATE, FEE_TIERS_BP, CONFIDENCE_GRID, MIN_TRADES_FOR_SELECTION, HOLD_PERIODS,
    FEATURE_SETS, FILL_MODES, DEFAULT_FILL, hold_periods, label_horizon,
)

CLASS_NAMES = ["DOWN", "FLAT", "UP"]
LEGACY_THRESHOLD = 0.8      # reported next to the selected threshold for continuity

BOOTSTRAP_BLOCK = 20        # consecutive trades per block
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 0

EXIT_SIGNAL, EXIT_FORCED, EXIT_CUT = 0, 1, 2


# 1. Signals

def generate_signals(probs: np.ndarray, threshold: float) -> np.ndarray:
    """+1 (long) if UP and max prob >= threshold, -1 (short) if DOWN and max prob >= threshold, else 0."""
    max_probs = probs.max(axis=1)
    predicted = probs.argmax(axis=1)
    confident = max_probs >= threshold
    signals = np.zeros(len(probs), dtype=np.int64)
    signals[confident & (predicted == 2)] = 1
    signals[confident & (predicted == 0)] = -1
    return signals


# 2. Engine (pure function)

def segment_run_ends(segment_id: np.ndarray) -> np.ndarray:
    """Last row index of every maximal run of equal segment_id (sorted ascending)."""
    n = len(segment_id)
    change = np.flatnonzero(segment_id[1:] != segment_id[:-1])
    return np.concatenate([change, [n - 1]]).astype(np.int64)


def run_engine(signals, end_row, mid, segment_id, hold: int, fill: str = "mid",
               bid=None, ask=None) -> dict:
    """
    signals    int array (n,) in {-1, 0, +1}, one per sequence
    end_row    int array (n,), strictly increasing decision rows (indices into mid)
    mid        float array (N,) mid prices, row-time ordered
    segment_id int array (N,), -1 = unknown (such decision rows are skipped)
    hold       maximum holding time in rows
    fill       "mid": both legs at mid. "touch": long enters at ask[entry] / exits at bid[exit],
               short enters at bid[entry] / exits at ask[exit]; needs bid and ask (float arrays,
               same length as mid)

    Returns a dict of equal-length arrays (decision_row, entry_row, exit_row, direction,
    gross_return, exit_reason) plus counters skipped_boundary / skipped_no_room.
    """
    signals = np.asarray(signals)
    end_row = np.asarray(end_row, dtype=np.int64)
    mid = np.asarray(mid, dtype=np.float64)
    segment_id = np.asarray(segment_id)
    if len(signals) != len(end_row):
        raise ValueError("signals and end_row must have the same length")
    if len(end_row) > 1 and not np.all(np.diff(end_row) > 0):
        raise ValueError("end_row must be strictly increasing")
    n_rows = len(mid)
    if fill not in FILL_MODES:
        raise ValueError(f"fill must be one of {list(FILL_MODES)}, got {fill!r}")
    if fill == "touch":
        if bid is None or ask is None:
            raise ValueError("fill='touch' needs bid and ask arrays")
        bid = np.asarray(bid, dtype=np.float64)
        ask = np.asarray(ask, dtype=np.float64)
        if len(bid) != n_rows or len(ask) != n_rows:
            raise ValueError("bid and ask must have the same length as mid")
    if len(end_row) and (end_row.min() < 0 or end_row.max() >= n_rows):
        raise ValueError("end_row out of range of mid")

    run_ends = segment_run_ends(segment_id)
    cand = np.flatnonzero(signals != 0)
    cand_d = end_row[cand]
    cand_s = signals[cand].astype(np.int64)

    dec, ent, ext, dirs, reasons = [], [], [], [], []
    skipped_boundary = 0
    skipped_no_room = 0

    p = 0
    while p < len(cand):
        d = int(cand_d[p])
        s = int(cand_s[p])
        entry = d + 1
        seg_end = int(run_ends[np.searchsorted(run_ends, d)])

        if segment_id[d] < 0 or entry > seg_end:
            skipped_boundary += 1
            p += 1
            continue

        # first later sequence with the opposite signal inside the hold window and the segment
        hi = int(np.searchsorted(cand_d, min(d + hold, seg_end), side="right"))
        hits = np.flatnonzero(cand_s[p + 1:hi] == -s)
        if hits.size:
            exit_row = int(cand_d[p + 1 + hits[0]]) + 1
            reason = EXIT_SIGNAL
        else:
            exit_row = d + 1 + hold
            reason = EXIT_FORCED

        if exit_row > seg_end:
            exit_row = seg_end
            reason = EXIT_CUT
        if exit_row <= entry:
            skipped_no_room += 1
            p += 1
            continue

        assert entry > d and exit_row > entry
        assert segment_id[d] == segment_id[entry] == segment_id[exit_row]

        dec.append(d)
        ent.append(entry)
        ext.append(exit_row)
        dirs.append(s)
        reasons.append(reason)

        # next trade: first sequence with decision row > exit_row - 1
        p = int(np.searchsorted(cand_d, exit_row, side="left"))

    dec = np.array(dec, dtype=np.int64)
    ent = np.array(ent, dtype=np.int64)
    ext = np.array(ext, dtype=np.int64)
    dirs = np.array(dirs, dtype=np.int64)
    reasons = np.array(reasons, dtype=np.int64)
    if not len(dec):
        gross = np.zeros(0)
    elif fill == "mid":
        gross = dirs * (mid[ext] - mid[ent]) / mid[ent]
    else:
        long_ = dirs == 1
        entry_px = np.where(long_, ask[ent], bid[ent])
        exit_px = np.where(long_, bid[ext], ask[ext])
        gross = dirs * (exit_px - entry_px) / entry_px

    if len(dec) > 1:
        assert np.all(ent[1:] > ext[:-1]), "overlapping trades"

    return {
        "decision_row": dec, "entry_row": ent, "exit_row": ext, "direction": dirs,
        "gross_return": gross, "exit_reason": reasons, "fill": fill,
        "skipped_boundary": skipped_boundary, "skipped_no_room": skipped_no_room,
    }


# 3. Statistics

def block_bootstrap_ci(x: np.ndarray, block: int = BOOTSTRAP_BLOCK,
                       n_resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED,
                       level: float = 0.95):
    """
    Moving-block bootstrap CI of the mean. Blocks are `block` consecutive trades;
    ceil(n / block) random blocks are drawn per resample and their mean is taken.
    """
    n = len(x)
    if n == 0:
        return (float("nan"), float("nan"))
    block = min(block, n)
    n_blocks = -(-n // block)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - block + 1, size=(n_resamples, n_blocks))
    cs = np.concatenate([[0.0], np.cumsum(x, dtype=np.float64)])
    means = (cs[starts + block] - cs[starts]).sum(axis=1) / (n_blocks * block)
    alpha = (1.0 - level) / 2.0
    lo, hi = np.quantile(means, [alpha, 1.0 - alpha])
    return (float(lo), float(hi))


def trade_stats(res: dict) -> dict:
    """Summary of one engine run. Returns are in bp (1e-4) unless noted."""
    g = res["gross_return"]
    n = len(g)
    out = {
        "n_trades": int(n),
        "skipped_boundary": int(res["skipped_boundary"]),
        "skipped_no_room": int(res["skipped_no_room"]),
    }
    if n == 0:
        return out

    reasons = res["exit_reason"]
    hold_rows = res["exit_row"] - res["entry_row"]
    gbp = g * 1e4
    mean = float(gbp.mean())
    std = float(gbp.std(ddof=1)) if n > 1 else float("nan")
    cum = np.cumsum(gbp)
    drawdown = float((cum - np.maximum.accumulate(cum)).min())
    lo, hi = block_bootstrap_ci(gbp)

    out.update({
        "n_long": int((res["direction"] == 1).sum()),
        "n_short": int((res["direction"] == -1).sum()),
        "avg_hold_rows": float(hold_rows.mean()),
        "forced_exits": int((reasons == EXIT_FORCED).sum()),
        "signal_exits": int((reasons == EXIT_SIGNAL).sum()),
        "segment_cut_exits": int((reasons == EXIT_CUT).sum()),
        "gross_win_rate": float((g > 0).mean()),
        "gross_mean_bp": mean,
        "gross_total_bp": float(gbp.sum()),
        "per_trade_std_bp": std,
        "per_trade_mean_over_std": mean / std if std and std > 0 else float("nan"),
        "cumsum_drawdown_bp": drawdown,
        "gross_mean_ci95_bp": [lo * 1.0, hi * 1.0],
        "t_stat": mean / (std / np.sqrt(n)) if std and std > 0 else float("nan"),
        "break_even_fee_bp_per_side": mean / 2.0,
        "net_mean_bp_by_tier": {name: mean - 2.0 * fee for name, fee in FEE_TIERS_BP.items()},
        "net_mean_bp_fee_rate": mean - 2.0 * FEE_RATE * 1e4,
        "net_total_bp_fee_rate": float(gbp.sum() - 2.0 * FEE_RATE * 1e4 * n),
        "net_win_rate_fee_rate": float((g - 2.0 * FEE_RATE > 0).mean()),
    })
    return out


def select_threshold(val_grid: dict):
    """
    val_grid: {threshold: trade_stats on val at hold = HOLD_PERIODS[0]}.
    Highest mean gross return per trade among thresholds with >= MIN_TRADES_FOR_SELECTION
    trades (ties -> lower threshold). If none qualify: lowest threshold.
    Returns (threshold, qualified: bool).
    """
    qualified = [t for t, s in val_grid.items() if s["n_trades"] >= MIN_TRADES_FOR_SELECTION]
    if not qualified:
        return min(val_grid), False
    best = max(sorted(qualified), key=lambda t: val_grid[t]["gross_mean_bp"])
    return best, True


# 4. Diagnostics

def forward_returns(mid, segment_id, decision_rows, k: int):
    """
    Forward mid return from each decision row d to d + k, only where d + k lies in the same
    segment. Returns (returns for the valid rows, boolean mask over decision_rows).
    """
    d = np.asarray(decision_rows, dtype=np.int64)
    run_ends = segment_run_ends(np.asarray(segment_id))
    seg_end = run_ends[np.searchsorted(run_ends, d)]
    valid = (d + k <= seg_end) & (np.asarray(segment_id)[d] >= 0)
    dv = d[valid]
    return (mid[dv + k] - mid[dv]) / mid[dv], valid


def diagnose_classes(mid, segment_id, end_row, classes, k: int = K_WINDOW) -> dict:
    """For UP (2) / DOWN (0) entries of `classes`: mean forward return (bp) and share with the right sign."""
    out = {}
    for cls, name, sign in ((2, "UP", 1), (0, "DOWN", -1)):
        idx = np.flatnonzero(classes == cls)
        r, _ = forward_returns(mid, segment_id, end_row[idx], k)
        out[name] = {
            "n": int(len(r)),
            "mean_forward_return_bp": float(r.mean() * 1e4) if len(r) else float("nan"),
            "share_right_sign": float((sign * r > 0).mean()) if len(r) else float("nan"),
        }
    return out


# 5. Per-seed backtest from probabilities

def val_threshold_selection(probs_val, end_val, mid, segment_id, hold: int,
                            fill: str = DEFAULT_FILL, bid=None, ask=None) -> dict:
    """
    Confidence grid on the VAL split at one hold (touch or mid fill), then the threshold chosen by
    select_threshold. Returns {"val_grid": {thr: trade_stats}, "selected_threshold", "qualified",
    "selected_stats"}. Never looks at test.
    """
    val_grid = {}
    for thr in CONFIDENCE_GRID:
        res = run_engine(generate_signals(probs_val, thr), end_val, mid, segment_id, hold, fill, bid, ask)
        val_grid[thr] = trade_stats(res)
    thr_sel, qualified = select_threshold(val_grid)
    return {"val_grid": val_grid, "selected_threshold": float(thr_sel), "qualified": bool(qualified),
            "selected_stats": val_grid[thr_sel]}


def backtest_from_probs(probs_val, end_val, probs_test, end_test, mid, segment_id,
                        fill: str = DEFAULT_FILL, bid=None, ask=None, holds=HOLD_PERIODS) -> dict:
    """Threshold from VAL at holds[0]; TEST evaluated at that threshold (and at 0.8) for every hold in holds."""
    holds = tuple(holds)
    hold0 = holds[0]
    sel = val_threshold_selection(probs_val, end_val, mid, segment_id, hold0, fill, bid, ask)
    val_grid, thr_sel, qualified = sel["val_grid"], sel["selected_threshold"], sel["qualified"]

    def test_at(thr):
        sig = generate_signals(probs_test, thr)
        return {int(h): trade_stats(run_engine(sig, end_test, mid, segment_id, h, fill, bid, ask)) for h in holds}

    return {
        "val_grid_hold": int(hold0),
        "val_grid": {str(t): s for t, s in val_grid.items()},
        "selected_threshold": float(thr_sel),
        "selection_qualified": bool(qualified),
        "test_selected": test_at(thr_sel),
        f"test_legacy_{LEGACY_THRESHOLD}": test_at(LEGACY_THRESHOLD),
    }


# 6. Reporting

def _fmt(x, spec=".2f"):
    return "   n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else format(x, spec)


def print_test_table(title: str, by_hold: dict):
    print(f"\n{title}")
    cols = ["hold", "trades", "L/S", "avgHold", "forced", "cut", "skip", "win%", "gross bp", "total bp",
            "std bp", "cumDD bp", "CI95 bp", "t", "BE fee bp"]
    print(" ".join(f"{c:>10}" for c in cols))
    for h, s in by_hold.items():
        skip = s["skipped_boundary"] + s["skipped_no_room"]
        if s["n_trades"] == 0:
            print(f"{h:>10} {0:>10} (no trades; skipped={skip})")
            continue
        ci = s["gross_mean_ci95_bp"]
        vals = [h, s["n_trades"], f"{s['n_long']}/{s['n_short']}", _fmt(s["avg_hold_rows"], ".1f"),
                s["forced_exits"], s["segment_cut_exits"], skip, _fmt(100 * s["gross_win_rate"], ".1f"),
                _fmt(s["gross_mean_bp"]), _fmt(s["gross_total_bp"], ".1f"), _fmt(s["per_trade_std_bp"]),
                _fmt(s["cumsum_drawdown_bp"], ".1f"), f"[{ci[0]:.2f},{ci[1]:.2f}]",
                _fmt(s["t_stat"]), _fmt(s["break_even_fee_bp_per_side"])]
        print(" ".join(f"{str(v):>10}" for v in vals))
    print("  net mean bp/trade by fee tier (per side bp): " + "; ".join(
        f"hold {h}: " + ", ".join(f"{k}({FEE_TIERS_BP[k]:g})={_fmt(v)}" for k, v in s["net_mean_bp_by_tier"].items())
        for h, s in by_hold.items() if s["n_trades"] > 0))


def mean_std(values):
    v = np.array([x for x in values if x is not None and not np.isnan(x)], dtype=np.float64)
    if len(v) == 0:
        return {"mean": float("nan"), "std": float("nan"), "n": 0}
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "n": int(len(v))}


AGG_KEYS = ["n_trades", "gross_mean_bp", "gross_win_rate", "break_even_fee_bp_per_side"]


def aggregate(per_seed: dict, key: str, holds=HOLD_PERIODS) -> dict:
    """mean/std across seeds for the key test numbers, per hold. key = 'test_selected' or 'test_legacy_0.8'."""
    out = {}
    for h in holds:
        stats = [r[key][int(h)] for r in per_seed.values()]
        out[str(h)] = {m: mean_std([s.get(m, float("nan")) for s in stats]) for m in AGG_KEYS}
    return out


def print_aggregate(title: str, agg: dict, thresholds):
    print(f"\n{title}  (mean +- sample std across seeds; thresholds per seed: {thresholds})")
    print(f"{'hold':>6} {'trades':>16} {'gross bp/trade':>18} {'gross win%':>16} {'BE fee bp/side':>18}")
    for h, a in agg.items():
        def f(m, scale=1.0, spec=".2f"):
            return f"{_fmt(m['mean'] * scale, spec)} +- {_fmt(m['std'] * scale, spec)}"
        print(f"{h:>6} {f(a['n_trades'], 1.0, '.0f'):>16} {f(a['gross_mean_bp']):>18} "
              f"{f(a['gross_win_rate'], 100, '.1f'):>16} {f(a['break_even_fee_bp_per_side']):>18}")


# 7. Entry point

def parse_args(argv=None):
    import train as T   # imports torch; kept out of module level so run_engine is torch-free

    p = argparse.ArgumentParser(description="Backtest model signals on test (threshold chosen on val).")
    T.add_run_args(p)
    p.add_argument("--fill", choices=list(FILL_MODES), default=DEFAULT_FILL,
                   help="mid: both legs at mid; touch: buy at ask / sell at bid")
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--data-dir", default=DATA_DIR)
    p.add_argument("--models-dir", default=MODELS_DIR)
    p.add_argument("--runs-dir", default=RUNS_DIR)
    p.add_argument("--out", default=None, help="JSON output path (default RUNS_DIR/backtest_{run name}_{fill}.json)")
    p.add_argument("--diagnose", action="store_true",
                   help="forward-return check of UP/DOWN predictions and true labels on test")
    return p.parse_args(argv)


def main(argv=None):
    import train as T   # imports torch; kept out of module level so run_engine is torch-free

    args = parse_args(argv)
    mode, fset, fill = args.label, args.feature_set, args.fill
    size, stride, seq_len = args.model_size, args.train_stride, args.seq_len
    cfg_name = T.run_name(mode, fset, size, stride, seq_len)
    holds = hold_periods(mode)
    out_path = args.out or os.path.join(args.runs_dir, f"backtest_{cfg_name}_{fill}.json")

    print(f"Device: {T.DEVICE} | run: {cfg_name} | fill: {fill} | holds: {list(holds)} | seeds: {args.seeds}")
    rows = T.load_rows(args.data_dir)
    mid = rows["mid_price"].astype(np.float64)
    seg = rows["segment_id"]
    bid = ask = None
    if fill == "touch":
        if "bid_price_1" not in rows or "ask_price_1" not in rows:
            raise SystemExit("rows.npz has no bid_price_1/ask_price_1: re-run export_sequences.py")
        bid = rows["bid_price_1"].astype(np.float64)
        ask = rows["ask_price_1"].astype(np.float64)
    X_val = T.load_inputs(args.data_dir, "val", feature_set=fset, seq_len=seq_len)
    end_val = T.load_end_rows(args.data_dir, "val")
    X_test = T.load_inputs(args.data_dir, "test", feature_set=fset, seq_len=seq_len)
    end_test = T.load_end_rows(args.data_dir, "test")
    print(f"val: {len(end_val):,} sequences | test: {len(end_test):,} sequences | rows: {len(mid):,}")

    results = {
        "script": "backtest.py", "run_name": cfg_name, "label": mode, "label_mode": mode,
        "model_size": size, "train_stride": stride, "seq_len": seq_len, "holds": list(holds),
        "feature_set": fset, "feature_names": FEATURE_SETS[fset], "seeds": args.seeds, "args": vars(args),
        "git": T.git_state(), "manifest": T.manifest_info(args.data_dir),
        "scaler": T.scaler_info(args.data_dir),
        "fill": fill, "fee_rate_per_side": FEE_RATE, "fee_tiers_bp": FEE_TIERS_BP,
        "bootstrap": {"block": BOOTSTRAP_BLOCK, "resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED},
        "per_seed": {},
    }
    legacy_key = f"test_legacy_{LEGACY_THRESHOLD}"

    probs_test_by_seed = {}
    for seed in args.seeds:
        model = T.load_model(T.checkpoint_path(args.models_dir, mode, fset, size, stride, seq_len, seed),
                             n_features=T.num_features(fset), model_size=size)
        probs_val = T.predict_probs(model, X_val)
        probs_test = T.predict_probs(model, X_test)
        probs_test_by_seed[seed] = probs_test

        r = backtest_from_probs(probs_val, end_val, probs_test, end_test, mid, seg, fill, bid, ask, holds)
        results["per_seed"][str(seed)] = r

        print(f"\n########## seed {seed} ##########")
        print(f"VAL threshold selection (hold {r['val_grid_hold']}, gross mean bp/trade, trades):")
        for t, s in r["val_grid"].items():
            gm = s.get("gross_mean_bp")
            print(f"  thr {t:>5}: trades={s['n_trades']:>7,}  gross_mean_bp={_fmt(gm) if gm is not None else 'n/a'}")
        if r["selection_qualified"]:
            print(f"  -> selected threshold {r['selected_threshold']}")
        else:
            print(f"  -> no threshold reached {MIN_TRADES_FOR_SELECTION} trades on val; "
                  f"falling back to the lowest threshold {r['selected_threshold']}")
        print_test_table(f"TEST at selected threshold {r['selected_threshold']}", r["test_selected"])
        print_test_table(f"TEST at {LEGACY_THRESHOLD} (legacy threshold, for continuity - NOT selected on val)",
                         r[legacy_key])

    per_seed = results["per_seed"]
    thr_per_seed = [r["selected_threshold"] for r in per_seed.values()]
    results["aggregate"] = {
        "selected_threshold": mean_std(thr_per_seed),
        "test_selected": aggregate(per_seed, "test_selected", holds),
        legacy_key: aggregate(per_seed, legacy_key, holds),
    }
    print("\n########## across seeds ##########")
    print(f"selected threshold: {_fmt(results['aggregate']['selected_threshold']['mean'], '.3f')} "
          f"+- {_fmt(results['aggregate']['selected_threshold']['std'], '.3f')}")
    print_aggregate("TEST at per-seed selected threshold", results["aggregate"]["test_selected"], thr_per_seed)
    print_aggregate(f"TEST at {LEGACY_THRESHOLD} (legacy)", results["aggregate"][legacy_key], [LEGACY_THRESHOLD])

    if args.diagnose:
        y_test = T.load_labels(args.data_dir, "test", mode)
        kdiag = label_horizon(mode)
        diag = {"horizon_rows": kdiag, "true_labels": diagnose_classes(mid, seg, end_test, y_test, kdiag),
                "per_seed": {}}
        print(f"\n--- Diagnose: forward mid return d -> d+{kdiag} (same segment only) ---")
        for seed, probs in probs_test_by_seed.items():
            pred = probs.argmax(axis=1)
            thr = per_seed[str(seed)]["selected_threshold"]
            confident = np.where(probs.max(axis=1) >= thr, pred, 1)   # 1 = FLAT = ignored
            diag["per_seed"][str(seed)] = {
                "all_predictions": diagnose_classes(mid, seg, end_test, pred, kdiag),
                f"confident_ge_{thr}": diagnose_classes(mid, seg, end_test, confident, kdiag),
            }
            for label, d in diag["per_seed"][str(seed)].items():
                for name in ("UP", "DOWN"):
                    s = d[name]
                    print(f"seed {seed} {label:<22} {name:<4} n={s['n']:>8,}  mean fwd return = "
                          f"{_fmt(s['mean_forward_return_bp'])} bp  right sign = {_fmt(100 * s['share_right_sign'], '.1f')}%")
        for name in ("UP", "DOWN"):
            s = diag["true_labels"][name]
            print(f"TRUE LABEL {name:<4} n={s['n']:>8,}  mean fwd return = {_fmt(s['mean_forward_return_bp'])} bp  "
                  f"right sign = {_fmt(100 * s['share_right_sign'], '.1f')}%  (sanity: UP positive, DOWN negative)")
        results["diagnose"] = diag

    T.write_json(out_path, results)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
