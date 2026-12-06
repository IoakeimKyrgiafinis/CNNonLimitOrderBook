"""
Validation-only sweep over labels x overfitting variants (one seed).

    python sweep.py --feature-set core3 [--seed 0] [--labels ...] [--variants base_s1_L100 ...]

This script never reads a test file: train.forbid_test(True) is switched on first, so
load_inputs / load_labels / load_end_rows / LOBDataset raise if asked for split == "test".

Grid (config.SWEEP_LABELS x config.SWEEP_VARIANTS, fixed --feature-set, seed 0):
    labels  : from_mid (5 s), from_mid_h300, from_mid_h600, cost_h50, cost_h300, cost_h600
    variants: (base, stride 1, L100) [reference], (base, 10, L100), (small, 10, L100), (small, 10, L50)
A label with a TRAIN class share below config.MIN_CLASS_SHARE is not trained: its rows are written as
"skipped" with the reason (cost_h50 has 1.69% UP).

For every run: train (early stopping as in train.py), then on VAL only
    - model metrics: accuracy, balanced accuracy, macro-F1, precision / recall of UP and DOWN,
      directional precision, ECE; the same headline metrics for the majority / rule / logreg baselines
    - the backtest with touch fills at hold = the label's horizon over CONFIDENCE_GRID; for the
      threshold selected on val (best gross touch bp/trade among thresholds with at least
      MIN_TRADES_FOR_SELECTION trades): trades, gross bp/trade, net bp/trade at
      COST_FEE_BP_PER_SIDE per side, gross win rate.
Selection score = that val gross touch bp/trade (NaN if no threshold has enough trades).

Writes RUNS_DIR/sweep_{fset}.csv (one row per run, resume-safe: runs whose row exists are skipped),
RUNS_DIR/sweep/{run name}_val.json (full per-run results) and RUNS_DIR/logs/sweep_train_{run name}.log.
Prints the table sorted by score.
"""

import argparse
import contextlib
import csv
import json
import os

import numpy as np

import backtest as B
import evaluate as E
import train as T
from config import (
    DATA_DIR, MODELS_DIR, RUNS_DIR, SEEDS, FEATURE_SETS, DEFAULT_FEATURE_SET, NUM_EPOCHS,
    SWEEP_LABELS, SWEEP_VARIANTS, COST_FEE_BP_PER_SIDE, label_horizon, ALL_LABELS,
)

FILL = "touch"
BASELINES = ("majority_train", "rule_mid_vs_past_avg", "logreg_last_row")
BASE_SHORT = {"majority_train": "majority", "rule_mid_vs_past_avg": "rule", "logreg_last_row": "logreg"}

ID_FIELDS = ["run_name", "label", "feature_set", "model_size", "train_stride", "seq_len", "seed", "horizon"]
STATUS_FIELDS = ["status", "reason", "n_train", "best_epoch", "stopped_epoch", "best_val_loss"]
MODEL_FIELDS = E.HEADLINE_KEYS + ["ece"]
BASELINE_FIELDS = [f"{BASE_SHORT[b]}_{k}" for b in BASELINES for k in E.HEADLINE_KEYS]
BT_FIELDS = ["threshold", "qualified", "n_trades", "gross_bp", "net_bp", "win_rate", "score"]
CSV_FIELDS = ID_FIELDS + STATUS_FIELDS + [f"model_{k}" for k in MODEL_FIELDS] + BASELINE_FIELDS + BT_FIELDS


def variant_tag(size: str, stride: int, seq_len: int) -> str:
    return f"{size}_s{stride}_L{seq_len}"


def enable_guard():
    """Make every test-split read raise (validation-only script)."""
    T.forbid_test(True)


def read_rows(path: str) -> dict:
    """run_name -> row dict of an existing sweep CSV ({} if there is none)."""
    if not os.path.exists(path):
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != CSV_FIELDS:
            raise SystemExit(f"{path} has a different header than this sweep.py writes; move it away")
        return {r["run_name"]: r for r in reader}


def append_row(path: str, row: dict):
    new = not os.path.exists(path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in CSV_FIELDS})


def train_run(args, label, size, stride, seq_len, seed):
    """Train in-process unless a finished checkpoint exists; stdout goes to a log file."""
    if T.train_is_complete(args.runs_dir, args.models_dir, label, args.feature_set, size, stride, seq_len,
                           seed, args.epochs):
        return
    name = T.run_name(label, args.feature_set, size, stride, seq_len, seed)
    log_file = os.path.join(args.runs_dir, "logs", f"sweep_train_{name}.log")
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    argv = ["--label", label, "--feature-set", args.feature_set, "--model-size", size,
            "--train-stride", str(stride), "--seq-len", str(seq_len), "--seed", str(seed),
            "--epochs", str(args.epochs), "--data-dir", args.data_dir,
            "--models-dir", args.models_dir, "--runs-dir", args.runs_dir]
    with open(log_file, "w", encoding="utf-8") as f, contextlib.redirect_stdout(f):
        T.main(argv)


def evaluate_val(args, label, size, stride, seq_len, seed, ctx) -> dict:
    """Metrics, baselines (cached per label) and the touch backtest on VAL. Returns a flat CSV row + detail."""
    fset = args.feature_set
    X_val = T.load_inputs(args.data_dir, "val", feature_set=fset, seq_len=seq_len)
    model = T.load_model(T.checkpoint_path(args.models_dir, label, fset, size, stride, seq_len, seed),
                         n_features=T.num_features(fset), model_size=size)
    probs = T.predict_probs(model, X_val)
    y_val = ctx["y_val"][label]
    summary = E.summarize(probs.argmax(axis=1).astype(np.int64), y_val, probs)

    row = {f"model_{k}": summary[k] for k in MODEL_FIELDS}
    if label not in ctx["baselines"]:
        X_base = T.load_inputs(args.data_dir, "val", feature_set=fset)
        y_train = T.load_labels(args.data_dir, "train", label)
        preds = E.compute_baselines(args.data_dir, label, fset, X_base, y_train, ctx["rows"], ctx["end_val"])
        ctx["baselines"][label] = {n: E.summarize(p, y_val) for n, p in preds.items()}
    base = ctx["baselines"][label]
    for b in BASELINES:
        for k in E.HEADLINE_KEYS:
            row[f"{BASE_SHORT[b]}_{k}"] = base[b][k]

    hold = label_horizon(label)
    sel = B.val_threshold_selection(probs, ctx["end_val"], ctx["mid"], ctx["seg"], hold, FILL,
                                    ctx["bid"], ctx["ask"])
    st = sel["selected_stats"]
    n_tr = st["n_trades"]
    gross = st.get("gross_mean_bp", float("nan"))
    row.update({
        "threshold": sel["selected_threshold"], "qualified": sel["qualified"], "n_trades": n_tr,
        "gross_bp": gross, "net_bp": gross - 2.0 * COST_FEE_BP_PER_SIDE,
        "win_rate": st.get("gross_win_rate", float("nan")),
        "score": gross if sel["qualified"] else float("nan"),
    })
    detail = {"model": summary, "baselines": base, "val_grid": {str(t): s for t, s in sel["val_grid"].items()},
              "hold": hold, "fill": FILL}
    return row, detail


def fmt(v, spec=".3f"):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return str(v)
    return "nan" if np.isnan(x) else format(x, spec)


def print_table(rows: list):
    done = [r for r in rows if r["status"] == "ok"]
    skipped = [r for r in rows if r["status"] != "ok"]

    def key(r):
        x = float(r["score"]) if r["score"] not in ("", None) else float("nan")
        return (np.isnan(x), -x if not np.isnan(x) else 0.0)

    done.sort(key=key)
    print("\nSweep, validation only, touch fill at hold = horizon, sorted by score (val gross bp/trade)")
    head = (f"{'label':<14}{'variant':<16}{'score':>8}{'trades':>8}{'gross':>8}{'net':>8}{'win%':>7}{'thr':>6}"
            f"{'acc':>7}{'balAcc':>8}{'F1':>7}{'dirP':>7}{'ECE':>7}{'maj':>7}{'ep':>4}")
    print(head)
    for r in done:
        var = variant_tag(r["model_size"], r["train_stride"], r["seq_len"])
        print(f"{r['label']:<14}{var:<16}{fmt(r['score'], '.2f'):>8}{r['n_trades']:>8}{fmt(r['gross_bp'], '.2f'):>8}"
              f"{fmt(r['net_bp'], '.2f'):>8}{fmt(100 * float(r['win_rate']) if r['win_rate'] != '' else 'nan', '.1f'):>7}"
              f"{fmt(r['threshold'], '.2f'):>6}{fmt(r['model_accuracy']):>7}{fmt(r['model_balanced_accuracy']):>8}"
              f"{fmt(r['model_macro_f1']):>7}{fmt(r['model_directional_precision']):>7}{fmt(r['model_ece']):>7}"
              f"{fmt(r['majority_accuracy']):>7}{r['best_epoch']:>4}")
    for r in skipped:
        print(f"skipped {r['run_name']}: {r['reason']}")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Validation-only sweep (never reads test files).")
    p.add_argument("--feature-set", choices=list(FEATURE_SETS), default=DEFAULT_FEATURE_SET)
    p.add_argument("--seed", type=int, default=SEEDS[0])
    p.add_argument("--labels", nargs="+", choices=list(ALL_LABELS), default=list(SWEEP_LABELS))
    p.add_argument("--variants", nargs="+", default=[variant_tag(*v) for v in SWEEP_VARIANTS],
                   help="subset of the variant tags, e.g. base_s1_L100 small_s10_L50")
    p.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    p.add_argument("--data-dir", default=DATA_DIR)
    p.add_argument("--models-dir", default=MODELS_DIR)
    p.add_argument("--runs-dir", default=RUNS_DIR)
    args = p.parse_args(argv)
    known = {variant_tag(*v): v for v in SWEEP_VARIANTS}
    for v in args.variants:
        if v not in known:
            p.error(f"unknown variant {v!r}; choose from {list(known)}")
    args.variant_specs = [known[v] for v in args.variants]
    return args


def main(argv=None):
    args = parse_args(argv)
    was_forbidden = T.FORBID_TEST
    enable_guard()
    try:
        fset, seed = args.feature_set, args.seed
        csv_path = os.path.join(args.runs_dir, f"sweep_{fset}.csv")
        existing = read_rows(csv_path)
        print(f"Sweep (validation only) | feature set {fset} | seed {seed} | {csv_path} | device {T.DEVICE}")

        rows = T.load_rows(args.data_dir)
        ctx = {
            "rows": rows, "mid": rows["mid_price"].astype(np.float64), "seg": rows["segment_id"],
            "bid": rows["bid_price_1"].astype(np.float64), "ask": rows["ask_price_1"].astype(np.float64),
            "end_val": T.load_end_rows(args.data_dir, "val"),
            "y_val": {lab: T.load_labels(args.data_dir, "val", lab) for lab in args.labels},
            "baselines": {},
        }

        for label in args.labels:
            for size, stride, seq_len in args.variant_specs:
                name = T.run_name(label, fset, size, stride, seq_len, seed)
                if name in existing:
                    print(f"skip (row exists): {name}")
                    continue
                row = {"run_name": name, "label": label, "feature_set": fset, "model_size": size,
                       "train_stride": stride, "seq_len": seq_len, "seed": seed, "horizon": label_horizon(label)}
                reason = T.min_class_guard(args.data_dir, label)
                if reason:
                    row.update({"status": "skipped", "reason": reason})
                    print(f"SKIPPED {name}: {reason}")
                else:
                    print(f"run: {name}")
                    train_run(args, label, size, stride, seq_len, seed)
                    with open(T.train_log_path(args.runs_dir, label, fset, size, stride, seq_len, seed),
                              encoding="utf-8") as f:
                        tlog = json.load(f)
                    flat, detail = evaluate_val(args, label, size, stride, seq_len, seed, ctx)
                    row.update(flat)
                    row.update({"status": "ok", "reason": "", "n_train": tlog["n_train_sequences_used"],
                                "best_epoch": tlog["best_epoch"], "stopped_epoch": tlog["stopped_epoch"],
                                "best_val_loss": tlog["best_val_loss"]})
                    T.write_json(os.path.join(args.runs_dir, "sweep", f"{name}_val.json"), {**row, **detail})
                    print(f"  val: acc={row['model_accuracy']:.3f} balAcc={row['model_balanced_accuracy']:.3f} "
                          f"trades={row['n_trades']} gross={fmt(row['gross_bp'], '.2f')} bp "
                          f"net={fmt(row['net_bp'], '.2f')} bp")
                append_row(csv_path, row)
                existing[name] = row

        print_table(list(read_rows(csv_path).values()))
    finally:
        T.forbid_test(was_forbidden)


if __name__ == "__main__":
    main()
