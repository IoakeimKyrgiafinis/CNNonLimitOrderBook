"""
Final test evaluation of ONE chosen configuration, several seeds.

    python final.py --config cost_h300_core3_small_s10_L50 --seeds 0 1 2

--config is a run name without the seed (train.run_name(label, fset, size, stride, seq_len)).
Steps:
  1. train the seeds whose checkpoint / finished run log is missing (same early stopping as train.py;
     stdout goes to RUNS_DIR/logs/final_train_{run name}_seed{seed}.log);
  2. evaluate each seed on TEST once (same metrics as evaluate.py, with baselines);
  3. backtest on TEST with touch fills at hold = the label's horizon, the confidence threshold chosen
     on VAL per seed (backtest.backtest_from_probs).
A label whose TRAIN class share is below config.MIN_CLASS_SHARE is not trained (written as skipped).

Writes RUNS_DIR/final_{config}.json with per-seed results and mean +- std across seeds, and prints the
metric table plus the backtest summary (gross touch bp/trade, net at the maker tier (1 bp/side) and the
retail taker tier (10 bp/side), break-even fee per side, 95% block-bootstrap CI, trades, win rate).
"""

import argparse
import contextlib
import os

import numpy as np

import backtest as B
import evaluate as E
import train as T
from config import (
    DATA_DIR, MODELS_DIR, RUNS_DIR, SEEDS, NUM_EPOCHS, FEE_TIERS_BP, label_horizon, MIN_CLASS_SHARE,
)

FILL = "touch"
BT_KEYS = ["n_trades", "gross_mean_bp", "net_maker_bp", "net_retail_bp", "break_even_fee_bp_per_side",
           "ci95_lo_bp", "ci95_hi_bp", "gross_win_rate"]


def bt_numbers(stats: dict) -> dict:
    """Flat dict of the numbers reported per seed from one trade_stats() result (NaN if there were no trades)."""
    nan = float("nan")
    if stats["n_trades"] == 0:
        return {k: (0 if k == "n_trades" else nan) for k in BT_KEYS}
    tiers = stats["net_mean_bp_by_tier"]
    return {
        "n_trades": stats["n_trades"], "gross_mean_bp": stats["gross_mean_bp"],
        "net_maker_bp": tiers["maker"], "net_retail_bp": tiers["retail_taker"],
        "break_even_fee_bp_per_side": stats["break_even_fee_bp_per_side"],
        "ci95_lo_bp": stats["gross_mean_ci95_bp"][0], "ci95_hi_bp": stats["gross_mean_ci95_bp"][1],
        "gross_win_rate": stats["gross_win_rate"],
    }


def mean_std_over_seeds(per_seed_numbers: list) -> dict:
    return {k: B.mean_std([d[k] for d in per_seed_numbers]) for k in BT_KEYS}


def train_missing(args, cfg, seed):
    if T.train_is_complete(args.runs_dir, args.models_dir, cfg["label"], cfg["feature_set"], cfg["model_size"],
                           cfg["stride"], cfg["seq_len"], seed, args.epochs):
        print(f"seed {seed}: checkpoint exists, not retraining")
        return
    name = T.run_name(cfg["label"], cfg["feature_set"], cfg["model_size"], cfg["stride"], cfg["seq_len"], seed)
    log_file = os.path.join(args.runs_dir, "logs", f"final_train_{name}.log")
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    print(f"seed {seed}: training -> {log_file}")
    argv = ["--label", cfg["label"], "--feature-set", cfg["feature_set"], "--model-size", cfg["model_size"],
            "--train-stride", str(cfg["stride"]), "--seq-len", str(cfg["seq_len"]), "--seed", str(seed),
            "--epochs", str(args.epochs), "--data-dir", args.data_dir,
            "--models-dir", args.models_dir, "--runs-dir", args.runs_dir]
    with open(log_file, "w", encoding="utf-8") as f, contextlib.redirect_stdout(f):
        T.main(argv)


def print_backtest(agg: dict, per_seed: dict, hold: int):
    print(f"\n=== TEST backtest, touch fill, hold {hold} rows, threshold chosen on val per seed "
          f"(mean +- sample std across seeds) ===")
    labels = {"n_trades": ("trades", ".0f"), "gross_mean_bp": ("gross bp/trade", ".2f"),
              "net_maker_bp": (f"net bp/trade @ maker {FEE_TIERS_BP['maker']:g} bp/side", ".2f"),
              "net_retail_bp": (f"net bp/trade @ retail {FEE_TIERS_BP['retail_taker']:g} bp/side", ".2f"),
              "break_even_fee_bp_per_side": ("break-even fee bp/side", ".2f"),
              "ci95_lo_bp": ("95% block-bootstrap CI low (gross bp)", ".2f"),
              "ci95_hi_bp": ("95% block-bootstrap CI high (gross bp)", ".2f"),
              "gross_win_rate": ("win rate %", ".1f")}
    for k, (title, spec) in labels.items():
        scale = 100.0 if k == "gross_win_rate" else 1.0
        a = agg[k]
        print(f"{title:<48}{a['mean'] * scale:>10{spec}}  +- {a['std'] * scale:{spec}}")
    thr = [r["selected_threshold"] for r in per_seed.values()]
    print(f"selected thresholds per seed: {thr}")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train missing seeds, then evaluate and backtest ONE config on test.")
    p.add_argument("--config", required=True, help="run name without seed, e.g. cost_h300_core3_small_s10_L50")
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    p.add_argument("--data-dir", default=DATA_DIR)
    p.add_argument("--models-dir", default=MODELS_DIR)
    p.add_argument("--runs-dir", default=RUNS_DIR)
    p.add_argument("--out", default=None, help="default RUNS_DIR/final_{config}.json")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    cfg = T.parse_run_name(args.config)
    label, fset, size, stride, seq_len = (cfg[k] for k in ("label", "feature_set", "model_size", "stride", "seq_len"))
    out_path = args.out or os.path.join(args.runs_dir, f"final_{args.config}.json")
    results = {"script": "final.py", "config": args.config, **cfg, "seeds": args.seeds, "args": vars(args),
               "git": T.git_state(), "fill": FILL}

    reason = T.min_class_guard(args.data_dir, label)
    if reason:
        print(f"SKIPPED {args.config}: {reason} (min class share {MIN_CLASS_SHARE:.0%})")
        results.update({"status": "skipped", "reason": reason})
        T.write_json(out_path, results)
        return results

    print(f"Final | {args.config} | seeds {args.seeds} | device {T.DEVICE}")
    for seed in args.seeds:
        train_missing(args, cfg, seed)

    hold = label_horizon(label)
    rows = T.load_rows(args.data_dir)
    mid, seg = rows["mid_price"].astype(np.float64), rows["segment_id"]
    bid, ask = rows["bid_price_1"].astype(np.float64), rows["ask_price_1"].astype(np.float64)
    X_val = T.load_inputs(args.data_dir, "val", feature_set=fset, seq_len=seq_len)
    end_val = T.load_end_rows(args.data_dir, "val")
    X_test = T.load_inputs(args.data_dir, "test", feature_set=fset, seq_len=seq_len)
    end_test = T.load_end_rows(args.data_dir, "test")
    y_test = T.load_labels(args.data_dir, "test", label)
    y_train = T.load_labels(args.data_dir, "train", label)
    print(f"val {len(end_val):,} | test {len(end_test):,} sequences | hold {hold} rows")

    per_seed, summaries, bt_nums = {}, [], []
    for seed in args.seeds:
        model = T.load_model(T.checkpoint_path(args.models_dir, label, fset, size, stride, seq_len, seed),
                             n_features=T.num_features(fset), model_size=size)
        probs_val = T.predict_probs(model, X_val)
        probs_test = T.predict_probs(model, X_test)
        summary = E.summarize(probs_test.argmax(axis=1).astype(np.int64), y_test, probs_test)
        bt = B.backtest_from_probs(probs_val, end_val, probs_test, end_test, mid, seg, FILL, bid, ask, (hold,))
        stats = bt["test_selected"][hold]
        nums = bt_numbers(stats)
        per_seed[str(seed)] = {"metrics": summary, "backtest": {
            "selected_threshold": bt["selected_threshold"], "selection_qualified": bt["selection_qualified"],
            "val_grid": bt["val_grid"], "test_stats": stats, "numbers": nums}}
        summaries.append(summary)
        bt_nums.append(nums)
        E.print_summary(f"model, seed {seed} (test)", summary)

    base = E.compute_baselines(args.data_dir, label, fset, X_test, y_train, rows, end_test)
    baselines = {name: E.summarize(p, y_test) for name, p in base.items()}
    agg = E.aggregate_summaries(summaries)
    bt_agg = mean_std_over_seeds(bt_nums)

    table = {f"model (mean of {len(summaries)})": agg}
    table.update(baselines)
    E.print_compact_table(f"TEST metrics, {args.config}", table)
    print("model metrics, mean +- std over seeds: " + "  ".join(
        f"{k}={agg[k]['mean']:.3f}+-{agg[k]['std']:.3f}" for k in E.HEADLINE_KEYS + ["ece"]))
    print_backtest(bt_agg, {s: v["backtest"] for s, v in per_seed.items()}, hold)

    results.update({"status": "ok", "hold": hold, "n_test": int(len(y_test)),
                    "manifest": T.manifest_info(args.data_dir), "per_seed": per_seed,
                    "metrics_aggregate": agg, "baselines": baselines, "backtest_aggregate": bt_agg})
    T.write_json(out_path, results)
    print(f"\nWrote {out_path}")
    return results


if __name__ == "__main__":
    main()
