"""
Evaluates the saved checkpoints (one per seed) on a split, next to baselines.

    python evaluate.py --label cost_h300 --feature-set core3 --model-size small --train-stride 10 \
                       --seq-len 50 --split test

(--label-mode is an alias of --label; the run flags are the same as train.py's.)

Per seed: accuracy, balanced accuracy, macro-F1, precision / recall of UP and DOWN, directional
precision (among UP/DOWN predictions whose true label is not FLAT, the share with the right
direction), confusion matrix (rows = true), per-class precision/recall/F1, prediction distribution,
and for the model a calibration table (10 equal-width bins of the max probability: count, mean
confidence, accuracy) with the expected calibration error (ECE). Then mean +- std across seeds, and
three baselines on the same split:
  (a) majority class of the TRAIN labels
  (b) no-model rule on the decision row: r = (mid - past_avg_mid) / past_avg_mid,
      UP if r > LABEL_THRESHOLD, DOWN if r < -LABEL_THRESHOLD, else FLAT
  (c) multinomial logistic regression on the last row's features of each sequence
      (the same feature subset as the model), fit on (a subsample of) train

Prints a compact table with the headline columns side by side for model / majority / rule / logreg.
Writes RUNS_DIR/eval_{run name without seed}_{split}.json (or --out).
"""

import argparse
import os

import numpy as np

from config import (
    DATA_DIR, MODELS_DIR, RUNS_DIR, SEEDS, LABEL_THRESHOLD, FEATURE_SETS, DEFAULT_FEATURE_SET,
)
import train as T
from train import CLASS_NAMES, NUM_CLASSES

LR_MAX_TRAIN = 200_000   # at most this many train sequences for the logistic regression
LR_SUBSAMPLE_SEED = 0
CALIBRATION_BINS = 10
DOWN, FLAT, UP = 0, 1, 2
HEADLINE_KEYS = ["accuracy", "balanced_accuracy", "macro_f1", "precision_up", "recall_up",
                 "precision_down", "recall_down", "directional_precision"]


# Metrics

def confusion_matrix(preds: np.ndarray, labels: np.ndarray, num_classes: int = NUM_CLASSES) -> np.ndarray:
    """Rows = true label, columns = predicted label."""
    idx = labels.astype(np.int64) * num_classes + preds.astype(np.int64)
    return np.bincount(idx, minlength=num_classes * num_classes).reshape(num_classes, num_classes)


def per_class_metrics(cm: np.ndarray) -> list:
    out = []
    for i, name in enumerate(CLASS_NAMES):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum()) - tp
        fn = int(cm[i, :].sum()) - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        out.append({"class": name, "precision": precision, "recall": recall, "f1": f1,
                    "support": int(cm[i, :].sum())})
    return out


def directional_precision(preds: np.ndarray, labels: np.ndarray) -> float:
    """Among UP/DOWN predictions whose true label is not FLAT, the share predicted in the right direction."""
    preds = np.asarray(preds)
    labels = np.asarray(labels)
    m = ((preds == UP) | (preds == DOWN)) & (labels != FLAT)
    return float((preds[m] == labels[m]).mean()) if m.any() else float("nan")


def calibration(probs: np.ndarray, labels: np.ndarray, n_bins: int = CALIBRATION_BINS) -> dict:
    """
    Reliability table of the top-class probability: n_bins equal-width bins on [0, 1] (the last one
    closed), per bin count, mean confidence and accuracy of the argmax prediction, and
    ECE = sum_b (count_b / n) * |accuracy_b - confidence_b|.
    """
    probs = np.asarray(probs, dtype=np.float64)
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == np.asarray(labels)).astype(np.float64)
    b = np.minimum((conf * n_bins).astype(np.int64), n_bins - 1)
    n = len(conf)
    bins, ece = [], 0.0
    for i in range(n_bins):
        m = b == i
        c = int(m.sum())
        row = {"bin_lo": i / n_bins, "bin_hi": (i + 1) / n_bins, "count": c,
               "mean_confidence": float(conf[m].mean()) if c else None,
               "accuracy": float(correct[m].mean()) if c else None}
        if c:
            ece += c / n * abs(row["accuracy"] - row["mean_confidence"])
        bins.append(row)
    return {"bins": bins, "ece": float(ece) if n else float("nan")}


def summarize(preds: np.ndarray, labels: np.ndarray, probs: np.ndarray = None) -> dict:
    preds = np.asarray(preds).astype(np.int64)
    labels = np.asarray(labels).astype(np.int64)
    cm = confusion_matrix(preds, labels)
    counts = np.bincount(preds, minlength=NUM_CLASSES)
    pc = per_class_metrics(cm)
    recalls = [m["recall"] for m in pc if m["support"] > 0]
    out = {
        "accuracy": float((preds == labels).mean()),
        "balanced_accuracy": float(np.mean(recalls)) if recalls else float("nan"),
        "macro_f1": float(np.mean([m["f1"] for m in pc])),
        "precision_up": pc[UP]["precision"], "recall_up": pc[UP]["recall"],
        "precision_down": pc[DOWN]["precision"], "recall_down": pc[DOWN]["recall"],
        "directional_precision": directional_precision(preds, labels),
        "confusion_matrix": cm.tolist(),
        "per_class": pc,
        "pred_distribution": (counts / max(counts.sum(), 1)).tolist(),
    }
    if probs is not None:
        cal = calibration(probs, labels)
        out["ece"] = cal["ece"]
        out["calibration"] = cal["bins"]
    return out


def aggregate_summaries(summaries: list) -> dict:
    """{metric: {"mean", "std" (sample), "n"}} over the scalar headline metrics (and ece) of several summaries."""
    out = {}
    for k in HEADLINE_KEYS + ["ece"]:
        v = np.array([s[k] for s in summaries if k in s and s[k] is not None], dtype=np.float64)
        v = v[~np.isnan(v)]
        out[k] = {"mean": float(v.mean()) if len(v) else float("nan"),
                  "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "n": int(len(v))}
    return out


def print_compact_table(title: str, rows: dict):
    """rows: {name: summary dict or {metric: {'mean','std'}} aggregate}. One line per method, columns side by side."""
    cols = HEADLINE_KEYS + ["ece"]
    heads = ["acc", "balAcc", "macroF1", "P(up)", "R(up)", "P(down)", "R(down)", "dirPrec", "ECE"]
    print(f"\n=== {title} ===")
    print(f"{'method':<24}" + "".join(f"{h:>9}" for h in heads))
    for name, s in rows.items():
        cells = []
        for k in cols:
            v = s.get(k)
            if isinstance(v, dict):
                v = v["mean"]
            cells.append(f"{'n/a':>9}" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:>9.3f}")
        print(f"{name:<24}" + "".join(cells))


def print_calibration(cal_bins: list, ece: float):
    print(f"calibration (ECE = {ece:.4f}):  bin        count   mean conf   accuracy")
    for b in cal_bins:
        if b["count"]:
            print(f"                        [{b['bin_lo']:.1f},{b['bin_hi']:.1f}) {b['count']:>8,}   "
                  f"{b['mean_confidence']:>8.3f}   {b['accuracy']:>8.3f}")


def print_summary(title: str, s: dict):
    print(f"\n=== {title} ===")
    print(f"accuracy: {s['accuracy']:.4f}  balanced accuracy: {s['balanced_accuracy']:.4f}  "
          f"macro-F1: {s['macro_f1']:.4f}  directional precision: {s['directional_precision']:.4f}")
    print("confusion matrix (rows=true, cols=predicted)")
    print("        " + "".join(f"{n:>10}" for n in CLASS_NAMES))
    for i, name in enumerate(CLASS_NAMES):
        print(f"{name:>8}" + "".join(f"{v:>10,}" for v in s["confusion_matrix"][i]))
    print(f"{'class':<8}{'precision':>12}{'recall':>12}{'f1':>12}{'support':>12}")
    for m in s["per_class"]:
        print(f"{m['class']:<8}{m['precision']:>12.3f}{m['recall']:>12.3f}{m['f1']:>12.3f}{m['support']:>12,}")
    dist = s["pred_distribution"]
    print("predicted share: " + "  ".join(f"{n}={dist[i]:.1%}" for i, n in enumerate(CLASS_NAMES)))
    if "calibration" in s:
        print_calibration(s["calibration"], s["ece"])


# Baselines

def baseline_majority(y_train: np.ndarray, n: int) -> np.ndarray:
    return np.full(n, int(np.bincount(y_train, minlength=NUM_CLASSES).argmax()), dtype=np.int64)


def baseline_rule(mid: np.ndarray, past_avg: np.ndarray, end_row: np.ndarray) -> np.ndarray:
    """mid / past_avg at the decision row; NaN past_avg compares False both ways -> FLAT."""
    m = mid[end_row]
    pa = past_avg[end_row]
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (m - pa) / pa
        preds = np.ones(len(end_row), dtype=np.int64)
        preds[r > LABEL_THRESHOLD] = 2
        preds[r < -LABEL_THRESHOLD] = 0
    return preds


def baseline_logreg(data_dir: str, label_mode: str, X_split: np.ndarray, y_train: np.ndarray,
                    feature_set: str = DEFAULT_FEATURE_SET) -> np.ndarray:
    """X_split must already be restricted to feature_set (as returned by T.load_inputs(..., feature_set=))."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    X_train = T.load_inputs(data_dir, "train", mmap=True)
    n_train = len(X_train)
    if n_train > LR_MAX_TRAIN:
        rng = np.random.default_rng(LR_SUBSAMPLE_SEED)
        idx = np.sort(rng.choice(n_train, size=LR_MAX_TRAIN, replace=False))
    else:
        idx = np.arange(n_train)
    fidx = T.feature_indices(feature_set)
    Xf = np.asarray(X_train[idx, -1, :], dtype=np.float64)[:, fidx]
    yf = y_train[idx]

    scaler = StandardScaler().fit(Xf)
    clf = LogisticRegression(class_weight="balanced", max_iter=1000)
    clf.fit(scaler.transform(Xf), yf)
    return clf.predict(scaler.transform(np.asarray(X_split[:, -1, :], dtype=np.float64))).astype(np.int64)


def compute_baselines(data_dir: str, label: str, fset: str, X: np.ndarray, y_train: np.ndarray,
                      rows: dict, end_row: np.ndarray) -> dict:
    """name -> predictions on the split whose inputs are X / decision rows are end_row."""
    return {
        "majority_train": baseline_majority(y_train, len(X)),
        "rule_mid_vs_past_avg": baseline_rule(rows["mid_price"], rows["past_avg_mid"], end_row),
        "logreg_last_row": baseline_logreg(data_dir, label, X, y_train, fset),
    }


# Entry point

def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Evaluate checkpoints on a split, with baselines.")
    T.add_run_args(p)
    p.add_argument("--split", choices=["train", "val", "test"], default="test")
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--data-dir", default=DATA_DIR)
    p.add_argument("--models-dir", default=MODELS_DIR)
    p.add_argument("--runs-dir", default=RUNS_DIR)
    p.add_argument("--out", default=None, help="JSON output path (default RUNS_DIR/eval_{run name}_{split}.json)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    mode, split, fset = args.label, args.split, args.feature_set
    size, stride, seq_len = args.model_size, args.train_stride, args.seq_len
    cfg_name = T.run_name(mode, fset, size, stride, seq_len)
    out_path = args.out or os.path.join(args.runs_dir, f"eval_{cfg_name}_{split}.json")

    print(f"Device: {T.DEVICE} | run: {cfg_name} | split: {split} | seeds: {args.seeds}")
    X = T.load_inputs(args.data_dir, split, feature_set=fset, seq_len=seq_len)
    y = T.load_labels(args.data_dir, split, mode)
    end_row = T.load_end_rows(args.data_dir, split)
    rows = T.load_rows(args.data_dir)
    y_train = T.load_labels(args.data_dir, "train", mode)
    print(f"{split}: {len(y):,} sequences; true label shares "
          + "  ".join(f"{n}={c / len(y):.1%}" for n, c in zip(CLASS_NAMES, np.bincount(y, minlength=NUM_CLASSES))))

    results = {
        "script": "evaluate.py",
        "run_name": cfg_name, "label": mode, "label_mode": mode, "feature_set": fset,
        "feature_names": FEATURE_SETS[fset], "model_size": size, "train_stride": stride,
        "seq_len": seq_len, "split": split, "seeds": args.seeds, "args": vars(args),
        "git": T.git_state(), "manifest": T.manifest_info(args.data_dir),
        "scaler": T.scaler_info(args.data_dir),
        "n_sequences": int(len(y)),
        "true_label_counts": np.bincount(y, minlength=NUM_CLASSES).tolist(),
        "per_seed": {}, "baselines": {},
    }

    summaries = []
    for seed in args.seeds:
        path = T.checkpoint_path(args.models_dir, mode, fset, size, stride, seq_len, seed)
        model = T.load_model(path, n_features=T.num_features(fset), model_size=size)
        probs = T.predict_probs(model, X)
        s = summarize(probs.argmax(axis=1).astype(np.int64), y, probs)
        s["checkpoint"] = path
        results["per_seed"][str(seed)] = s
        summaries.append(s)
        print_summary(f"model, seed {seed}", s)

    agg = aggregate_summaries(summaries)
    accs = np.array([s["accuracy"] for s in summaries])
    results["model_accuracy_mean"] = agg["accuracy"]["mean"]
    results["model_accuracy_std"] = agg["accuracy"]["std"]
    results["model_aggregate"] = agg

    base = compute_baselines(args.data_dir, mode, fset, X, y_train, rows, end_row)
    for name, preds in base.items():
        results["baselines"][name] = summarize(preds, y)
        print_summary(f"baseline: {name}", results["baselines"][name])

    table = {f"model (mean of {len(accs)})": agg}
    table.update({name: results["baselines"][name] for name in base})
    print_compact_table(f"Summary ({split}, {cfg_name})", table)
    print(f"model accuracy mean +- sample std: {agg['accuracy']['mean']:.4f} +- {agg['accuracy']['std']:.4f}")

    T.write_json(out_path, results)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
