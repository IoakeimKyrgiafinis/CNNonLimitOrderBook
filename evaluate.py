"""
Evaluates the saved checkpoints (one per seed) on a split, next to baselines.

    python evaluate.py --label-mode smoothed --feature-set core3 --split test

Per seed: accuracy, confusion matrix (rows = true), per-class precision/recall/F1,
prediction distribution. Then mean +- std of accuracy across seeds, and three
baselines on the same split:
  (a) majority class of the TRAIN labels
  (b) no-model rule on the decision row: r = (mid - past_avg_mid) / past_avg_mid,
      UP if r > LABEL_THRESHOLD, DOWN if r < -LABEL_THRESHOLD, else FLAT
  (c) multinomial logistic regression on the last row's features of each sequence
      (the same feature subset as the model), fit on (a subsample of) train

Writes RUNS_DIR/eval_{mode}_{fset}_{split}.json (or --out).
"""

import argparse
import os

import numpy as np

from config import (
    DATA_DIR, MODELS_DIR, RUNS_DIR, SEEDS, LABEL_MODES, DEFAULT_LABEL_MODE, LABEL_THRESHOLD,
    FEATURE_SETS, DEFAULT_FEATURE_SET,
)
import train as T
from train import CLASS_NAMES, NUM_CLASSES

LR_MAX_TRAIN = 200_000   # at most this many train sequences for the logistic regression
LR_SUBSAMPLE_SEED = 0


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


def summarize(preds: np.ndarray, labels: np.ndarray) -> dict:
    cm = confusion_matrix(preds, labels)
    counts = np.bincount(preds, minlength=NUM_CLASSES)
    return {
        "accuracy": float((preds == labels).mean()),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class_metrics(cm),
        "pred_distribution": (counts / max(counts.sum(), 1)).tolist(),
    }


def print_summary(title: str, s: dict):
    print(f"\n=== {title} ===")
    print(f"accuracy: {s['accuracy']:.4f}")
    print("confusion matrix (rows=true, cols=predicted)")
    print("        " + "".join(f"{n:>10}" for n in CLASS_NAMES))
    for i, name in enumerate(CLASS_NAMES):
        print(f"{name:>8}" + "".join(f"{v:>10,}" for v in s["confusion_matrix"][i]))
    print(f"{'class':<8}{'precision':>12}{'recall':>12}{'f1':>12}{'support':>12}")
    for m in s["per_class"]:
        print(f"{m['class']:<8}{m['precision']:>12.3f}{m['recall']:>12.3f}{m['f1']:>12.3f}{m['support']:>12,}")
    dist = s["pred_distribution"]
    print("predicted share: " + "  ".join(f"{n}={dist[i]:.1%}" for i, n in enumerate(CLASS_NAMES)))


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


# Entry point

def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Evaluate checkpoints on a split, with baselines.")
    p.add_argument("--label-mode", choices=list(LABEL_MODES), default=DEFAULT_LABEL_MODE)
    p.add_argument("--feature-set", choices=list(FEATURE_SETS), default=DEFAULT_FEATURE_SET)
    p.add_argument("--split", choices=["train", "val", "test"], default="test")
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--data-dir", default=DATA_DIR)
    p.add_argument("--models-dir", default=MODELS_DIR)
    p.add_argument("--runs-dir", default=RUNS_DIR)
    p.add_argument("--out", default=None, help="JSON output path (default RUNS_DIR/eval_{mode}_{fset}_{split}.json)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    mode, split, fset = args.label_mode, args.split, args.feature_set
    out_path = args.out or os.path.join(args.runs_dir, f"eval_{mode}_{fset}_{split}.json")

    print(f"Device: {T.DEVICE} | label mode: {mode} | feature set: {fset} | split: {split} | seeds: {args.seeds}")
    X = T.load_inputs(args.data_dir, split, feature_set=fset)
    y = T.load_labels(args.data_dir, split, mode)
    end_row = T.load_end_rows(args.data_dir, split)
    rows = T.load_rows(args.data_dir)
    y_train = T.load_labels(args.data_dir, "train", mode)
    print(f"{split}: {len(y):,} sequences; true label shares "
          + "  ".join(f"{n}={c / len(y):.1%}" for n, c in zip(CLASS_NAMES, np.bincount(y, minlength=NUM_CLASSES))))

    results = {
        "script": "evaluate.py",
        "label_mode": mode, "feature_set": fset, "feature_names": FEATURE_SETS[fset],
        "split": split, "seeds": args.seeds, "args": vars(args),
        "git": T.git_state(), "manifest": T.manifest_info(args.data_dir),
        "scaler": T.scaler_info(args.data_dir),
        "n_sequences": int(len(y)),
        "true_label_counts": np.bincount(y, minlength=NUM_CLASSES).tolist(),
        "per_seed": {}, "baselines": {},
    }

    accs = []
    for seed in args.seeds:
        path = T.checkpoint_path(args.models_dir, mode, fset, seed)
        model = T.load_model(path, n_features=T.num_features(fset))
        probs = T.predict_probs(model, X)
        s = summarize(probs.argmax(axis=1).astype(np.int64), y)
        s["checkpoint"] = path
        results["per_seed"][str(seed)] = s
        accs.append(s["accuracy"])
        print_summary(f"model, seed {seed}", s)

    accs = np.array(accs)
    std = float(accs.std(ddof=1)) if len(accs) > 1 else 0.0
    results["model_accuracy_mean"] = float(accs.mean())
    results["model_accuracy_std"] = std

    base = {
        "majority_train": baseline_majority(y_train, len(y)),
        "rule_mid_vs_past_avg": baseline_rule(rows["mid_price"], rows["past_avg_mid"], end_row),
        "logreg_last_row": baseline_logreg(args.data_dir, mode, X, y_train, fset),
    }
    for name, preds in base.items():
        results["baselines"][name] = summarize(preds, y)
        print_summary(f"baseline: {name}", results["baselines"][name])

    print(f"\n=== Summary ({split}, label mode {mode}, feature set {fset}) ===")
    print(f"{'method':<28}{'accuracy':>10}")
    print(f"{'model (mean +- sample std)':<28}{accs.mean():>10.4f}  +- {std:.4f}  (n={len(accs)} seeds)")
    for name in base:
        print(f"{name:<28}{results['baselines'][name]['accuracy']:>10.4f}")

    T.write_json(out_path, results)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
