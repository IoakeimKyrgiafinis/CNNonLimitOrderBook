"""
Trains LOBTransformer on the exported sequences.

Only the train and val splits are ever loaded here; the test split is
read by evaluate.py and backtest.py.

    python train.py --label cost_h300 --feature-set core3 --model-size small --train-stride 10 \
                    --seq-len 50 --seed 0

--label (alias --label-mode) is one of config.ALL_LABELS: smoothed, from_mid, from_mid_h{50,300,600},
cost_h{50,300,600}. Overfitting options: --train-stride N (every N-th TRAIN sequence only; val/test
untouched), --model-size {base,small} (config.MODEL_SIZES), --seq-len {100,50} (last seq_len rows of
each stored window). All of them are part of the run name (run_name()), checkpoint and log file names.

The stored sequences are already standardised with train-only statistics
(data/scaler.json, written by export_sequences.py); --feature-set picks a subset
of the stored feature columns (config.FEATURE_SETS).

Training stops early when the val loss has not improved for EARLY_STOP_PATIENCE
epochs; the checkpoint is always the best-val-loss epoch.

Writes
    MODELS_DIR/{label}_{fset}_{size}_s{stride}_L{seqlen}_seed{seed}.pt   best-val-loss checkpoint (state_dict)
    RUNS_DIR/train_{label}_{fset}_{size}_s{stride}_L{seqlen}_seed{seed}.json
                                                    run log (config, args, git state, feature set,
                                                    scaler, data manifest, class counts, per-epoch
                                                    history, stopped_epoch)
"""

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import config
from config import (
    DATA_DIR, MODELS_DIR, RUNS_DIR, SEEDS, TRAIN_BATCH_SIZE, NUM_EPOCHS,
    LEARNING_RATE, WEIGHT_DECAY, LABEL_MODES, DEFAULT_LABEL_MODE,
    FEATURE_COLUMNS, FEATURE_SETS, DEFAULT_FEATURE_SET, EARLY_STOP_PATIENCE,
    ALL_LABELS, MODEL_SIZES, DEFAULT_MODEL_SIZE, SEQ_LEN, SEQ_LEN_CHOICES, DEFAULT_TRAIN_STRIDE,
    MIN_CLASS_SHARE,
)
from model import LOBTransformer

# Use nvidia gpu for training
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = ["DOWN", "FLAT", "UP"]
NUM_CLASSES = 3


# Paths, labels, data

def feature_indices(feature_set: str) -> list:
    """Column indices of FEATURE_SETS[feature_set] inside the stored arrays (FEATURE_COLUMNS order)."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"feature_set must be one of {list(FEATURE_SETS)}, got {feature_set!r}")
    return [FEATURE_COLUMNS.index(c) for c in FEATURE_SETS[feature_set]]


def num_features(feature_set: str) -> int:
    return len(FEATURE_SETS[feature_set])


# Set True by sweep.py: the sweep is validation-only, so any attempt to read a test file raises.
FORBID_TEST = False


def forbid_test(on: bool = True):
    global FORBID_TEST
    FORBID_TEST = bool(on)


def _guard_split(split: str):
    if FORBID_TEST and split == "test":
        raise RuntimeError("test split is forbidden here (validation-only run: sweep.py)")


def run_name(label: str, feature_set: str, model_size: str = DEFAULT_MODEL_SIZE,
             stride: int = DEFAULT_TRAIN_STRIDE, seq_len: int = SEQ_LEN, seed: int = None) -> str:
    """
    The single place that builds a run's name: {label}_{fset}_{size}_s{stride}_L{seqlen}[_seed{seed}].
    Without a seed it names the configuration (final.py --config); with one, checkpoints and logs.
    """
    name = f"{label}_{feature_set}_{model_size}_s{stride}_L{seq_len}"
    return name if seed is None else f"{name}_seed{seed}"


_RUN_NAME_RE = re.compile(r"^(?P<label>.+)_(?P<fset>[A-Za-z0-9]+)_(?P<size>[A-Za-z0-9]+)_s(?P<stride>\d+)_L(?P<seq_len>\d+)$")


def parse_run_name(name: str) -> dict:
    """Inverse of run_name() for a configuration name (no seed); validates every part."""
    m = _RUN_NAME_RE.match(name)
    if not m:
        raise ValueError(f"not a run configuration name (no seed): {name!r}")
    d = {"label": m["label"], "feature_set": m["fset"], "model_size": m["size"],
         "stride": int(m["stride"]), "seq_len": int(m["seq_len"])}
    if d["label"] not in ALL_LABELS:
        raise ValueError(f"unknown label {d['label']!r} in {name!r}")
    if d["feature_set"] not in FEATURE_SETS:
        raise ValueError(f"unknown feature set {d['feature_set']!r} in {name!r}")
    if d["model_size"] not in MODEL_SIZES:
        raise ValueError(f"unknown model size {d['model_size']!r} in {name!r}")
    if d["stride"] < 1 or d["seq_len"] not in SEQ_LEN_CHOICES:
        raise ValueError(f"bad stride / seq_len in {name!r}")
    return d


def checkpoint_path(models_dir: str, label: str, feature_set: str, model_size: str,
                    stride: int, seq_len: int, seed: int) -> str:
    return os.path.join(models_dir, run_name(label, feature_set, model_size, stride, seq_len, seed) + ".pt")


def train_log_path(runs_dir: str, label: str, feature_set: str, model_size: str,
                   stride: int, seq_len: int, seed: int) -> str:
    return os.path.join(runs_dir, "train_" + run_name(label, feature_set, model_size, stride, seq_len, seed) + ".json")


def feature_indices(feature_set: str) -> list:
    """Column indices of FEATURE_SETS[feature_set] inside the stored arrays (FEATURE_COLUMNS order)."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"feature_set must be one of {list(FEATURE_SETS)}, got {feature_set!r}")
    return [FEATURE_COLUMNS.index(c) for c in FEATURE_SETS[feature_set]]


def num_features(feature_set: str) -> int:
    return len(FEATURE_SETS[feature_set])


def load_labels(data_dir: str, split: str, label: str) -> np.ndarray:
    _guard_split(split)
    return np.load(os.path.join(data_dir, f"y_{split}_{label}.npy"))


def slice_sequences(X: np.ndarray, feature_set: str = None, seq_len: int = None, stride: int = 1) -> np.ndarray:
    """
    X [n, L, F] -> every `stride`-th sequence (axis 0), the last `seq_len` rows (axis 1), the columns of
    feature_set (axis 2). Returns X itself if nothing is sliced, otherwise a C-contiguous copy.
    """
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    L = X.shape[1]
    if seq_len is not None and not (1 <= seq_len <= L):
        raise ValueError(f"seq_len must be in 1..{L}, got {seq_len}")
    idx = feature_indices(feature_set) if feature_set is not None else list(range(X.shape[-1]))
    keep_all_cols = idx == list(range(X.shape[-1]))
    if stride == 1 and (seq_len is None or seq_len == L) and keep_all_cols:
        return X
    out = X[::stride]
    if seq_len is not None and seq_len != L:
        out = out[:, L - seq_len:, :]
    if not keep_all_cols:
        out = out[..., idx]
    return np.ascontiguousarray(out)


def load_inputs(data_dir: str, split: str, mmap: bool = False, feature_set: str = None,
                seq_len: int = None, stride: int = 1) -> np.ndarray:
    """
    X_{split}.npy [n, SEQ_LEN, NUM_FEATURES]. Optional slicing (see slice_sequences): only the columns of
    feature_set, only the last seq_len rows of each window, only every stride-th sequence (stride is
    for TRAIN only; callers pass 1 for val/test).
    """
    _guard_split(split)
    sliced = feature_set is not None or seq_len is not None or stride != 1
    X = np.load(os.path.join(data_dir, f"X_{split}.npy"), mmap_mode="r" if (mmap or sliced) else None)
    if not sliced:
        return X
    out = slice_sequences(X, feature_set, seq_len, stride)
    if out is X and not mmap:     # nothing to slice: load fully into memory (writable), as before
        return np.load(os.path.join(data_dir, f"X_{split}.npy"))
    return out


def load_end_rows(data_dir: str, split: str) -> np.ndarray:
    _guard_split(split)
    return np.load(os.path.join(data_dir, f"end_row_{split}.npy"))


def load_rows(data_dir: str) -> dict:
    """rows.npz as a dict of arrays: snapshot_id, mid_price, past_avg_mid, segment_id, bid_price_1, ask_price_1."""
    with np.load(os.path.join(data_dir, "rows.npz")) as z:
        return {k: z[k] for k in z.files}


class LOBDataset(Dataset):
    def __init__(self, split: str, label: str = DEFAULT_LABEL_MODE, data_dir: str = DATA_DIR,
                 feature_set: str = DEFAULT_FEATURE_SET, seq_len: int = None, stride: int = 1):
        _guard_split(split)
        if label not in ALL_LABELS:
            raise ValueError(f"label must be one of {list(ALL_LABELS)}, got {label!r}")
        if split != "train" and stride != 1:
            raise ValueError("stride applies to the train split only")

        self.X = load_inputs(data_dir, split, feature_set=feature_set, seq_len=seq_len, stride=stride)
        self.y = load_labels(data_dir, split, label)[::stride]

        assert len(self.X) == len(self.y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = torch.from_numpy(self.X[idx])
        y = torch.tensor(self.y[idx], dtype=torch.long)
        return x, y


# Inference (used by evaluate.py and backtest.py)

def build_model(n_features: int, model_size: str = DEFAULT_MODEL_SIZE) -> LOBTransformer:
    if model_size not in MODEL_SIZES:
        raise ValueError(f"model_size must be one of {list(MODEL_SIZES)}, got {model_size!r}")
    return LOBTransformer(num_features=n_features, **MODEL_SIZES[model_size])


def load_model(path: str, device=DEVICE, n_features: int = len(FEATURE_COLUMNS),
               model_size: str = DEFAULT_MODEL_SIZE) -> LOBTransformer:
    model = build_model(n_features, model_size).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model


def predict_probs(model, X: np.ndarray, device=DEVICE, batch_size: int = 1024) -> np.ndarray:
    """Softmax probabilities, float32 array (n, 3), in the row order of X."""
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(X[start:start + batch_size])).to(device)
            out.append(torch.softmax(model(xb), dim=1).cpu().numpy())
    if not out:
        return np.zeros((0, NUM_CLASSES), dtype=np.float32)
    return np.concatenate(out, axis=0)


# Reproducibility and run metadata

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int):
    """DataLoader worker_init_fn: derive python/numpy seeds from the torch worker seed."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def git_state() -> dict:
    """Commit hash and dirty flag of the repo this file lives in (None if git is unavailable)."""
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=here, capture_output=True, text=True, check=True
        ).stdout
        return {"commit": commit, "dirty": bool(status.strip())}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest_info(data_dir: str) -> dict:
    """Contents and sha256 of data_dir/manifest.json (None fields if the file is missing)."""
    path = os.path.join(data_dir, "manifest.json")
    if not os.path.exists(path):
        return {"path": path, "sha256": None, "contents": None}
    with open(path, "r", encoding="utf-8") as f:
        contents = json.load(f)
    return {"path": path, "sha256": sha256_file(path), "contents": contents}


def scaler_info(data_dir: str) -> dict:
    """Contents and sha256 of data_dir/scaler.json (None fields if the file is missing)."""
    path = os.path.join(data_dir, "scaler.json")
    if not os.path.exists(path):
        return {"path": path, "sha256": None, "contents": None}
    with open(path, "r", encoding="utf-8") as f:
        contents = json.load(f)
    return {"path": path, "sha256": sha256_file(path), "contents": contents}


def config_snapshot() -> dict:
    keys = [
        "SEQ_LEN", "K_WINDOW", "LABEL_THRESHOLD", "LABEL_MODES", "DEFAULT_LABEL_MODE",
        "HORIZONS", "COST_FEE_BP_PER_SIDE", "PURGE_ROWS", "ALL_LABELS", "MODEL_SIZES",
        "NUM_FEATURES", "FEATURE_COLUMNS", "TRAIN_FRAC", "VAL_FRAC", "SEEDS",
        "TRAIN_BATCH_SIZE", "NUM_EPOCHS", "LEARNING_RATE", "WEIGHT_DECAY",
        "FEE_RATE", "FEE_TIERS_BP", "CONFIDENCE_GRID", "MIN_TRADES_FOR_SELECTION",
        "HOLD_PERIODS", "FEATURE_SETS", "DEFAULT_FEATURE_SET", "EARLY_STOP_PATIENCE",
        "FILL_MODES", "DEFAULT_FILL",
    ]
    return {k: getattr(config, k) for k in keys}


def write_json(path: str, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (tuple, set)):
        return list(o)
    raise TypeError(f"not JSON serializable: {type(o)}")


# Class weights

def compute_class_weights(y: np.ndarray, num_classes: int = 3, smoothing: float = 0.3) -> torch.Tensor:
    counts = np.bincount(y, minlength=num_classes).astype(np.float32)
    total = counts.sum()
    weights = (total / (num_classes * counts)) ** smoothing
    return torch.tensor(weights, dtype=torch.float32)


# Train / eval loops

def run_epoch(model, loader, criterion, optimizer=None):
    is_training = optimizer is not None
    model.train() if is_training else model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad() if is_training else torch.no_grad()

    with context:
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)

            if is_training:
                optimizer.zero_grad()

            logits = model(X_batch)
            loss = criterion(logits, y_batch)

            if is_training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            batch_size = X_batch.size(0)
            total_loss += loss.item() * batch_size

            preds = logits.argmax(dim=1)
            correct += (preds == y_batch).sum().item()
            total += batch_size

    avg_loss = total_loss / total
    accuracy = correct / total

    return avg_loss, accuracy


# Entry point

def add_run_args(p: argparse.ArgumentParser):
    """Flags that identify a run (shared by train / evaluate / backtest)."""
    p.add_argument("--label", "--label-mode", dest="label", choices=list(ALL_LABELS),
                   default=DEFAULT_LABEL_MODE, help="--label-mode is an alias")
    p.add_argument("--feature-set", choices=list(FEATURE_SETS), default=DEFAULT_FEATURE_SET)
    p.add_argument("--model-size", choices=list(MODEL_SIZES), default=DEFAULT_MODEL_SIZE)
    p.add_argument("--train-stride", type=int, default=DEFAULT_TRAIN_STRIDE,
                   help="use every N-th training sequence only (val/test untouched)")
    p.add_argument("--seq-len", type=int, choices=list(SEQ_LEN_CHOICES), default=SEQ_LEN,
                   help="use only the last seq_len rows of each stored window")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train LOBTransformer (train/val splits only).")
    add_run_args(p)
    p.add_argument("--seed", type=int, default=SEEDS[0])
    p.add_argument("--data-dir", default=DATA_DIR)
    p.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    p.add_argument("--models-dir", default=MODELS_DIR, help="where checkpoints are written")
    p.add_argument("--runs-dir", default=RUNS_DIR, help="where run logs are written")
    args = p.parse_args(argv)
    if args.train_stride < 1:
        p.error("--train-stride must be >= 1")
    return args


def min_class_guard(data_dir: str, label: str):
    """
    None if every class has at least MIN_CLASS_SHARE of the TRAIN labels, else a reason string such as
    '<2% class in train (UP=1.69%)'. sweep.py and final.py do not train a label that fails this.
    """
    y = load_labels(data_dir, "train", label)
    share = np.bincount(y, minlength=NUM_CLASSES) / max(len(y), 1)
    bad = [f"{CLASS_NAMES[i]}={100 * share[i]:.2f}%" for i in range(NUM_CLASSES) if share[i] < MIN_CLASS_SHARE]
    return f"<{MIN_CLASS_SHARE:.0%} class in train ({', '.join(bad)})" if bad else None


def train_is_complete(runs_dir: str, models_dir: str, label: str, fset: str, size: str, stride: int,
                      seq_len: int, seed: int, epochs: int) -> bool:
    """True if the checkpoint and run log exist and the run finished (early stop or all epochs)."""
    ckpt = checkpoint_path(models_dir, label, fset, size, stride, seq_len, seed)
    log = train_log_path(runs_dir, label, fset, size, stride, seq_len, seed)
    if not (os.path.exists(ckpt) and os.path.exists(log)):
        return False
    try:
        with open(log, "r", encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError):
        return False
    return bool(d.get("early_stopped")) or (d.get("stopped_epoch") or 0) >= epochs


def main(argv=None):
    args = parse_args(argv)
    mode, seed, fset = args.label, args.seed, args.feature_set
    size, stride, seq_len = args.model_size, args.train_stride, args.seq_len
    name = run_name(mode, fset, size, stride, seq_len, seed)

    set_seed(seed)
    gen = torch.Generator()
    gen.manual_seed(seed)

    ckpt_path = checkpoint_path(args.models_dir, mode, fset, size, stride, seq_len, seed)
    log_path = train_log_path(args.runs_dir, mode, fset, size, stride, seq_len, seed)
    os.makedirs(args.models_dir, exist_ok=True)

    print(f"Device: {DEVICE} | run: {name} | feature set: {fset} {FEATURE_SETS[fset]}")

    print("\nLoading datasets (train, val)...")
    train_ds = LOBDataset("train", mode, args.data_dir, fset, seq_len=seq_len, stride=stride)
    val_ds   = LOBDataset("val", mode, args.data_dir, fset, seq_len=seq_len)

    print(f"  train: {len(train_ds):,} sequences (every {stride}-th)")
    print(f"  val:   {len(val_ds):,} sequences")

    train_loader = DataLoader(
        train_ds, batch_size=TRAIN_BATCH_SIZE, shuffle=True,
        generator=gen, worker_init_fn=seed_worker,
    )
    val_loader = DataLoader(
        val_ds, batch_size=TRAIN_BATCH_SIZE, shuffle=False,
        worker_init_fn=seed_worker,
    )

    class_counts = {
        "train": np.bincount(train_ds.y, minlength=NUM_CLASSES).tolist(),
        "val":   np.bincount(val_ds.y, minlength=NUM_CLASSES).tolist(),
    }

    print("\nComputing class weights from training labels...")
    class_weights = compute_class_weights(train_ds.y).to(DEVICE)
    print(f"  weights (DOWN, FLAT, UP): {class_weights.tolist()}")

    print("\nBuilding model...")
    model = build_model(num_features(fset), size).to(DEVICE)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"  parameters: {num_params:,}")

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )

    log = {
        "script": "train.py",
        "run_name": name,
        "label": mode,
        "label_mode": mode,
        "model_size": size,
        "model_params": MODEL_SIZES[size],
        "train_stride": stride,
        "seq_len": seq_len,
        "n_train_sequences_used": len(train_ds),
        "feature_set": fset,
        "feature_names": FEATURE_SETS[fset],
        "seed": seed,
        "args": vars(args),
        "config": config_snapshot(),
        "git": git_state(),
        "device": str(DEVICE),
        "torch_version": torch.__version__,
        "manifest": manifest_info(args.data_dir),
        "scaler": scaler_info(args.data_dir),
        "class_counts": class_counts,
        "class_weights": class_weights.tolist(),
        "num_params": num_params,
        "checkpoint": ckpt_path,
        "epochs": [],
        "best_epoch": None,
        "best_val_loss": None,
        "early_stop_patience": EARLY_STOP_PATIENCE,
        "stopped_epoch": None,
        "early_stopped": False,
    }

    best_val_loss = float("inf")
    epochs_without_improvement = 0

    print(f"\nTraining for {args.epochs} epochs...\n")
    for epoch in range(1, args.epochs + 1):
        start = time.time()

        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, optimizer
        )

        val_loss, val_acc = run_epoch(
            model, val_loader, criterion, optimizer=None
        )

        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        elapsed = time.time() - start

        improved = val_loss < best_val_loss
        if improved:
            epochs_without_improvement = 0
            best_val_loss = val_loss
            torch.save(model.state_dict(), ckpt_path)
            log["best_epoch"] = epoch
            log["best_val_loss"] = best_val_loss
        else:
            epochs_without_improvement += 1

        log["epochs"].append({
            "epoch": epoch,
            "train_loss": train_loss, "train_acc": train_acc,
            "val_loss": val_loss, "val_acc": val_acc,
            "lr": current_lr, "seconds": elapsed, "saved": improved,
        })
        log["stopped_epoch"] = epoch          # last epoch actually run
        stop = epochs_without_improvement >= EARLY_STOP_PATIENCE
        log["early_stopped"] = stop
        write_json(log_path, log)

        flag = " <- saved (best so far)" if improved else ""
        print(
            f"Epoch {epoch:>2}/{args.epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.3f} | "
            f"lr={current_lr:.6f} | "
            f"{elapsed:.1f}s{flag}"
        )

        if stop:
            print(f"Early stopping: val loss has not improved for {EARLY_STOP_PATIENCE} epochs "
                  f"(best epoch {log['best_epoch']}).")
            break

    print(f"\nDone (stopped at epoch {log['stopped_epoch']}). Best model (epoch {log['best_epoch']}) saved to {ckpt_path} (val_loss={best_val_loss:.4f})")
    print(f"Run log: {log_path}")


if __name__ == "__main__":
    main()
