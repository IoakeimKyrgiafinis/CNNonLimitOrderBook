"""
Trains LOBTransformer on the exported sequences.

Only the train and val splits are ever loaded here; the test split is
read by evaluate.py and backtest.py.

    python train.py --label-mode smoothed --feature-set core3 --seed 0

The stored sequences are already standardised with train-only statistics
(data/scaler.json, written by export_sequences.py); --feature-set picks a subset
of the stored feature columns (config.FEATURE_SETS).

Training stops early when the val loss has not improved for EARLY_STOP_PATIENCE
epochs; the checkpoint is always the best-val-loss epoch.

Writes
    MODELS_DIR/{mode}_{fset}_seed{seed}.pt          best-val-loss checkpoint (state_dict)
    RUNS_DIR/train_{mode}_{fset}_seed{seed}.json    run log (config, args, git state, feature set,
                                                    scaler, data manifest, class counts, per-epoch
                                                    history, stopped_epoch)
"""

import argparse
import hashlib
import json
import os
import random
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


def checkpoint_path(models_dir: str, label_mode: str, feature_set: str, seed: int) -> str:
    return os.path.join(models_dir, f"{label_mode}_{feature_set}_seed{seed}.pt")


def load_labels(data_dir: str, split: str, label_mode: str) -> np.ndarray:
    return np.load(os.path.join(data_dir, f"y_{split}_{label_mode}.npy"))


def load_inputs(data_dir: str, split: str, mmap: bool = False,
                feature_set: str = None) -> np.ndarray:
    """
    X_{split}.npy [n, SEQ_LEN, NUM_FEATURES]. With feature_set, only those feature columns
    (X[..., idx], in FEATURE_SETS order; a copy unless the set is all stored columns in order).
    """
    X = np.load(os.path.join(data_dir, f"X_{split}.npy"), mmap_mode="r" if mmap else None)
    if feature_set is None:
        return X
    idx = feature_indices(feature_set)
    if idx == list(range(X.shape[-1])):
        return X
    return X[..., idx]


def load_end_rows(data_dir: str, split: str) -> np.ndarray:
    return np.load(os.path.join(data_dir, f"end_row_{split}.npy"))


def load_rows(data_dir: str) -> dict:
    """rows.npz as a dict of arrays: snapshot_id, mid_price, past_avg_mid, segment_id, bid_price_1, ask_price_1."""
    with np.load(os.path.join(data_dir, "rows.npz")) as z:
        return {k: z[k] for k in z.files}


class LOBDataset(Dataset):
    def __init__(self, split: str, label_mode: str = DEFAULT_LABEL_MODE, data_dir: str = DATA_DIR,
                 feature_set: str = DEFAULT_FEATURE_SET):
        if label_mode not in LABEL_MODES:
            raise ValueError(f"label_mode must be one of {list(LABEL_MODES)}, got {label_mode!r}")

        self.X = load_inputs(data_dir, split, feature_set=feature_set)
        self.y = load_labels(data_dir, split, label_mode)

        assert len(self.X) == len(self.y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = torch.from_numpy(self.X[idx])
        y = torch.tensor(self.y[idx], dtype=torch.long)
        return x, y


# Inference (used by evaluate.py and backtest.py)

def load_model(path: str, device=DEVICE, n_features: int = len(FEATURE_COLUMNS)) -> LOBTransformer:
    model = LOBTransformer(num_features=n_features).to(device)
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

def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train LOBTransformer (train/val splits only).")
    p.add_argument("--label-mode", choices=list(LABEL_MODES), default=DEFAULT_LABEL_MODE)
    p.add_argument("--feature-set", choices=list(FEATURE_SETS), default=DEFAULT_FEATURE_SET)
    p.add_argument("--seed", type=int, default=SEEDS[0])
    p.add_argument("--data-dir", default=DATA_DIR)
    p.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    p.add_argument("--models-dir", default=MODELS_DIR, help="where checkpoints are written")
    p.add_argument("--runs-dir", default=RUNS_DIR, help="where run logs are written")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    mode, seed, fset = args.label_mode, args.seed, args.feature_set

    set_seed(seed)
    gen = torch.Generator()
    gen.manual_seed(seed)

    ckpt_path = checkpoint_path(args.models_dir, mode, fset, seed)
    log_path = os.path.join(args.runs_dir, f"train_{mode}_{fset}_seed{seed}.json")
    os.makedirs(args.models_dir, exist_ok=True)

    print(f"Device: {DEVICE} | label mode: {mode} | feature set: {fset} {FEATURE_SETS[fset]} | seed: {seed}")

    print("\nLoading datasets (train, val)...")
    train_ds = LOBDataset("train", mode, args.data_dir, fset)
    val_ds   = LOBDataset("val", mode, args.data_dir, fset)

    print(f"  train: {len(train_ds):,} sequences")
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
    model = LOBTransformer(num_features=num_features(fset)).to(DEVICE)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"  parameters: {num_params:,}")

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )

    log = {
        "script": "train.py",
        "label_mode": mode,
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
