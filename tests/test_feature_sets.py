"""
Feature-set slicing in the data loaders (synthetic data, no database, CPU only).
"""

import numpy as np
import pytest

import train as T
from config import FEATURE_COLUMNS, FEATURE_SETS


@pytest.fixture
def data_dir(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(7, 12, len(FEATURE_COLUMNS))).astype(np.float32)
    np.save(tmp_path / "X_train.npy", X)
    np.save(tmp_path / "y_train_smoothed.npy", rng.integers(0, 3, size=7).astype(np.int64))
    return str(tmp_path), X


def test_core3_dataset_returns_three_features_in_order(data_dir):
    d, X = data_dir
    ds = T.LOBDataset("train", "smoothed", d, "core3")
    x, _ = ds[2]
    assert tuple(x.shape) == (12, 3)
    cols = [FEATURE_COLUMNS.index(c) for c in ("mid_return", "order_imbalance", "depth_imbalance")]
    assert np.array_equal(x.numpy(), X[2][:, cols])


def test_all6_dataset_is_unchanged(data_dir):
    d, X = data_dir
    ds = T.LOBDataset("train", "smoothed", d, "all6")
    assert np.array_equal(ds[3][0].numpy(), X[3])


def test_load_inputs_feature_set_and_default(data_dir):
    d, X = data_dir
    assert T.load_inputs(d, "train").shape[-1] == len(FEATURE_COLUMNS)
    assert T.load_inputs(d, "train", feature_set="core3").shape == (7, 12, 3)
    assert T.num_features("core3") == len(FEATURE_SETS["core3"]) == 3


def test_checkpoint_path_names_feature_set():
    p = T.checkpoint_path("m", "smoothed", "core3", "base", 1, 100, 1).replace("\\", "/")
    assert p == "m/smoothed_core3_base_s1_L100_seed1.pt"


def test_unknown_feature_set_rejected(data_dir):
    d, _ = data_dir
    with pytest.raises(ValueError):
        T.load_inputs(d, "train", feature_set="nope")
