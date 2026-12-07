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
    assert np.array_equal(ds[3][0].numpy(), X[3][:, :6])   # all6 = the first 6 stored columns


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


def test_core3_ofi_slices_six_columns_in_order(data_dir):
    d, X = data_dir
    names = ["mid_return", "order_imbalance", "depth_imbalance", "ofi_l1", "ofi_l2_5", "ofi_l1_sum10"]
    assert FEATURE_SETS["core3_ofi"] == names
    assert T.num_features("core3_ofi") == 6
    cols = [FEATURE_COLUMNS.index(c) for c in names]
    assert cols == T.feature_indices("core3_ofi")
    ds = T.LOBDataset("train", "smoothed", d, "core3_ofi")
    x, _ = ds[4]
    assert tuple(x.shape) == (12, 6)
    assert np.array_equal(x.numpy(), X[4][:, cols])


def test_core3_and_all6_indices_unchanged():
    assert T.feature_indices("all6") == [0, 1, 2, 3, 4, 5]
    assert T.feature_indices("core3") == [0, 2, 4]
    assert FEATURE_COLUMNS[:6] == FEATURE_SETS["all6"] and FEATURE_COLUMNS[6:] == ["ofi_l1", "ofi_l2_5", "ofi_l1_sum10", "ofi_int", "ofi_int_sum10"]


def test_core3_ofi_int_slices_five_columns_in_order(data_dir):
    d, X = data_dir
    names = ["mid_return", "order_imbalance", "depth_imbalance", "ofi_int", "ofi_int_sum10"]
    assert FEATURE_SETS["core3_ofi_int"] == names
    assert T.num_features("core3_ofi_int") == 5
    cols = [FEATURE_COLUMNS.index(c) for c in names]
    assert cols == T.feature_indices("core3_ofi_int")
    ds = T.LOBDataset("train", "smoothed", d, "core3_ofi_int")
    assert tuple(ds[1][0].shape) == (12, 5)
    assert np.array_equal(ds[1][0].numpy(), X[1][:, cols])


def test_existing_feature_sets_unchanged():
    assert len(FEATURE_COLUMNS) == 11
    assert FEATURE_COLUMNS[:6] == FEATURE_SETS["all6"]
    assert FEATURE_COLUMNS[6:9] == ["ofi_l1", "ofi_l2_5", "ofi_l1_sum10"]
    assert FEATURE_COLUMNS[9:] == ["ofi_int", "ofi_int_sum10"]
    assert FEATURE_SETS["core3"] == ["mid_return", "order_imbalance", "depth_imbalance"]
    assert FEATURE_SETS["core3_ofi"] == FEATURE_SETS["core3"] + ["ofi_l1", "ofi_l2_5", "ofi_l1_sum10"]
