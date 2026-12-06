"""
Synthetic tests of the train-only scaler (no database).
"""

import numpy as np

from export_sequences import fit_scaler, apply_scaler, train_window_rows, build_sequences, STD_FLOOR

SEQ_LEN = 10


def make_features(n=500, f=4, seed=0):
    rng = np.random.default_rng(seed)
    scale = np.array([1e-5, 1e-7, 0.5, 2.0])[:f]
    shift = np.array([0.0, 3e-7, 0.1, -1.0])[:f]
    return rng.normal(size=(n, f)) * scale + shift


# training windows end at rows 9..199 (so they cover rows 0..199)
TRAIN_ENDS = np.arange(SEQ_LEN - 1, 200)


def test_window_rows_are_the_union_of_training_windows():
    m = train_window_rows(np.array([20, 21, 40]), SEQ_LEN, 100)
    expected = np.zeros(100, dtype=bool)
    expected[11:22] = True       # windows 11..20 and 12..21
    expected[31:41] = True
    assert np.array_equal(m, expected)


def test_scaler_ignores_rows_outside_training_windows():
    X = make_features()
    base = fit_scaler(X, TRAIN_ENDS, SEQ_LEN)
    X2 = X.copy()
    X2[200:] = np.random.default_rng(5).normal(size=X2[200:].shape) * 1e3   # val / test region
    changed = fit_scaler(X2, TRAIN_ENDS, SEQ_LEN)
    assert np.array_equal(base["mean"], changed["mean"])
    assert np.array_equal(base["std"], changed["std"])
    assert base["n_rows_used"] == 200 and base["row_range_used"] == [0, 199]


def test_scaler_changes_when_a_training_row_changes():
    X = make_features()
    base = fit_scaler(X, TRAIN_ENDS, SEQ_LEN)
    X2 = X.copy()
    X2[100, :] += 1.0
    changed = fit_scaler(X2, TRAIN_ENDS, SEQ_LEN)
    assert np.all(changed["mean"] != base["mean"])
    assert np.all(changed["std"] != base["std"])


def test_gap_rows_between_windows_are_excluded():
    X = make_features()
    ends = np.array([20, 21, 60])            # covers rows 11..21 and 51..60 only
    base = fit_scaler(X, ends, SEQ_LEN)
    X2 = X.copy()
    X2[30:50] = 1e6
    X2[:11] = 1e6
    assert np.array_equal(base["mean"], fit_scaler(X2, ends, SEQ_LEN)["mean"])
    assert base["n_rows_used"] == 11 + 10


def test_training_rows_standardised_after_apply():
    X = make_features()
    sc = fit_scaler(X, TRAIN_ENDS, SEQ_LEN)
    Z = apply_scaler(X, sc["mean"], sc["std"])
    assert Z.dtype == np.float32
    train_rows = Z[:200].astype(np.float64)
    np.testing.assert_allclose(train_rows.mean(axis=0), 0.0, atol=1e-5)
    np.testing.assert_allclose(train_rows.std(axis=0), 1.0, atol=1e-4)
    # sequences built from the scaled rows are standardised too (windows overlap, so approximately)
    seqs = build_sequences(Z, TRAIN_ENDS, SEQ_LEN)
    flat = seqs.reshape(-1, seqs.shape[-1]).astype(np.float64)
    np.testing.assert_allclose(flat.mean(axis=0), 0.0, atol=0.1)
    np.testing.assert_allclose(flat.std(axis=0), 1.0, atol=0.1)


def test_std_floor_on_constant_feature():
    X = make_features()
    X[:, 1] = 7.0
    sc = fit_scaler(X, TRAIN_ENDS, SEQ_LEN)
    assert sc["std"][1] == STD_FLOOR
    assert np.isfinite(apply_scaler(X, sc["mean"], sc["std"])).all()
