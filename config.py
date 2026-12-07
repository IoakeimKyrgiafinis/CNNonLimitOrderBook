"""
Single source of truth for every setting that more than one script uses.
Change a value here, never in a script.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# database

DB_CONFIG = {
    "host": os.getenv("DB_HOST", "localhost"),
    "port": int(os.getenv("DB_PORT", 5433)),
    "dbname": os.getenv("DB_NAME", "lobdb"),
    "user": os.getenv("DB_USER", "lobuser"),
    "password": os.getenv("DB_PASSWORD", "lobpass"),
}

# binance

SYMBOL = "BTCUSDT"
DEPTH_LEVELS = 10
UPDATE_SPEED_MS = 100

WS_URL = (
    f"wss://stream.binance.com:9443/ws/"
    f"{SYMBOL.lower()}@depth{DEPTH_LEVELS}@{UPDATE_SPEED_MS}ms"
)

# collection

BATCH_SIZE = 50
MAX_RECONNECTS = 10
LOG_EVERY_N = 500

# segments
# exchange_ts holds Binance's lastUpdateId (an update counter, not a clock).
# Median step between rows is ~22 ids; 99.99th percentile ~2.6k. A jump larger
# than this means the stream was down, so a new segment starts there. Windows,
# lags and labels never cross a segment boundary.
GAP_UPDATE_IDS = 5_000

# labels
K_WINDOW = 50              # rows averaged on each side (~5 s at 10 Hz)
LABEL_THRESHOLD = 0.00005  # 0.5 bp: |pct_change| below this is FLAT

# Label definitions (column in lob_labels -> name used everywhere else)
#   smoothed : (future_avg - past_avg) / past_avg   DeepLOB / FI-2010 style;
#              half of it is known at prediction time
#   from_mid : (future_avg - mid_t) / mid_t          only the future part
LABEL_MODES = {
    "smoothed": "label",
    "from_mid": "label_from_mid",
}
DEFAULT_LABEL_MODE = "smoothed"

# Longer-horizon labels, computed in numpy by export_sequences.py from rows.npz (not in SQL).
# For each H in HORIZONS (rows; 50 = 5 s, 300 = 30 s, 600 = 60 s at 10 Hz), t = decision row:
#   from_mid_h{H}: r = (mean(mid[t+1 .. t+H]) - mid[t]) / mid[t]; UP if r > LABEL_THRESHOLD,
#                  DOWN if r < -LABEL_THRESHOLD, else FLAT
#   cost_h{H}    : the "tradeable" label, what the touch-fill backtest earns with a forced
#                  exit after H rows:  long_ret  = bid[t+1+H] / ask[t+1] - 1
#                                      short_ret = (bid[t+1] - ask[t+1+H]) / bid[t+1]
#                  UP if long_ret > fee, DOWN if short_ret > fee, else FLAT, with
#                  fee = 2 * COST_FEE_BP_PER_SIDE * 1e-4
# A label is valid only if rows t .. t+1+H all lie in the segment of t.
HORIZONS = (50, 300, 600)
# Maker-tier fee per side used by the cost labels. At the 10 bp retail taker fee almost
# nothing would be UP/DOWN (a round trip would need > 20 bp in 5-60 s).
# The measured mean spread is only ~0.0015 bp (1 tick = $0.01 on ~$70k), so crossing the touch costs
# almost nothing: cost_h{H} is effectively "the move over H rows exceeds the 2 bp round-trip maker fee".
COST_FEE_BP_PER_SIDE = 1.0
# sweep.py / final.py do not train a label if any class has a smaller share than this in TRAIN
# (cost_h50 has 1.69% UP: nearly untrainable). The label's y files are still exported.
MIN_CLASS_SHARE = 0.02
# from_mid_h50 is identical to from_mid (K_WINDOW = 50), so the sweep uses from_mid for the 5 s horizon.
SWEEP_LABELS = ("from_mid", "from_mid_h300", "from_mid_h600", "cost_h50", "cost_h300", "cost_h600")
# (model size, train stride, seq_len); first one is the reference
SWEEP_VARIANTS = (("base", 1, 100), ("base", 10, 100), ("small", 10, 100), ("small", 10, 50))
HORIZON_LABEL_KINDS = ("from_mid", "cost")
HORIZON_LABELS = {                       # name -> (kind, horizon in rows)
    f"{kind}_h{h}": (kind, h) for kind in HORIZON_LABEL_KINDS for h in HORIZONS
}
ALL_LABELS = tuple(LABEL_MODES) + tuple(HORIZON_LABELS)


def label_horizon(label: str) -> int:
    """Rows between the decision row and the end of the label's look-ahead (K_WINDOW for DB labels)."""
    return HORIZON_LABELS[label][1] if label in HORIZON_LABELS else K_WINDOW

# sequences and splits
SEQ_LEN = 100
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15            # test = the rest
# Purge: a training/validation sequence is kept only if its label's future
#        window ends before the next block starts. The longest label looks at rows up
#        to t + 1 + max(HORIZONS), so PURGE_ROWS = max(HORIZONS) + 1 covers every label.
# Embargo: a validation/test sequence is kept only if its whole input window
#        (SEQ_LEN rows) starts at or after the block's first row.

PURGE_ROWS = max(HORIZONS) + 1

# Feature sets: names of the columns fed to the model. export_sequences.py always
# writes all of FEATURE_COLUMNS (the stored arrays have NUM_FEATURES columns);
# train / evaluate / backtest pick a subset with --feature-set.
#   core3 drops the near-duplicates:
#     spread, relative_spread : spread is exactly 1 tick ($0.01) in 99.9% of rows, so
#                               relative_spread ~ 0.01 / price (a price-level proxy);
#                               the two columns hold identical values
#     microprice              : microprice deviation = relative_spread / 2 * order_imbalance,
#                               i.e. a scaled copy of order_imbalance
FEATURE_SETS = {
    "all6": [
        "mid_return",
        "spread",
        "order_imbalance",
        "microprice",
        "depth_imbalance",
        "relative_spread",
    ],
    "core3": ["mid_return", "order_imbalance", "depth_imbalance"],
}
DEFAULT_FEATURE_SET = "all6"

# Columns export_sequences.fetch_rows reads from lob_features (the original 6, in this order).
DB_FEATURE_COLUMNS = list(FEATURE_SETS["all6"])

# Order-flow imbalance (OFI) features, computed in numpy by export_sequences.py from the raw
# lob_snapshots bid/ask prices and volumes of levels 1..OFI_LEVELS (no SQL table changes).
# Per level i and row t (Pb/Qb = bid price/volume, Pa/Qa = ask price/volume):
#   e_i(t) = Qb_i(t)*[Pb_i(t) >= Pb_i(t-1)] - Qb_i(t-1)*[Pb_i(t) <= Pb_i(t-1)]
#          - Qa_i(t)*[Pa_i(t) <= Pa_i(t-1)] + Qa_i(t-1)*[Pa_i(t) >= Pa_i(t-1)]
# Features are divided by the depth at t-1 so they are scale free, then clipped to [-OFI_CLIP, OFI_CLIP]:
#   ofi_l1       = e_1(t) / (Qb_1(t-1) + Qa_1(t-1))
#   ofi_l2_5     = sum_{i=2..5} e_i(t) / sum_{i=2..5} (Qb_i(t-1) + Qa_i(t-1))
#   ofi_l1_sum10 = sum of ofi_l1 over rows t-9 .. t inside the same segment (partial sum near a segment start)
# The first row of a segment gets NaN (like mid_return). A zero denominator gives 0 (counted in the manifest).
# References: Cont, Kukanov & Stoikov (2014), "The Price Impact of Order Book Events";
#             Xu, Gould & Howison (2019), "Multi-Level Order-Flow Imbalance in a Limit Order Book".
OFI_LEVELS = 5
OFI_CLIP = 10.0
OFI_SUM_WINDOW = 10
OFI_BASE_COLUMNS = ["ofi_l1", "ofi_l2_5", "ofi_l1_sum10"]
FEATURE_SETS["core3_ofi"] = FEATURE_SETS["core3"] + OFI_BASE_COLUMNS

# Integrated multi-level OFI (Cont, Cucuringu & Zhang (2023), "Cross-impact of order flow imbalance
# in equity markets", Quantitative Finance): the first principal component of the per-level OFIs.
# Per level i = 1..OFI_LEVELS the normalised OFI n_i(t) = e_i(t) / (Qb_i(t-1) + Qa_i(t-1)) is clipped to
# [-OFI_CLIP, OFI_CLIP] (NaN at segment starts, 0 for a zero denominator, as for ofi_l1). export_sequences.py
# fits PCA on the matrix of n_i over the rows covered by TRAINING windows only (the rows fit_scaler uses),
# centred with the training mean. weights w = PC1 loadings, sign chosen so sum(w) > 0, scaled to L1 norm 1:
#   ofi_int       = sum_i w_i * n_i(t)
#   ofi_int_sum10 = sum of ofi_int over rows t-9 .. t inside the same segment, clipped to [-OFI_CLIP, OFI_CLIP]
# The weights, PC1 explained-variance share and train row range are saved under "ofi_int" in
# scaler.json and manifest.json.
OFI_INT_COLUMNS = ["ofi_int", "ofi_int_sum10"]
FEATURE_SETS["core3_ofi_int"] = FEATURE_SETS["core3"] + OFI_INT_COLUMNS

OFI_FEATURE_COLUMNS = OFI_BASE_COLUMNS + OFI_INT_COLUMNS

# Stored arrays hold DB_FEATURE_COLUMNS followed by OFI_FEATURE_COLUMNS.
FEATURE_COLUMNS = DB_FEATURE_COLUMNS + OFI_FEATURE_COLUMNS
NUM_FEATURES = len(FEATURE_COLUMNS)

# Model size presets (passed to LOBTransformer); --model-size picks one.
MODEL_SIZES = {
    "base": {"cnn_channels": 32, "ff_dim": 64, "num_layers": 2, "dropout": 0.3},
    "small": {"cnn_channels": 16, "ff_dim": 32, "num_layers": 1, "dropout": 0.5},
}
DEFAULT_MODEL_SIZE = "base"
SEQ_LEN_CHOICES = (100, 50)            # --seq-len: use only the last seq_len rows of each stored window
DEFAULT_TRAIN_STRIDE = 1               # --train-stride: keep every N-th TRAIN sequence only

# paths
DATA_DIR = "data"
MODELS_DIR = "models"
RUNS_DIR = "runs"

# training
SEEDS = (0, 1, 2)
TRAIN_BATCH_SIZE = 128
NUM_EPOCHS = 15
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-3
EARLY_STOP_PATIENCE = 4   # stop when val loss has not improved for this many epochs

# backtest
FEE_RATE = 0.001                       # 0.1% per side, Binance spot retail taker
FEE_TIERS_BP = {                       # per side, for the net-results table
    "retail_taker": 10.0,
    "retail_taker_bnb": 7.5,
    "vip_taker": 4.0,
    "maker": 1.0,
    "zero": 0.0,
}
CONFIDENCE_GRID = (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9)
MIN_TRADES_FOR_SELECTION = 200         # threshold chosen on validation needs at least this many trades
HOLD_PERIODS = (K_WINDOW, 100, 400)    # rows; the first one matches the label horizon


def hold_periods(label: str) -> tuple:
    """Backtest hold(s) in rows: the label's horizon for the new labels, HOLD_PERIODS for the old ones."""
    return (HORIZON_LABELS[label][1],) if label in HORIZON_LABELS else tuple(HOLD_PERIODS)


# Fill model: "mid" fills both legs at the mid price; "touch" crosses the spread
# (long buys at the ask and sells at the bid, short the reverse).
FILL_MODES = ("mid", "touch")
DEFAULT_FILL = "touch"
