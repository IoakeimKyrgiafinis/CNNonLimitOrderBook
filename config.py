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

# sequences and splits
SEQ_LEN = 100
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15            # test = the rest
# Purge: a training/validation sequence is kept only if its label's future
#        window (K_WINDOW rows) ends before the next block starts.
# Embargo: a validation/test sequence is kept only if its whole input window
#        (SEQ_LEN rows) starts at or after the block's first row.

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

FEATURE_COLUMNS = FEATURE_SETS["all6"]
NUM_FEATURES = len(FEATURE_COLUMNS)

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
# Fill model: "mid" fills both legs at the mid price; "touch" crosses the spread
# (long buys at the ask and sells at the bid, short the reverse).
FILL_MODES = ("mid", "touch")
DEFAULT_FILL = "touch"
