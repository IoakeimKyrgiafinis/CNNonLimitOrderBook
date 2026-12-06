"""
Reads lob_snapshots, computes microstructure features using SQL window
functions, and writes results to lob_features.

Features computed (6 model features + mid_price):
    mid_price       : (bid_price_1 + ask_price_1) / 2
    mid_return      : log return from the previous snapshot; NULL on the very
                      first row and on the first row of every segment (where
                      exchange_ts jumps by more than GAP_UPDATE_IDS), so a
                      return never spans a stream outage
    spread          : normalized spread (ask - bid) / mid
    order_imbalance : volume imbalance at the best bid/ask level
    microprice      : deviation of volume-weighted mid from raw mid
    depth_imbalance : volume imbalance across all 10 book levels
    relative_spread : identical to spread (known duplicate column, kept so the
                      6-feature layout stays unchanged)

Runs in contiguous, non-overlapping batches. Each batch reads one extra row
before its first inserted row (window_from = insert_from - 1) so LAG() has a
value, but only inserts rows with snapshot_id >= insert_from; no batch ever
overwrites a row computed by another batch.

Usage:
    python compute_features.py          # incremental: rows after the last one
    python compute_features.py --full   # recompute every row (upsert from id 1;
                                        # non-destructive, no TRUNCATE)
"""

import sys

import psycopg2
from config import DB_CONFIG, SYMBOL, DEPTH_LEVELS, GAP_UPDATE_IDS

BATCH_SIZE = 10_000


# DB

def get_connection():
    conn = psycopg2.connect(**DB_CONFIG)
    conn.autocommit = False
    return conn


def get_last_processed_id(cur) -> int:
    """Return the highest snapshot_id already in lob_features (0 if none)."""
    cur.execute(
        """
        SELECT COALESCE(MAX(snapshot_id), 0)
        FROM lob_features
        WHERE symbol = %s
        """,
        (SYMBOL,),
    )
    return cur.fetchone()[0]


# Helpers

def build_depth_sum(prefix: str) -> str:
    """Sum all volume levels for a given side: bid_vol_1 + ... + bid_vol_10"""
    return " + ".join(f"{prefix}_vol_{i}" for i in range(1, DEPTH_LEVELS + 1))


def batch_ranges(last_id: int, max_id: int, batch_size: int):
    """
    Split ids last_id+1 .. max_id into contiguous, non-overlapping insert
    ranges. Returns a list of (window_from, insert_from, to_id): the SQL reads
    ids window_from..to_id and inserts only ids insert_from..to_id.
    window_from is the row just before insert_from so LAG() has a value.
    Empty when last_id >= max_id.
    """
    ranges = []
    insert_from = last_id + 1
    while insert_from <= max_id:
        to_id = min(insert_from + batch_size - 1, max_id)
        ranges.append((insert_from - 1, insert_from, to_id))
        insert_from = to_id + 1
    return ranges


# Core feature pipeline

def compute_and_insert_batch(cur, window_from: int, insert_from: int, to_id: int):
    """
    Compute features for snapshots with id BETWEEN window_from AND to_id, and
    insert/update only those with snapshot_id >= insert_from.

    ON CONFLICT (snapshot_id) DO UPDATE allows safe reruns without duplicates,
    but requires a unique index on lob_features(snapshot_id) - see features_setup.py.
    """

    bid_depth = build_depth_sum("bid")
    ask_depth = build_depth_sum("ask")

    sql = f"""
    WITH base AS (
        SELECT
            id AS snapshot_id,
            exchange_ts,
            symbol,

            (bid_price_1 + ask_price_1) / 2.0  AS mid,

            bid_price_1,
            ask_price_1,
            bid_vol_1,
            ask_vol_1,

            {bid_depth} AS bid_depth,
            {ask_depth} AS ask_depth

        FROM lob_snapshots
        WHERE symbol = %(symbol)s
          AND id BETWEEN %(window_from)s AND %(to_id)s
    ),

    lagged AS (
        SELECT
            *,

            -- log return from previous snapshot; NULL when there is no previous
            -- row or the previous row is more than GAP_UPDATE_IDS update ids
            -- back (first row of a segment)
            CASE
                WHEN LAG(exchange_ts, 1) OVER w IS NULL THEN NULL
                WHEN exchange_ts - LAG(exchange_ts, 1) OVER w > %(gap)s THEN NULL
                ELSE LN(mid / NULLIF(LAG(mid, 1) OVER w, 0))
            END  AS ret_1,

            -- normalized spread: (ask - bid) / mid
            (ask_price_1 - bid_price_1) / NULLIF(mid, 0)  AS spread_norm,

            -- order imbalance at level 1: (bid_vol - ask_vol) / total
            (bid_vol_1 - ask_vol_1)
                / NULLIF(bid_vol_1 + ask_vol_1, 0)  AS obi_l1,

            -- depth imbalance across all levels
            (bid_depth - ask_depth)
                / NULLIF(bid_depth + ask_depth, 0)  AS obi_depth,

            -- microprice deviation from mid (volume-weighted mid - raw mid) / mid
            (
                (bid_price_1 * ask_vol_1 + ask_price_1 * bid_vol_1)
                / NULLIF(bid_vol_1 + ask_vol_1, 0)
                - mid
            ) / NULLIF(mid, 0)  AS microprice_dev

        FROM base
        WINDOW w AS (PARTITION BY symbol ORDER BY exchange_ts)
    )

    INSERT INTO lob_features (
        snapshot_id,
        exchange_ts,
        symbol,
        mid_price,
        spread,
        order_imbalance,
        microprice,
        depth_imbalance,
        mid_return,
        relative_spread
    )
    SELECT
        snapshot_id,
        exchange_ts,
        symbol,
        mid,
        spread_norm,
        obi_l1,
        microprice_dev,
        obi_depth,
        ret_1,
        spread_norm       -- relative_spread = same as normalized spread
    FROM lagged
    WHERE snapshot_id >= %(insert_from)s

    ON CONFLICT (snapshot_id) DO UPDATE SET
        exchange_ts     = EXCLUDED.exchange_ts,
        symbol          = EXCLUDED.symbol,
        mid_price       = EXCLUDED.mid_price,
        spread          = EXCLUDED.spread,
        order_imbalance = EXCLUDED.order_imbalance,
        microprice      = EXCLUDED.microprice,
        depth_imbalance = EXCLUDED.depth_imbalance,
        mid_return      = EXCLUDED.mid_return,
        relative_spread = EXCLUDED.relative_spread;
    """

    cur.execute(sql, {
        "symbol": SYMBOL,
        "window_from": window_from,
        "to_id": to_id,
        "insert_from": insert_from,
        "gap": GAP_UPDATE_IDS,
    })


# Main loop

def main():
    full = "--full" in sys.argv[1:]

    print(f"Connecting to PostgreSQL at {DB_CONFIG['host']}:{DB_CONFIG['port']}...")
    conn = get_connection()

    with conn.cursor() as cur:

        last_id = 0 if full else get_last_processed_id(cur)
        print(f"Start after snapshot_id: {last_id}" + (" (--full)" if full else ""))

        cur.execute(
            "SELECT COALESCE(MAX(id), 0) FROM lob_snapshots WHERE symbol = %s",
            (SYMBOL,),
        )
        max_id = cur.fetchone()[0]
        print(f"Max snapshot_id in lob_snapshots: {max_id}")

        if last_id >= max_id:
            print("Nothing new to process.")
            conn.close()
            return

        total = 0
        for window_from, insert_from, to_id in batch_ranges(last_id, max_id, BATCH_SIZE):
            compute_and_insert_batch(cur, window_from, insert_from, to_id)
            conn.commit()

            total += to_id - insert_from + 1
            print(f"Processed {insert_from} -> {to_id} | total: {total:,}")

    conn.close()
    print(f"\nDone. {total:,} snapshots processed into lob_features.")


if __name__ == "__main__":
    main()
