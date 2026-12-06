"""
Computes direction labels for every row of lob_features and writes lob_labels.

Segments: segment_id increments at the first row and wherever exchange_ts jumps
by more than GAP_UPDATE_IDS. The past/future averaging windows are partitioned
by segment_id, so they never cross a stream outage. A window counts only if it
is complete (exactly K_WINDOW rows), otherwise the value/label is NULL.

Two labels (see LABEL_MODES in config.py):
    label           : pct_change          = (future_avg - past_avg) / past_avg
    label_from_mid  : pct_change_from_mid = (future_avg - mid_t)    / mid_t
Both use the same LABEL_THRESHOLD rule: > thr -> 1, < -thr -> -1, else 0.
past_avg covers rows t-K..t-1, future_avg covers t+1..t+K (row t excluded).
"""

import psycopg2
from config import DB_CONFIG, SYMBOL, K_WINDOW, LABEL_THRESHOLD, GAP_UPDATE_IDS, LABEL_MODES


# 1. DB connection

def get_connection():
    conn = psycopg2.connect(**DB_CONFIG)
    conn.autocommit = False
    return conn


# 2. Clear old labels

def clear_existing_labels(cur):
    cur.execute("DELETE FROM lob_labels WHERE symbol = %s", (SYMBOL,))


# 3. Compute labels

def compute_labels(cur):
    sql = """
        INSERT INTO lob_labels (
            snapshot_id, exchange_ts, symbol,
            past_avg_mid, future_avg_mid, pct_change,
            label, k_window, threshold,
            segment_id, pct_change_from_mid, label_from_mid
        )
        SELECT
            snapshot_id,
            exchange_ts,
            symbol,
            past_avg_mid,
            future_avg_mid,
            pct_change,

            CASE
                WHEN pct_change >  %(threshold)s THEN  1
                WHEN pct_change < -%(threshold)s THEN -1
                WHEN pct_change IS NOT NULL      THEN  0
                ELSE NULL
            END AS label,

            %(k_window)s,
            %(threshold)s,

            segment_id,
            pct_change_from_mid,

            CASE
                WHEN pct_change_from_mid >  %(threshold)s THEN  1
                WHEN pct_change_from_mid < -%(threshold)s THEN -1
                WHEN pct_change_from_mid IS NOT NULL      THEN  0
                ELSE NULL
            END AS label_from_mid

        FROM (
            SELECT
                snapshot_id,
                exchange_ts,
                symbol,
                segment_id,
                mid_price,
                CASE WHEN past_cnt   = %(k_window)s THEN past_raw   END AS past_avg_mid,
                CASE WHEN future_cnt = %(k_window)s THEN future_raw END AS future_avg_mid
            FROM (
                SELECT
                    snapshot_id,
                    exchange_ts,
                    symbol,
                    segment_id,
                    mid_price,

                    AVG(mid_price) OVER (
                        PARTITION BY symbol, segment_id
                        ORDER BY exchange_ts
                        ROWS BETWEEN %(k_window)s PRECEDING AND 1 PRECEDING
                    ) AS past_raw,
                    COUNT(mid_price) OVER (
                        PARTITION BY symbol, segment_id
                        ORDER BY exchange_ts
                        ROWS BETWEEN %(k_window)s PRECEDING AND 1 PRECEDING
                    ) AS past_cnt,

                    AVG(mid_price) OVER (
                        PARTITION BY symbol, segment_id
                        ORDER BY exchange_ts
                        ROWS BETWEEN 1 FOLLOWING AND %(k_window)s FOLLOWING
                    ) AS future_raw,
                    COUNT(mid_price) OVER (
                        PARTITION BY symbol, segment_id
                        ORDER BY exchange_ts
                        ROWS BETWEEN 1 FOLLOWING AND %(k_window)s FOLLOWING
                    ) AS future_cnt

                FROM (
                    SELECT
                        snapshot_id,
                        exchange_ts,
                        symbol,
                        mid_price,
                        SUM(new_seg) OVER (
                            PARTITION BY symbol ORDER BY exchange_ts
                        )::INTEGER AS segment_id
                    FROM (
                        SELECT
                            snapshot_id,
                            exchange_ts,
                            symbol,
                            mid_price,
                            CASE
                                WHEN LAG(exchange_ts) OVER (PARTITION BY symbol ORDER BY exchange_ts) IS NULL THEN 1
                                WHEN exchange_ts - LAG(exchange_ts) OVER (PARTITION BY symbol ORDER BY exchange_ts)
                                     > %(gap)s THEN 1
                                ELSE 0
                            END AS new_seg
                        FROM lob_features
                        WHERE symbol = %(symbol)s
                    ) flagged
                ) segmented
            ) windowed_raw
        ) windowed
        CROSS JOIN LATERAL (
            SELECT
                CASE
                    WHEN past_avg_mid IS NULL OR future_avg_mid IS NULL OR past_avg_mid = 0 THEN NULL
                    ELSE (future_avg_mid - past_avg_mid) / past_avg_mid
                END AS pct_change,
                CASE
                    WHEN future_avg_mid IS NULL OR mid_price = 0 THEN NULL
                    ELSE (future_avg_mid - mid_price) / mid_price
                END AS pct_change_from_mid
        ) calc;
    """

    cur.execute(sql, {
        "threshold": LABEL_THRESHOLD,
        "k_window": K_WINDOW,
        "gap": GAP_UPDATE_IDS,
        "symbol": SYMBOL,
    })


# 4. Print distribution

def print_distribution(cur):
    for mode, col in LABEL_MODES.items():
        cur.execute(f"""
            SELECT
                {col},
                COUNT(*) AS count,
                ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) AS pct
            FROM lob_labels
            WHERE symbol = %s
            GROUP BY {col}
            ORDER BY {col};
        """, (SYMBOL,))

        print(f"\n--- Label distribution: {mode} ({col}) ---")
        for label, count, pct in cur.fetchall():
            name = {1: "UP (+1)", 0: "FLAT (0)", -1: "DOWN (-1)", None: "NULL"}.get(label, str(label))
            bar = "#" * int((pct or 0) / 2)
            print(f"  {name:<18} {count:>8,}  {pct:>5}%  {bar}")


# 5. Main

def main():
    print(f"Connecting to PostgreSQL at {DB_CONFIG['host']}:{DB_CONFIG['port']}...")
    print(f"K_WINDOW={K_WINDOW} | LABEL_THRESHOLD={LABEL_THRESHOLD} | GAP_UPDATE_IDS={GAP_UPDATE_IDS}")

    conn = get_connection()

    with conn.cursor() as cur:
        print("Clearing old labels...")
        clear_existing_labels(cur)
        conn.commit()

        print("Computing labels...")
        compute_labels(cur)
        conn.commit()

        print_distribution(cur)

        cur.execute("SELECT COUNT(DISTINCT segment_id), COUNT(*) FROM lob_labels WHERE symbol = %s", (SYMBOL,))
        n_seg, n_rows = cur.fetchone()
        print(f"\nsegments: {n_seg} | rows: {n_rows:,}")

    conn.close()
    print("\nDone.")


if __name__ == "__main__":
    main()
