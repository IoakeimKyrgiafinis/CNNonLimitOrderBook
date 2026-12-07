# BTC/USDT Limit Order Book Price Prediction

An end-to-end pipeline that records the live Binance BTC/USDT order book, builds features and labels in SQL, trains a CNN + Transformer to predict short-term price direction, and tests whether the predictions would make money after costs.

It is inspired by DeepLOB (Zhang et al., 2019), with a CNN + Transformer model, a PostgreSQL feature store and a cost-aware backtest.

## Conclusion

The model finds a real but very small signal. On the held-out test set its confident calls win about 57–60% of trades for **+0.6 to +0.7 bp gross per trade** (95% CI roughly 0.3 to 1.0 bp). It would break even only at a fee of about **0.3 bp per side**. That is about 3 times smaller than a maker fee (1 bp per side) and 30 times smaller than the retail taker fee (10 bp per side). **It is not tradeable.**

An earlier version of this README reported an 82% gross win rate and +2.1 bp per trade. Those numbers were wrong. A review of the code found three ways future information reached the model or the backtest, and fixing them took the edge down to the figure above. The sections below show each fix and what it changed.

**Limitations.** All results come from one recording session: about 16 active hours on 21–22 May 2026. The test set is the last 2.45 hours of it. I haven't checked whether the edge holds on other days or in other market conditions. The round-3 sweep compared 24 configurations (20 trained, 4 skipped because one class was under 2% of training labels) on the validation set only, before a single test run. A later comparison with order-flow features also used validation only.

## What changed and what it did to the result

All rows are on the test set, mean of 3 seeds, unless marked otherwise. "Gross" is before fees.

| Step | Change | Gross bp / trade | Gross win rate | Break-even fee / side |
|---|---|---|---|---|
| 0. Original | as first published (prices misaligned, see below) | +2.10 | 82.0% | – |
| 1. Lookahead fixed | same model and signals, prices aligned to the decision row (`audit/lookahead_audit.py`) | +0.86 | 58.4% | – |
| 2. Leakage fixed, retrained | windows never cross stream outages, purge/embargo gaps at each split, threshold chosen on validation; original *smoothed* label | +0.39 | 52.9% | 0.20 bp |
| 3. Label fixed | *from-mid* label: only the future part of the move | +0.85 | 65.2% | 0.43 bp |
| 4. Round 2 | features standardised on training rows only, 3 non-duplicate features, fills at bid/ask | +0.68 | 58.4% | 0.34 bp |
| 5. Round 3 | 30 s horizon, chosen by a validation-only sweep, tested once | +0.64 (CI 0.29 to 0.96) | 57.3% | 0.32 bp |

Steps 0–3 use mid-price fills and a 5 s (50-row) hold; steps 4–5 buy at the ask and sell at the bid. Step 0 enters at the threshold 0.8 the original code used; later steps pick the threshold on validation.

### 1. The backtest entered at prices the model had already seen

`export_sequences.py` split *sequences* at 85%, while `backtest.py` split *rows* at 85%. With 588,017 rows, price index *k* in the backtest sat 15 rows (about 1.5 s) before the row where the model made decision *k*. So "enter at the next row" really entered 14 rows in the past, and a momentum-following model collected a move it had already seen.

Rerunning the **original model on the original test arrays** with the prices aligned reproduces the old numbers exactly (317 trades, 82.0%, +2.10 bp) and then drops them to 58.4% and +0.86 bp. The backtest now carries each sequence's decision row, enters on the row after it, and a test checks that every entry row comes after its decision row.

### 2. Half of the label was known at prediction time

The original label was `(future_avg − past_avg) / past_avg`. That equals `(future_avg − mid_t) + (mid_t − past_avg)`, and the second part is already known at time *t*. A one-line rule that predicts the sign of `mid_t − past_avg` scored **77.7%** on test, against the model's **66.9%**. Most of the reported accuracy was the model spotting where the price already was, which can't be traded.

The *from-mid* label `(future_avg − mid_t) / mid_t` keeps only the future part. Its accuracy looks worse, but its trades are about twice as good (+0.85 bp vs +0.39 bp), because it measures what the backtest trades.

### 3. Train, validation and test touched each other

Splits were cut with no gap, so the last training labels averaged prices from the validation period, and the first validation windows shared rows with training. The data also contains 12 stream outages (one of 8 hours), and windows, lags and labels ran straight across them. Now:

- the stream is split into 13 segments wherever Binance's update id jumps, and no window or label crosses a segment;
- each split is separated by a purge (the longest label horizon) and an embargo (one input window);
- a feature-batching bug that turned about one return in 10,000 into NULL, silently joining non-adjacent rows, is fixed;
- headline numbers come from the test set, never from the set used to pick the model.

## Accuracy against baselines

Three-class accuracy is misleading when one class dominates: on the 5 s from-mid label, always predicting FLAT scores 71.8% and the model scores 70–71%. So the final evaluation reports balanced accuracy, macro-F1, UP/DOWN precision and recall, and calibration, for the model and for three baselines.

Round-3 model (30 s from-mid label), test set:

| Method | Accuracy | Balanced acc. | Macro-F1 | Precision UP | Precision DOWN | Directional precision |
|---|---|---|---|---|---|---|
| Model (3 seeds) | 43.6% | 43.7% | 0.432 | 48.7% | 39.7% | 59.3% |
| Always the most common class | 32.5% | 33.3% | 0.164 | – | – | – |
| Rule: sign of `mid_t − past_avg` | 38.4% | 38.9% | 0.340 | 47.6% | 42.1% | 58.9% |
| Logistic regression, last row | 42.4% | 42.0% | 0.395 | 46.1% | 40.3% | 63.6% |

The model beats every baseline on balanced accuracy and macro-F1, but only narrowly beats logistic regression, which is even more often right about direction when it calls UP or DOWN (63.6% vs 59.3%). The sequence model adds little over the features themselves. Its expected calibration error on test is 0.105: it is somewhat overconfident at high probabilities.

## What didn't help

- **Longer horizons.** On validation, the 30 s horizon reached +1.16 bp per trade, but on test it fell back to +0.64 bp, no better than 5 s. The 60 s result that looked best on validation (+1.97 bp) came from only 114 trades and was excluded by the 200-trade minimum fixed before the sweep.
- **Cost-aware labels** ("UP only if buying at the ask and selling at the bid later beats the 2 bp maker round trip"). The model was rarely confident enough to trade them: most variants made under 50 validation trades.
- **Smaller model, fewer windows.** Training on every 10th window, or with a model half the size, gave about the same results. The heavily overlapping windows carry little extra information, and every run is at its best after 1–2 epochs.
- **Bid/ask fills.** The spread is one tick ($0.01, about 0.0015 bp) in 99.9% of rows, so crossing it costs almost nothing. The fee is the barrier, not the spread.
- **Order-flow imbalance (OFI).** Added the change in best-quote volume between updates (Cont, Kukanov & Stoikov 2014), at level 1, levels 2–5, and summed over the last second. On validation it lowered macro-F1 on both the 5 s label (0.49 to 0.48) and the 30 s label (0.43 to 0.40), and the 30 s edge fell from +1.16 to +0.74 bp per trade. Logistic regression gained almost nothing from it either. Because it lost on validation, it was never run on test. Most likely the imbalance snapshots already carry this information at a 100 ms update rate. The features stay available as `--feature-set core3_ofi`. A combined version across levels 1–5, weighted by the first principal component fitted on training rows (Cont, Cucuringu & Zhang 2023), did no better: macro-F1 0.49 to 0.48 at 5 s and 0.43 to 0.41 at 30 s. The component explains only 53% of the variance here, against over 80% in that paper, and puts most of its weight on levels 4–5, which suggests that deeper-level volume changes in 100 ms snapshots are mostly noise (`--feature-set core3_ofi_int`).

## Related work

The results here line up with what published work finds about deep learning on order books:

- **Benchmarks don't hold up on new data.** LOBCAST (Prata et al., *Artificial Intelligence Review*, 2024; [arXiv 2308.01915](https://arxiv.org/abs/2308.01915)) retested about fifteen published order-book models. The best do well on the standard FI-2010 dataset, which uses the same smoothed label as this project's first version, but their performance drops sharply on unseen market data.
- **Forecast accuracy isn't a tradeable signal.** Briola et al., "Deep Limit Order Book Forecasting" ([arXiv 2403.09267](https://arxiv.org/abs/2403.09267)), argue that high forecasting power doesn't necessarily become a profitable trade, and judge forecasts by whether they capture complete transactions. Here, the model with the best accuracy (smoothed label) had the weakest trades.
- **Inputs matter more than architecture.** Wang (2025), "Better Inputs Matter More Than Stacking Another Hidden Layer" ([arXiv 2506.05764](https://arxiv.org/abs/2506.05764)), reaches this conclusion on crypto order books. Here, logistic regression on the last row came within a few points of the CNN + Transformer.
- **High crypto accuracy figures are usually before costs.** Jha et al. ([arXiv 2010.01241](https://arxiv.org/abs/2010.01241)) report 71% accuracy on 2-second Bitcoin moves, and another study reports 78% on BTC-USD mid-price direction, using the fee as a trading threshold ([arXiv 2003.00803](https://arxiv.org/abs/2003.00803)). This project's cost-aware label follows the same idea.
- **Order-flow imbalance.** Cont, Kukanov & Stoikov (2014) introduced order-flow imbalance (OFI); Cont, Cucuringu & Zhang (*Quantitative Finance*, 2023; [arXiv 2112.13213](https://arxiv.org/abs/2112.13213)) combine it across book levels with a principal component. Both versions were tried here (see What didn't help).
- **Where profit might come from instead.** "The Market Maker's Dilemma" ([arXiv 2502.18625](https://arxiv.org/abs/2502.18625)) runs a live experiment on the Binance Bitcoin perpetual. It shows resting maker orders get filled exactly when the price is about to move against them, and uses a prediction signal to decide when to post. Using this model as such a filter, rather than to cross the spread, is the natural next project. It would need trade-level data to simulate fills, which this project doesn't record.

## Data

| | Value |
|---|---|
| Source | Binance spot `btcusdt@depth10@100ms` (10 levels, ~10 updates/s) |
| Rows | 588,078 snapshots, 21 May 19:21 to 22 May 21:35 UTC (2026) |
| Active time | about 16 hours in 13 segments (12 outages, one of 8 hours) |
| Split (by time) | train 70% (13.0 active hours), validation 15% (2.45 h), test 15% (2.45 h) |
| Class balance, 5 s from-mid label | FLAT 86% in train, 77% in validation, 72% in test |

The market became more active over the session: every label has fewer FLAT rows in validation and test than in training.

`exchange_ts` holds Binance's `lastUpdateId`, an update counter, not a time. Rows collected from now on also store the local receive time in `received_ns`.

## Pipeline

| Stage | Script | What it does |
|---|---|---|
| Schema | `db_setup.py`, `features_setup.py`, `labels_setup.py` | Tables and indexes (idempotent) |
| Ingestion | `ingest.py` | Streams the order book into PostgreSQL; rejects duplicate update ids; records receive time |
| Features | `compute_features.py` | mid_return, order imbalance, depth imbalance, spread, microprice in SQL; segment-aware |
| Labels | `compute_labels.py` | Smoothed and from-mid labels in SQL, within segments only |
| Export | `export_sequences.py` | Windows, longer-horizon and cost-aware labels, purge/embargo split, training-only standardisation |
| Model | `model.py` | CNN feature extractor + Transformer encoder + classifier (~21k parameters) |
| Training | `train.py` | Seeded, early stopping, JSON run log (config, git hash, data manifest, per-epoch metrics) |
| Evaluation | `evaluate.py` | Test-set metrics, calibration, three baselines |
| Backtest | `backtest.py` | Entry after the decision row, bid/ask fills, threshold chosen on validation, bootstrap CI, break-even fee |
| Sweep | `sweep.py` | Compares configurations on validation only; cannot read the test set |
| Final | `final.py` | Trains 3 seeds of one configuration and runs test once |
| Audit | `audit/lookahead_audit.py` | Reproduces the original numbers and the aligned ones |

All shared settings are in `config.py`. Summaries of every reported run are in `results/`.

## Running it

```bash
# database
docker run --name lob-db -e POSTGRES_USER=lobuser -e POSTGRES_PASSWORD=lobpass \
  -e POSTGRES_DB=lobdb -p 5433:5432 -d postgres:16

uv sync --group dev                  # Python 3.12, CUDA 12.8 torch
uv run python db_setup.py
uv run python features_setup.py
uv run python labels_setup.py
uv run python ingest.py              # leave running, Ctrl+C to stop

uv run python compute_features.py --full
uv run python compute_labels.py
uv run python export_sequences.py

uv run python sweep.py --feature-set core3                                   # validation only
uv run python final.py --config from_mid_h300_core3_base_s1_L100 --seeds 0 1 2  # test, once

uv run pytest                        # 89 tests
```

## Tech stack

Python · PyTorch · PostgreSQL · Docker · Binance WebSocket API · NumPy · scikit-learn · uv
