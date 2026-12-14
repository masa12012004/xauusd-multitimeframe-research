# XAUUSD Multitimeframe Research — A Gate System That Killed Its Own Strategy

A seven-phase spot-gold research pipeline (D1 → M1) where every phase has a
**pre-registered numeric gate**. Phases 0 through 3 passed. **Phase 4 failed on
deflated Sharpe and Phase 6 failed on four of six criteria, and the project
halted.**

That is the result. The repository publishes the gate files, the failing numbers
and the tearsheet, because a gate system that has never stopped anything is
decoration.

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Gates](https://img.shields.io/badge/gates-0--3%20PASS%20%7C%204%20%26%206%20FAIL-critical.svg)](#the-gate-record)
[![Deflated Sharpe](https://img.shields.io/badge/deflated%20Sharpe-0.0%20on%20all%206%20TFs-critical.svg)](#why-phase-4-failed)
[![Timeframes](https://img.shields.io/badge/timeframes-6%20signal%20%2B%201%20support-blue.svg)](#phase-0--data-and-viability)
[![Costs](https://img.shields.io/badge/cost%20model-measured-success.svg)](#the-cost-model-is-measured)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

---

## The gate record

| Phase | Status | The criterion that decided it |
|---|---|---|
| **0 · Data & viability** | ✅ **PASS** | H1+ coverage 98.54% (≥96%), cross-TF reconcile 0.0, unexplained gaps 0.107% (≤0.5%) |
| **1 · Features & leakage** | ✅ **PASS** | 0 true leak failures, 6 TFs built, **17 features quarantined** |
| **2 · Regimes** | ✅ **PASS** | Kruskal–Wallis on vol p ≈ 7.8e-25, mean regime duration 6.89 bars (≥5) |
| **3 · Baselines** | ✅ **PASS** | Vol QLIKE improvement 0.101 vs a 0.100 threshold — *passed by 0.001, see below* |
| **4 · Models** | ❌ **FAIL** | **OOS deflated Sharpe 0.0 vs a 0.8 threshold** → `HALT_AND_DIAGNOSE` |
| **5 · Portfolio** | ⬜ not reached | — |
| **6 · Backtest** | ❌ **FAIL** | Deflated Sharpe 0.024 (≥1.0), maxDD p95 **72.4%** (≤15%), Calmar 0.226 (≥0.8), positive WF windows 50% (≥70%) |

Phase 6 ran anyway as a diagnostic after Phase 4 halted. It confirmed the halt.

---

## Why Phase 4 failed

Six timeframes, each with a primary direction rule and a GBM meta-label filter
trained out-of-sample through purged K-fold, each evaluated over **27 combinatorially
purged CV paths**:

| TF | OOS Sharpe | **CPCV mean (27 paths)** | **Deflated Sharpe** | PBO | Candidate events | Trades taken | Take rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| D1 | 0.288 | 0.023 | **0.0** | 0.0 | 510 | 355 | 69.6% |
| H4 | 0.043 | 0.083 | **0.0** | 0.0 | 3,182 | 390 | 12.3% |
| H1 | 0.098 | −0.013 | **0.0** | 0.0 | 11,701 | 384 | 3.3% |
| M30 | −0.056 | −0.003 | **0.0** | 0.0 | 23,583 | 1,890 | 8.0% |
| M15 | 0.146 | 0.008 | **0.0** | 0.0 | 47,611 | 906 | 1.9% |
| M5 | 0.164 | 0.005 | **0.0** | 0.0 | 154,442 | 3,025 | 2.0% |

**This table is the entire argument for computing a deflated Sharpe.**

Read the first column alone and five of six timeframes look mildly positive, with
D1 at 0.288 — the sort of number that gets written up. Read the second column and
the mean across 27 independent CV paths is between −0.013 and +0.083, i.e.
indistinguishable from zero everywhere. Deflate for path count and trial count and
**every timeframe goes to exactly 0.0.**

Note what *did* pass: PBO is 0.0 on all six, expected calibration error is 0.0137 on
M5, and the meta-filter beats the unfiltered baseline on four of six timeframes
(most dramatically M5, where it lifts an unfiltered −0.358 to +0.164). The models
are **well-calibrated and not overfit**. They are well-calibrated, not-overfit models
of nothing. Those are different failures, and only the deflated Sharpe separates them.

### Calibration held up

| TF | ECE (holdout) | Base rate | AUC | n |
|---|---:|---:|---:|---:|
| M5 | **0.0137** | 13.0% | 0.664 | 77,221 |
| H1 | 0.0178 | 9.3% | 0.606 | 5,851 |
| M30 | 0.0213 | 11.3% | 0.645 | 11,792 |
| H4 | 0.0433 | 12.8% | 0.473 | 1,591 |
| M15 | 0.0617 | 23.7% | 0.678 | 23,806 |
| D1 | 0.1136 | 20.6% | 0.511 | 255 |

ECE under 0.02 on the three largest samples means the probabilities mean what they
say. D1's 0.1136 on 255 evaluation points and AUC 0.511 is the honest reading: not
enough daily events to calibrate anything.

---

## Phase 6, graded on the best segment and still failing

Each split was backtested independently from $5,000.

| Split | Window | CAGR | Sharpe | Max DD | Calmar | Trades | Hit rate | Profit factor | **Return** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 2020-08 → 2023-08 | −3.2% | −0.248 | 28.8% | −0.113 | 185 | 50.3% | 0.927 | **−9.07%** |
| Test | 2023-08 → 2025-06 | −10.2% | −0.668 | 27.0% | −0.396 | 109 | 42.2% | 0.806 | **−17.14%** |
| Validation | 2025-06 → 2026-08 | +6.8% | +0.228 | 29.3% | 0.226 | 90 | 53.3% | 1.066 | **+8.04%** |

**It lost money on train and on test and made money only on validation** — which is
the opposite shape from overfitting, and simply means there was no edge to fit. The
gate graded the *validation* segment, the one segment where it made money, and it
still failed four of six criteria.

Distributional shape, on all three splits: **skew −2.36 to −4.40, kurtosis 234 to
298**. The Monte-Carlo 95th-percentile max drawdown is **72.4%** against a 15%
limit. A Sharpe of +0.23 attached to a −4.4 skew and a 72% tail drawdown is not a
small positive result; it is a short-volatility payoff that has not yet met its
tail.

### Stress windows

| Window | Trades | Return | Max DD | Sharpe |
|---|---:|---:|---:|---:|
| 2022 rate shock | 44 | **+21.7%** | 5.7% | 0.405 |
| 2023 banking stress | 9 | +5.7% | 2.6% | 0.518 |
| **2024–25 gold parabola** | 41 | **−8.2%** | 14.7% | **−0.178** |
| 2020 COVID | 0 | *window not covered* | — | — |

The diagnostic that matters: **a vol-scaled momentum system lost 8.2% during the
largest gold bull run in the sample.** Whatever the exit logic is doing, it is not
holding trends — and the 2020 window is honestly marked as outside the data rather
than silently dropped.

---

## Phase 3 passed by 0.001, and the gate used the best timeframe

The Phase 3 gate records `vol_qlike_improvement: 0.101` against a threshold of
0.100. Here is every timeframe:

| TF | QLIKE HAR | QLIKE RW | **Improvement** | Mincer–Zarnowitz slope |
|---|---:|---:|---:|---:|
| **H4** | 0.1475 | 0.1641 | **+0.101** | 2.87 |
| H1 | 0.1450 | 0.1455 | +0.004 | 2.86 |
| D1 | 0.1543 | 0.1472 | −0.048 | 2.55 |
| M5 | 0.1229 | 0.1155 | −0.064 | 1.93 |
| M30 | 0.1765 | 0.1315 | −0.342 | 3.33 |
| M15 | 0.1930 | 0.1217 | **−0.585** | 2.82 |

**HAR beat a random walk on one timeframe out of six, and that one number is what
opened the gate.** On M15 and M30 the random walk wins decisively. This is a
cherry-pick in the gate logic and it is flagged here rather than left for a reader
to find — the criterion should have required the *median* improvement across
timeframes, not the maximum.

The Mincer–Zarnowitz slopes are all between 1.93 and 3.33 where an unbiased forecast
gives 1.0, so the forecasts are badly scaled even where they rank correctly.

---

## The leakage audit, and 17 quarantined features

`phase1_features/leakage_audit.py` is **mandatory and blocking**.

- **Shift test:** `max_abs_diff = 0.0` on all six timeframes. Every feature at time
  `t` is bitwise recomputable from data up to `t`.
- **Perfect-predictor test:** clean on H4, H1, M30, M15, M5. **Failed on D1**, where
  17 features scored single-feature OOS AUC between 0.654 and 0.697 against a 0.65
  threshold: `atr_10/20/60`, `natr_20/60`, `parkinson_20/60`, `gk_20/60`, `rs_20/60`,
  `yz_20/60`, `rv_60`, `bv_60`, `acf_1`, `acf_5`.

Every flagged feature is a volatility estimator or an autocorrelation term, which is
the signature of **volatility clustering predicting direction through the labelling**
rather than a true lookahead. All 17 were quarantined anyway. The gate recorded
`true_leak_failures: 0` *and* `quarantined_features: 17` as separate fields, so the
pass does not hide the exclusion.

The two tests most audits lack:

- **Future-shuffle test** — scramble only future rows, keep the index, rebuild, and
  require past features to be unchanged. Catches centred windows, full-sample `fit`,
  backfills.
- **Fold-hash test** — two folds with different training windows must produce a
  different `state_hash()` for *every* fitted component. The only one of the four
  that catches something fitted once on everything.

The perfect-predictor test thins samples to every horizon-th bar before scoring,
because overlapping labels inflate AUC and would make genuine features look like
leaks.

---

## Phase 0 — data and viability

6 years of XAUUSD, 2020-08 → 2026-08, seven timeframes down to M1.

| TF | Role | Median bar range | **Edge-to-cost ratio** | Verdict |
|---|---|---:|---:|---|
| D1 | regime | 2880.5¢ | 205.8 | VIABLE |
| H4 | regime | 1053.0¢ | 75.2 | VIABLE |
| H1 | structure | 497.0¢ | 35.5 | VIABLE |
| M30 | structure | 346.0¢ | 24.7 | VIABLE |
| M15 | execution | 242.0¢ | 17.3 | VIABLE |
| M5 | execution | 136.0¢ | 9.7 | VIABLE |
| **M1** | support | 56.0¢ | **4.0** | **SUPPORT_ONLY** |

The screen runs *before* any feature is built: measured round-trip cost 14¢ against
the median bar range, and M1 is excluded from signal generation on that basis rather
than after a disappointing backtest.

One detail from the gate notes worth copying into any MT5 project:

> *"Bars close-labeled (MT5 open-labeled input shifted +1 bar)."*

MT5 labels a bar by its open. Treating that label as the close is a one-bar
lookahead across the entire dataset, and it is fixed once in Phase 0 rather than
discovered in Phase 6.

### The cost model is measured

`config/costs.yaml` carries `measured: true`:

- Spread by hour of day: **8¢** through the liquid session, 10¢ at the 01:00 and
  23:00 boundaries, with a 120¢ event fallback
- **Swap: −57.67 long, +42.15 short**, triple on Wednesday rollover
- Commission $7 per lot round trip
- Slippage: 3¢ median / 10¢ p95 normal, **25¢ median / 120¢ p95 on events**
- **Measured round-trip cost 14¢**, against a 30¢ fallback

Phase 6 reports costs at 0.19–0.87% of gross, which passed its gate comfortably.
**This strategy was not killed by costs.** It was killed by not having an edge, which
is a cleaner diagnosis than most failed backtests get to make.

---

## Correction to an earlier version of this README

An earlier version of this file stated that no gate had been passed, that the cost
configuration contained illustrative placeholders including zero swap values, and
that nothing had been run for publication. **All three were wrong.** They were
carried over from a README written before the pipeline was run and before costs were
measured. The gate files, the measured cost model and the tearsheet in this commit
are the record.

---

## The validation library

`common/validation.py`, which the rest of this research portfolio ended up depending on:

| Function | Purpose |
|---|---|
| `anchored_walkforward` / `rolling_walkforward` | Expanding and fixed-window OOS folds |
| `purged_kfold_indices(t1, …)` | K-fold with purging and embargo, driven by a label-end series `t1` |
| `cpcv_paths(t1, n_groups, n_test)` | Combinatorially purged CV — the 27 paths above |
| `non_overlapping_mask(t1)` | Label uniqueness / effective sample size |
| `probabilistic_sharpe(sr, n, skew, kurt, …)` | Sharpe significance under non-normal returns |
| `deflated_sharpe(sr, n, skew, kurt, …)` | **Sharpe deflated for trial count — the metric that halted this project** |
| `pbo(oos_by_path, is_by_path)` | Probability of backtest overfitting |
| `stationary_bootstrap(x, n_boot, …)` | Block resampling preserving serial dependence |

`config/trial_ledger.json` is committed. Deflated Sharpe and PBO are both functions
of how many things you tried, so a reset ledger silently restores the overfitting
they exist to measure.

The Phase 6 gate carries its own bug tripwire:

> *"Sharpe > 3 ⇒ a bug (check intrabar fill, same-bar exec, label leakage,
> cross-phase fitting, swap)."*

---

## Architecture

```mermaid
flowchart TD
    A[MT5 history · 7 timeframes] --> B[Phase 0 · Validation + viability screen]
    B -->|PASS 98.5% coverage| C[Phase 1 · Features + BLOCKING leakage audit]
    C -->|PASS · 17 quarantined| D[Phase 2 · HMM regimes + BOCPD]
    D -->|PASS · p 7.8e-25| E[Phase 3 · HAR-RV, GARCH, L1 baselines]
    E -->|PASS by 0.001| F[Phase 4 · Meta-labelling, GBM, calibration]
    F -->|FAIL · deflated Sharpe 0.0| X[HALT AND DIAGNOSE]
    X -.diagnostic only.-> H[Phase 6 · Backtest, costs, stress]
    H -->|FAIL · 4 of 6 criteria| X
    G[Phase 5 · Portfolio and risk]:::skip
    classDef skip fill:#eee,stroke:#999,stroke-dasharray: 4 4
```

Phase 3 precedes Phase 4 deliberately: HAR-RV and GARCH are the baselines a model
must beat, so running them first makes the comparison pre-registered. Path
signatures (depth 2–3, self-contained numpy, no `iisignature`) are gated to M5/M15
and kept only if selection shows incremental value.

| Phase | Contents |
|---|---|
| 0 | MT5 acquisition, validation, resampling, event skeleton, viability screen |
| 1 | Fractional differentiation, realized/Parkinson/Garman–Klass/Rogers–Satchell/Yang–Zhang volatility, bipower variation, Hurst, microstructure, path signatures, selection, leakage audit |
| 2 | HMM regimes, Bayesian online change-point detection |
| 3 | HAR-RV (HARQ-J), GARCH family, L1 statistical signals |
| 4 | Triple-barrier labelling, meta-labelling, GBM + sequence models, isotonic/Platt calibration, conformal prediction, tuning with trial accounting |
| 5 | Signal fusion, Kelly sizing, CVaR risk engine, trade lifecycle *(not reached)* |
| 6 | Engine, cost model, statistics, Monte-Carlo max drawdown, stress windows, tearsheet |

---

## Reproduce

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -r requirements-models.txt   # LightGBM, PyTorch
```

```bash
python orchestrator.py --status          # read gate status
python orchestrator.py --phase 0         # acquire + validate via the MT5 terminal
python orchestrator.py --from 1 --to 6   # progress through the gates
```

Windows: `.venv\Scripts\python`. The MT5 dependency is Windows-only, and acquisition
needs a locally installed, logged-in terminal. Read
[`docs/data-and-configuration.md`](docs/data-and-configuration.md) first; `--force`
bypasses failed gates **for diagnostics only** and must never be read as validation.

**Committed:** all gate files, the leakage/stationarity/regime/vol-forecast/
calibration/deflated-Sharpe reports, split and stress performance, the trial ledger,
the measured cost model, per-split trade blotters and
`results_phase6/tearsheet.html` (398 KB, self-contained).
**Not committed:** feature, forecast and prediction parquets, and raw market data.

See [STRATEGY.md](STRATEGY.md) for the original 58 KB design specification.

---

## Limitations

1. **Phase 3's gate passed on the best of six timeframes.** HAR beat a random walk
   only on H4; on M15 and M30 the random walk wins decisively. The criterion should
   have been the median, and Phase 4 might never have been authorised.
2. **Six years of one instrument** — 2020-08 onward, which excludes COVID and so has
   no genuine liquidity-crisis window. The stress table says so.
3. **The event file is a recurring-event skeleton, not a verified economic calendar.**
   Gold is heavily news-driven, so this is material: the 25¢/120¢ event slippage
   numbers are being applied to approximate event times.
4. **Phase 5 was never run**, so no sizing or risk-engine behaviour has been
   exercised. Phase 6 used a simple sizing path.
5. **D1 has 255 calibration points and AUC 0.511.** Nothing at the daily frequency
   here is statistically meaningful; it is reported because it ran, not because it
   counts.
6. **Skew −4.4 and kurtosis 240 on the validation split** means Sharpe is close to
   meaningless for this return stream, and the maxDD p95 of 72.4% is the figure to
   read instead.

### What I would check first, as a reviewer

**(a)** Recompute the Phase 3 gate on the median QLIKE improvement and see whether
the project should have stopped one phase earlier. **(b)** Diagnose the 2024–25
parabola loss — a momentum system losing a parabolic trend points at exit logic or
at the vol-scaling denominator inflating during the move. **(c)** Verify
`deflated_sharpe` against a reference implementation, since a function that returns
exactly 0.0 on six independent inputs deserves a unit test before it is trusted to
halt a project.

---

## Related

Gold research continued in
**[`gold-strategy-validation`](https://github.com/masa12012004/gold-strategy-validation)**,
which carries the later measured results and figures.

## License

MIT — see [LICENSE](LICENSE).

**Not investment advice, and not a deployable strategy.** This pipeline failed its
own Phase 4 and Phase 6 gates and was halted. It is published for the gate design,
the leakage audit and the deflated-Sharpe result.
