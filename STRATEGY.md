# XAUUSD Multi-Timeframe Quantitative Trading System
## Master Strategy Document — v1.1

**Instrument:** XAUUSD (Spot Gold vs USD)
**Timeframes:** D1, H4 (regime) → H1, M30 (structure) → M15, M5, M1 (execution)
**Objective function:** Maximize risk-adjusted return subject to a hard drawdown constraint.
**Data source:** MetaTrader 5 terminal (local), full available history.

---

## 0. Design Philosophy — Read This Before Anything Else

### 0.1 What this system is optimized for

The stated goal is "profit every week with minimal drawdown." These two goals are in
direct mathematical conflict, and the resolution matters more than any model choice.

A strategy forced to produce weekly profit must take trades in weeks with no edge.
Trades with no edge have negative expectancy after spread + commission + slippage.
Forcing weekly profit therefore *guarantees* a negative drift, which is then masked
by short-vol behavior (many small wins, rare catastrophic loss). This is the payoff
profile of every blown-up retail gold account.

**This system instead optimizes:**

```
maximize   E[terminal log-wealth]
subject to P(MaxDD > 12%) < 5%          (hard constraint)
           P(daily loss > 2.5%) < 1%     (hard constraint)
           turnover ≤ capacity limit     (execution constraint)
```

The consequence: **the system will have losing weeks.** Roughly 35–42% of weeks
will be negative in any honest gold system. Approximately 15–25% of weeks it will
place zero or near-zero trades because no regime filter is satisfied. Flat weeks are
a feature. The edge is in the conditional distribution, not the unconditional one.

### 0.2 The complexity hierarchy (enforced, not suggested)

Every phase must justify complexity against a simpler baseline. The ladder:

| Level | Method class | Must beat |
|---|---|---|
| L0 | Buy-and-hold gold, and "always flat" | — |
| L1 | Simple statistical rules (z-score, breakout, vol filter) | L0 |
| L2 | Econometric (GARCH family, HAR-RV, VECM, Markov-switching) | L1 |
| L3 | Gradient-boosted trees (LightGBM/XGBoost) on engineered features | L2 |
| L4 | Deep sequence models (TCN, LSTM/GRU, Transformer) | L3 |
| L5 | Stochastic / continuous-time models (rough vol, Hawkes, neural SDE) | L4 |
| L6 | Hybrid mathematical + ML ensemble | L5 |
| L7 | Adaptive / RL execution and sizing layer | L6 |

**Promotion rule:** a level is only promoted into the live ensemble if it beats the
level below it on *out-of-sample, cost-adjusted, deflated Sharpe* with the improvement
surviving a stationary bootstrap at p < 0.05 after multiple-testing correction.

If L3 beats L4 — which happens often on 20 years of gold data — **the deep learning
layer is dropped.** You asked for DL used "strictly"; the correct strict use of DL is
to hold it to the same evidentiary bar as everything else. LSTM/GRU/CNN are all
implemented in Phase 4, but they earn their weight or they get zero weight.

### 0.3 The data-size reality for deep learning

MT5 will typically give you, for XAUUSD:

| TF | Approx. bars available | Independent "events" |
|---|---|---|
| D1 | ~5,000–7,000 | ~250 regime episodes |
| H4 | ~30,000 | ~1,500 |
| H1 | ~120,000 | ~6,000 |
| M30 | ~200,000 (broker-dependent) | — |
| M15 | ~300,000 | — |
| M5 | ~800,000 | — |
| M1 | ~2–4M (often only 3–10 yrs) | — |

A D1 LSTM trained on 6,000 bars with 40 features has more parameters than
observations. That is not a model, it is a memorization device. **Therefore:**

- **D1 / H4** → L1–L2 only (econometric, regime, Bayesian). No deep nets.
- **H1 / M30** → L2–L3 (GBM on features), small TCN permitted with heavy regularization.
- **M15 / M5 / M1** → L3–L5, where sample size supports sequence models.

Deep learning is applied where the data density supports it. This is not a limitation
of ambition; it is what an institutional research desk actually does.

### 0.4 Structural facts about XAUUSD that drive the design

1. **Gold is a macro-driven, dual-regime asset.** It trades as a real-rate instrument
   (inverse to US 10y real yield) most of the time, and flips to a pure fear asset
   during stress. A single model cannot capture both. → mandatory regime layer.
2. **Session structure is extreme.** Asia is mean-reverting and thin; London open is
   the primary volatility injection; NY overlap carries the trend; post-NY-close is
   noise. → session must be a first-class feature, not an afterthought.
3. **Event risk dominates.** CPI, FOMC, NFP, and PCE releases produce 5–15 sigma
   ticks with spread widening to 50–200 cents. → event blackout is non-negotiable
   and must be enforced in the backtest, not just live.
4. **Costs are large relative to edge.** Typical retail: 15–35 cents spread + slippage.
   On M1/M5 this consumes most naive edges. → cost model must be built before models.
5. **Volatility is rough.** Estimated Hurst on gold realized vol is ≈ 0.10–0.15,
   consistent with the rough-volatility literature. This is exploitable for vol
   forecasting (Phase 3) and for sizing (Phase 5).

### 0.5 Timeframe viability screen — run this before writing a single model

You asked for M1 through D1. Before building anything, compute for each timeframe:

```
edge_to_cost(TF) = E[|ΔP|] over 1 bar  /  round_trip_cost
                 = mean_bar_range(TF)  /  (spread + 2·slippage + commission)
```

Typical XAUUSD numbers at retail (spread 15–35 cents, so round-trip ≈ 25–50 cents):

| TF | Median bar range | Round-trip cost | Ratio | Verdict |
|---|---|---|---|---|
| M1 | ~8–20 cents | ~30 cents | **0.3–0.7** | **Not tradeable at retail spreads** |
| M5 | ~25–50 cents | ~30 cents | 0.8–1.7 | Marginal — needs ≤ 15c spread |
| M15 | ~50–90 cents | ~30 cents | 1.7–3.0 | Viable with strong filtering |
| M30 | ~70–130 cents | ~30 cents | 2.3–4.3 | Viable |
| H1 | ~100–200 cents | ~30 cents | 3.3–6.7 | Comfortable |
| H4 | ~300–600 cents | ~30 cents | 10–20 | Comfortable |
| D1 | ~1500–3000 cents | ~30 cents | 50–100 | Cost-irrelevant |

A ratio below ~2 means you must correctly predict more than half of the entire bar's
movement just to break even. No model does that. **The honest conclusion is that M1
gold is a research artifact, not a strategy, unless you have institutional spreads
(2–5 cents) and colocation.**

**Therefore M1 is demoted.** It is retained in the pipeline for exactly two purposes:
1. **Intrabar fill resolution** in the Phase 6 backtest (which barrier hit first).
2. **Microstructure feature construction** for M5/M15 models (tick imbalance, realized
   kernels, Hawkes intensity).

It is **not** a signal-generating timeframe. M5 is provisional and must clear a stricter
gate than the others. If your broker's measured spread from Phase 0 tick data exceeds
20 cents on average, **M5 is dropped too** and the system runs M15 → D1.

This is the single most valuable thing in this document. Most retail systems die here
and never find out why — they attribute cost death to "bad model" and go buy a bigger
GPU. Compute this in Phase 0 and let the data decide which timeframes survive.

### 0.6 The Global Fitting Protocol — cross-phase leakage

**This is the highest-severity bug risk in the entire architecture and it is invisible
to the Phase 1 leakage audit.**

The Phase 1 audit checks that a feature at time *t* uses only data ≤ *t*. It cannot
catch a different, worse leak: **a model in an early phase being fit on the full
history and then feeding a later phase.**

Concretely, all of these are leaks that will produce a beautiful, completely fake backtest:

- Fitting the Phase 2 HMM on 2005–2026, then using its regime labels as a Phase 4
  feature for a 2010 sample. The HMM's transition matrix encodes the 2020 crash.
- Fitting the Phase 3 HAR-RV / GARCH / rough-vol model on the full sample and using
  its forecasts to set triple-barrier widths in Phase 4.
- Computing fractional-differentiation `d`, feature-selection rankings, normalization
  statistics, or PCA loadings on the full sample.
- Fitting the Phase 4 calibration map (isotonic/Platt) on data overlapping the test set.
- Fitting the Phase 5 EVT tail parameters or Kelly fractions on the full sample.

**The rule: every fitted object in every phase is a function of a training window and
must be re-fit inside each walk-forward fold.** Nothing crosses the fold boundary
except code and hyperparameter *search ranges*.

Implementation requirement — every phase module exposes:

```python
class PhaseComponent:
    def fit(self, data_up_to: pd.Timestamp) -> None: ...
    def transform(self, data: pd.DataFrame) -> pd.DataFrame: ...
    def state_hash(self) -> str:   # hash of (code_version, train_window, params)
```

The orchestrator drives the walk-forward loop at the **top level**, calling
`fit(train_end)` on Phases 1→5 in sequence for each fold, then evaluating. Phases are
not run once end-to-end and then backtested; the entire stack is re-fit per fold.

**Cost:** this makes the pipeline roughly 20–40× more expensive to run. Budget for it.
It is not optional. A pipeline that runs Phase 0→6 once, linearly, with each phase fit
on all data, is a lookahead machine that will report Sharpe 3+ and lose money live.

`leakage_audit.py` therefore gains a second test: **the fold-hash test.** For any two
walk-forward folds with different training windows, every fitted component's
`state_hash()` must differ. Identical hashes across folds mean something was fit once
globally — hard fail.

---

## 1. Repository Layout

```
xauusd_system/
│
├── STRATEGY.md                     ← this document
├── config/
│   ├── config.yaml                 ← single source of truth, all params
│   ├── costs.yaml                  ← spread/commission/slippage/swap model
│   └── events.csv                  ← macro calendar (CPI/FOMC/NFP/PCE)
│
├── phase0_data/
│   ├── mt5_fetch.py
│   ├── validate.py
│   └── resample.py
├── results_phase0/
│   ├── raw/XAUUSD_{TF}.csv
│   ├── clean/XAUUSD_{TF}.parquet
│   ├── data_quality_report.json
│   └── PHASE0_GATE.json
│
├── phase1_features/
│   ├── microstructure.py
│   ├── volatility.py
│   ├── statistical.py
│   ├── regime_features.py
│   ├── fracdiff.py
│   ├── signature.py
│   └── leakage_audit.py
├── results_phase1/
│   ├── features_{TF}.parquet
│   ├── feature_catalog.json
│   ├── leakage_report.json
│   ├── stationarity_report.json
│   └── PHASE1_GATE.json
│
├── phase2_regime/
│   ├── hmm_regime.py
│   ├── markov_switching.py
│   ├── changepoint.py
│   ├── rmt_correlation.py
│   └── regime_ensemble.py
├── results_phase2/
│   ├── regime_labels_{TF}.parquet
│   ├── transition_matrix.json
│   ├── regime_conditional_stats.json
│   └── PHASE2_GATE.json
│
├── phase3_baselines/
│   ├── l1_statistical.py
│   ├── l2_econometric.py
│   ├── har_rv.py
│   ├── garch_family.py
│   ├── rough_vol.py
│   └── baseline_report.py
├── results_phase3/
│   ├── baseline_signals_{TF}.parquet
│   ├── vol_forecasts_{TF}.parquet
│   ├── baseline_performance.json
│   └── PHASE3_GATE.json
│
├── phase4_models/
│   ├── labeling.py                 ← triple-barrier + meta-labeling
│   ├── cv.py                       ← purged CPCV + embargo
│   ├── gbm_model.py                ← L3
│   ├── seq_models.py               ← LSTM/GRU/BiLSTM/CNN-LSTM/TCN/Transformer
│   ├── neural_sde.py               ← L5 optional
│   ├── calibration.py
│   ├── uncertainty.py              ← conformal + deep ensemble
│   └── ensemble.py
├── results_phase4/
│   ├── model_zoo/
│   ├── oos_predictions_{TF}.parquet
│   ├── model_comparison.json
│   ├── calibration_report.json
│   ├── deflated_sharpe.json
│   └── PHASE4_GATE.json
│
├── phase5_portfolio/
│   ├── signal_fusion.py            ← multi-TF combination
│   ├── position_sizing.py          ← fractional Kelly + vol targeting
│   ├── risk_engine.py              ← EVT, CVaR, DD governor
│   ├── execution_model.py          ← impact, slippage, Almgren-Chriss
│   └── portfolio.py
├── results_phase5/
│   ├── target_positions.parquet
│   ├── risk_report.json
│   ├── sizing_diagnostics.json
│   └── PHASE5_GATE.json
│
├── phase6_backtest/
│   ├── engine.py                   ← event-driven, bar-by-bar
│   ├── cost_model.py
│   ├── walkforward.py
│   ├── stats.py
│   ├── stress.py
│   └── report.py
├── results_phase6/
│   ├── equity_curve.parquet
│   ├── trades.csv
│   ├── weekly_pnl.csv
│   ├── performance_report.json
│   ├── stress_results.json
│   ├── tearsheet.html
│   └── PHASE6_GATE.json
│
├── orchestrator.py                 ← reads GATE files, controls progression
└── logs/
```

### 1.1 Config schema (single source of truth)

No magic numbers in code, ever. Every threshold in this document lives in `config.yaml`
so that the sensitivity analysis in Phase 6 can perturb them programmatically.

```yaml
symbol: XAUUSD
timezone: UTC
timeframes:
  D1:  {role: regime,    models: [L1, L2],         min_bars: 3000}
  H4:  {role: regime,    models: [L1, L2],         min_bars: 15000}
  H1:  {role: structure, models: [L2, L3],         min_bars: 50000}
  M30: {role: structure, models: [L2, L3],         min_bars: 80000}
  M15: {role: execution, models: [L3, L4],         min_bars: 150000}
  M5:  {role: execution, models: [L3, L4], status: provisional}
  M1:  {role: support,   models: [],      status: no_signal}   # see §0.5

labeling:
  method: triple_barrier
  k_upper: 2.0
  k_lower: 1.5
  horizon_bars: {D1: 5, H4: 12, H1: 24, M30: 32, M15: 48, M5: 60}
  event_sampling: cusum
  cusum_threshold_sigma: 1.0

cv:
  method: combinatorial_purged
  n_groups: 8
  n_test_groups: 2
  embargo_pct: 0.02

risk:
  vol_target_annual: 0.11
  kelly_fraction: 0.25
  max_drawdown_limit: 0.12
  daily_loss_limit: 0.025
  dd_governor: {0.04: 0.75, 0.07: 0.50, 0.09: 0.25, 0.12: 0.00}
  event_blackout_minutes: 30

gates:
  phase3: {min_qlike_improvement: 0.10, require_positive_baseline: true}
  phase4: {min_deflated_sharpe: 0.80, max_pbo: 0.35, max_ece: 0.05}
  phase6: {min_deflated_sharpe: 1.00, max_dd_p95: 0.15, min_calmar: 0.80}
```

`costs.yaml` is populated **from measured Phase 0 tick data**, not from assumptions:
spread by hour-of-day and day-of-week, commission per lot, slippage distribution
(median and 95th percentile, separately for normal and event windows), and swap
long/short pulled from `mt5.symbol_info()`.

### 1.2 The gate mechanism (how the system "reads outputs and decides")

Every phase writes `PHASE{n}_GATE.json`:

```json
{
  "phase": 4,
  "timestamp": "2026-08-21T10:00:00Z",
  "status": "PASS",
  "criteria": {
    "oos_deflated_sharpe":      {"value": 1.34, "threshold": 0.80, "pass": true},
    "pbo":                      {"value": 0.21, "threshold": 0.35, "pass": true},
    "cost_adjusted_sharpe":     {"value": 1.02, "threshold": 0.70, "pass": true},
    "beats_previous_level":     {"value": true, "pass": true},
    "regime_stability_ratio":   {"value": 0.71, "threshold": 0.60, "pass": true},
    "calibration_ece":          {"value": 0.031,"threshold": 0.05, "pass": true}
  },
  "next_action": "PROCEED_TO_PHASE_5",
  "artifacts": ["results_phase4/ensemble_v3.pkl"],
  "notes": "Transformer dropped (weight 0.00). Final ensemble: LightGBM 0.55, TCN 0.30, HAR-RV-vol-scaler 0.15."
}
```

`orchestrator.py` refuses to run phase *n+1* unless `PHASE{n}_GATE.json.status == "PASS"`.
On `FAIL` it writes a diagnostic and halts. On `WARN` it proceeds but flags the run as
non-deployable. This is the "AI reads the outputs and moves forward if good" mechanism —
made explicit and auditable rather than implicit.

---

## 2. PHASE 0 — Data Acquisition & Integrity

### 2.1 Purpose
Get the maximum available history for all 7 timeframes out of MT5, validate it, and
freeze it. Everything downstream inherits these errors, so this phase is the highest-
leverage one in the system and the one most people skip.

### 2.2 Fetch logic

Use `MetaTrader5` Python package. Key points:

- `mt5.copy_rates_from_pos(symbol, tf, 0, N)` with N stepped upward until the return
  count stops growing — this discovers the true broker limit rather than assuming it.
- Chunked backward pagination via `copy_rates_from(symbol, tf, datetime_cursor, chunk)`
  to walk past any single-call cap, deduplicating on `time`.
- Also pull `copy_ticks_range` for the most recent 6–24 months where available. Ticks
  give true spread and are required for an honest M1/M5 cost model. If ticks are
  unavailable, the M1 and M5 strategies must be marked `LOW_CONFIDENCE` permanently.
- Resolve broker server time → UTC. Gold brokers vary between GMT+2 and GMT+3 with
  DST shifts. **Getting this wrong shifts every session feature and silently destroys
  the London/NY logic.** Verify by locating the daily volume trough (should be ~21:00–22:00 UTC).
- Record `symbol_info`: `point`, `digits`, `trade_tick_value`, `volume_min`,
  `volume_step`, `trade_contract_size`, `swap_long`, `swap_short`. Persist to config.

### 2.3 Validation battery

| Check | Action on failure |
|---|---|
| Monotonic timestamps, no duplicates | dedupe, log |
| OHLC consistency (L ≤ O,C ≤ H) | drop bar, log |
| Gap detection vs expected session calendar | classify weekend / holiday / broker outage |
| Zero-volume or zero-range bars | flag; exclude from vol estimation |
| Price jumps > 10σ of local vol | flag as event or bad tick; cross-check across TFs |
| Cross-TF reconciliation (M5 aggregated == M15) | hard fail if mismatch > 0.1% of bars |
| Sunday-open gap distribution | store separately — needed for gap-risk modeling |

### 2.4 Outputs → `results_phase0/`
- `clean/XAUUSD_{TF}.parquet` — canonical, UTC-indexed, typed float32/float64.
- `data_quality_report.json` — bar counts, coverage %, gap census, anomaly list.
- `spread_profile.json` — spread by hour-of-day and by day-of-week from tick data.
- `PHASE0_GATE.json`

**Gate criteria:** ≥ 99.5% expected-bar coverage on H1+; cross-TF reconciliation passes;
timezone verified; no unexplained gaps > 4 bars outside weekends/holidays.

---

## 3. PHASE 1 — Feature Engineering

### 3.1 Principle
Features are hypotheses. Each feature must have a written economic or microstructural
rationale in `feature_catalog.json`. Features without a rationale are removed —
they contribute only to the multiple-testing burden.

### 3.2 Feature families

**A. Returns & memory**
- Log returns at h ∈ {1,2,3,5,8,13,21} bars.
- **Fractional differentiation** (López de Prado): find minimum `d` such that ADF
  rejects unit root while retaining maximum memory. For gold prices `d` ≈ 0.35–0.55.
  This is the single most important transform in the whole feature set — it gives you
  a stationary series that still remembers the level, which raw returns do not.
- Autocorrelation of returns at lags 1..10, rolling.
- Hurst exponent (R/S and DFA), rolling 250 bars.
- Variance ratio statistic (Lo–MacKinlay) — trend vs mean-reversion diagnostic.

**B. Volatility (the core of the system)**
- Realized volatility: sum of squared intrabar returns, multiple windows.
- **Bipower variation** and **tripower quarticity** → jump-robust vol.
- **Jump component** = RV − BV, thresholded. Gold jumps carry information about
  the *next* session's vol, not its direction.
- Realized kernels (Barndorff-Nielsen) for noise-robust HF vol on M1/M5.
- Parkinson, Garman–Klass, Rogers–Satchell, Yang–Zhang range estimators.
- Realized skewness and kurtosis (rolling).
- **Vol-of-vol**, and the log-RV increment series used for Hurst estimation.
- ATR and normalized ATR (ATR / price) — the sizing primitive.
- Vol term structure: RV(short) / RV(long) ratio across all 7 TFs.

**C. Microstructure (M1/M5/M15)**
- Spread level and spread z-score (from tick data).
- **Tick imbalance**, volume imbalance, dollar imbalance bars.
- Order-flow proxy: tick-rule signed volume (Lee–Ready style classification).
- **Roll spread estimator** and Corwin–Schultz high-low spread estimator.
- **Kyle's lambda** proxy: regression of |return| on signed volume, rolling.
- Amihud illiquidity.
- **Hawkes intensity** of large-tick events — captures self-exciting bursts around
  London open and news. Fit with exponential kernel; use branching ratio as a feature.

**D. Regime & macro context**
- Session dummies: Sydney / Tokyo / London / NY-overlap / NY-late, in UTC.
- Time-to-next-event and time-since-last-event (from `events.csv`).
- Day-of-week, week-of-month (gold has month-end flow effects).
- Rolling correlation to DXY and US10Y proxies if you can source them; if not, use
  intraday gold's own vol-regime as the substitute.
- Realized correlation eigenstructure across the 7 timeframes (RMT-cleaned).

**E. Structural**
- Distance to rolling swing highs/lows in ATR units (not in dollars).
- Volume-profile / VWAP deviation, session VWAP and anchored VWAP z-scores.
- Higher-timeframe trend state projected onto lower TF (D1 and H4 state as features
  for M15 — this is how multi-timeframe alignment enters the model).

**F. Advanced transforms (used only where they earn their place)**
- **Wavelet decomposition** (MODWT, Daubechies) energy per scale — separates
  trend/noise without lookahead. Must use a *causal* transform, not centered.
- **Path signatures** (depth 3–4, log-signature) over normalized OHLC paths on M5/M15.
  Genuinely useful for irregular/path-dependent structure; expensive, so gated on
  showing incremental value over the base feature set.
- Fourier features for time-of-day (sin/cos at multiple harmonics) — better than
  raw hour dummies for smooth intraday effects.

### 3.3 Leakage audit (mandatory, blocking)

`leakage_audit.py` runs three tests on every feature:

1. **Shift test.** Every feature at time *t* must be computable from data ≤ *t*. Verify
   by recomputing on a truncated series and asserting bitwise equality.
2. **Future-shuffle test.** Shuffle all future data; features must not change.
3. **Perfect-predictor test.** Fit a single-feature model per feature; anything with
   OOS AUC > 0.65 on raw price direction is almost certainly leaking. Investigate, do
   not celebrate.

Common leaks specific to this design: centered rolling windows, non-causal wavelets,
`fillna(method='bfill')`, normalization statistics computed on the full sample,
resampling with `label='left'` vs `'right'` errors, and the event calendar being
joined on the wrong side of the release timestamp.

### 3.4 Feature selection
- Remove |ρ| > 0.95 clusters via hierarchical clustering on the correlation-distance
  matrix (this also gives the cluster structure needed later for HRP).
- **MDA (mean decrease accuracy) with purged CV**, not sklearn's default impurity
  importance which is biased toward high-cardinality features.
- Cluster-level MDI to handle substitution effects among correlated features.
- Mutual information for non-linear screening.
- Target: ~40–80 surviving features per timeframe. More than that on 6,000 D1 bars
  is fitting noise.

### 3.5 Outputs → `results_phase1/`
Feature matrices per TF, catalog with rationale + selection scores, leakage report,
stationarity (ADF/KPSS) report, `PHASE1_GATE.json`.

**Gate:** zero leakage failures; all features stationary or explicitly justified;
feature count within bounds; no feature with OOS single-feature AUC > 0.65.

---

## 4. PHASE 2 — Regime Identification

### 4.1 Rationale
Gold's return distribution is a mixture. Fitting one model across the mixture produces
a model that is wrong in every component. The regime layer is what actually delivers
the drawdown reduction you asked for — more than any model architecture will.

### 4.2 Methods (ensembled, not chosen)

1. **Gaussian HMM** (3–4 states) on [fracdiff return, log-RV, RV ratio, skew].
   States typically resolve to: *low-vol drift*, *trending*, *high-vol stress*, *chop*.
   Fit on D1 and H4. Use `predict_proba` (filtered, not smoothed — smoothed is
   lookahead) as continuous features.
2. **Markov-switching AR / MS-GARCH** on returns — gives regime-conditional mean and
   variance parameters directly.
3. **Bayesian Online Change-Point Detection** (Adams–MacKay) on the log-RV series.
   Provides run-length posterior → a real-time "how stable is the current regime"
   signal. This is the best early-warning input for de-risking.
4. **CUSUM filter** on fracdiff prices — also serves as the event-sampling mechanism
   for Phase 4 labeling.
5. **Vol-regime tercile classification** from the Phase 3 vol forecast (simple, robust,
   and frequently the best single regime signal — include it as the L1 baseline).

### 4.3 Regime ensemble
Combine into a soft regime posterior via a Dirichlet-weighted average, weights fit on
in-sample regime-conditional Sharpe stability. Output a `regime_confidence` scalar in
[0,1] used directly by the Phase 5 sizing layer.

### 4.4 Regime-conditional statistics
For each regime, compute and persist: mean return, vol, skew, kurtosis, autocorrelation,
best-performing baseline signal type, average spread, and average max adverse excursion.
This table is a deliverable in itself — it tells you *which strategy family to run in
which regime*, which is the core of the whole system.

**Gate:** regimes must be economically distinguishable (Kruskal–Wallis p < 0.01 on
regime-conditional vol AND on return autocorrelation); mean regime duration ≥ 5 bars
(shorter means you're fitting noise, not regimes); transition matrix stable across
walk-forward folds.

---

## 5. PHASE 3 — Baselines & Volatility Engine

### 5.1 L1 statistical baselines (these are the benchmark everything must beat)
- Donchian/ATR breakout, regime-filtered.
- Bollinger z-score mean reversion, restricted to the HMM chop state.
- Session-open range breakout (London open — historically the strongest single
  intraday gold effect).
- Momentum: 20/60/120-bar cross-sectional-in-time momentum with vol scaling.
- **Always-flat** and **buy-and-hold** — these are real benchmarks. If nothing beats
  buy-and-hold gold cost-adjusted, the honest answer is to hold gold.

### 5.2 L2 econometric layer

**Volatility forecasting** — the most reliably predictable quantity in this market and
the backbone of both sizing and the drawdown constraint:
- **HAR-RV** (Corsi): daily/weekly/monthly RV components. Extend to **HAR-RV-J**
  (jump component) and **HAR-RV-CJ** (continuous/jump separated) and **HARQ**
  (quarticity-adjusted). On gold, HARQ-J is a genuinely strong forecaster and hard to beat.
- **GARCH family**: GARCH(1,1), EGARCH, GJR-GARCH with skewed-t innovations. Fit on
  D1/H4. Use for the leverage-effect asymmetry.
- **Rough volatility**: estimate Hurst H from the scaling of the q-th moments of
  log-RV increments. Expect H ≈ 0.10–0.15. Fit a **rough Bergomi**-style forecaster;
  its multi-horizon vol term-structure forecast is materially better than GARCH at
  short horizons. Use the hybrid scheme for simulation in Phase 6 stress tests.
- **Realized-kernel** based intraday vol on M1/M5.

**Direction (weak, but useful as prior):**
- VAR / VECM if you have a cointegrating partner series.
- Markov-switching AR mean estimates per regime.

### 5.3 Vol forecast is a first-class output
`vol_forecasts_{TF}.parquet` feeds:
- Phase 4 (triple-barrier widths scale with forecast vol),
- Phase 5 (vol targeting, position size),
- Phase 6 (stress scenario generation).

**Gate:** vol forecast beats a random-walk RV benchmark on QLIKE and MSE by ≥ 10%,
and Mincer–Zarnowitz regression gives slope not statistically different from 1.
At least one L1 baseline must show positive cost-adjusted expectancy in at least one
regime — otherwise there is no edge to model and the correct action is to stop.

---

## 6. PHASE 4 — Machine Learning & Deep Learning

### 6.1 Labeling — get this right or nothing else matters

**Triple-barrier method** with volatility-scaled barriers:
- Upper barrier: `+k_u · σ̂_t · √h`
- Lower barrier: `−k_l · σ̂_t · √h`
- Vertical barrier: `h` bars
- `σ̂_t` from the Phase 3 forecast, **not** trailing realized vol (trailing vol lags
  regime shifts and mislabels exactly the bars that matter most).
- Asymmetric `k_u ≠ k_l` to encode the actual risk-reward you intend to trade.

**Event sampling:** label only on CUSUM-filter events, not every bar. Bar-by-bar
labeling on M5 produces massively autocorrelated, redundant samples that inflate
apparent sample size by ~50×. This inflation is the number-one reason retail ML
backtests look brilliant and fail live.

**Sample weights:** by *uniqueness* (average label overlap) and by absolute return
attribution, per López de Prado. Non-overlapping-adjusted.

**Meta-labeling (critical architecture choice):**
- **Primary model** decides *direction* — use the L1/L2 baselines from Phase 3.
- **Secondary (meta) model** decides *whether to take the trade* — binary, trained on
  whether the primary signal would have hit its profit barrier.

**Meta-model training protocol (easy to get wrong, fatal if you do):**
The meta-model must be trained on the primary model's **out-of-sample** signals. If you
fit the primary model on 2010–2020 and then generate its signals over 2010–2020 to
train the meta-model, the meta-model learns to filter *in-sample* primary predictions —
which are systematically better than the live ones. The filter it learns is then
calibrated to a signal quality that will never occur again.

Correct procedure: generate primary signals via inner purged CV, so every primary
signal used for meta-training was produced by a model that never saw that bar. Then
train the meta-model on those. Two nested purged loops, not one.

This split is the highest-value structure in the whole system for your stated goal.
Direction prediction in gold is near-unpredictable (realistic OOS AUC 0.51–0.55).
*Trade-quality* prediction is meaningfully predictable (OOS AUC 0.58–0.65). Filtering
out the bad half of a break-even signal converts it into a profitable one, and it does
so by **removing trades — which directly reduces drawdown.** Precision, not recall, is
the objective here.

### 6.2 Cross-validation — purged, embargoed, combinatorial

Standard k-fold on time series is invalid. Use:
- **Purged K-Fold**: remove training samples whose label horizon overlaps the test set.
- **Embargo**: additionally drop `pct_embargo` (≈ 1–2% of samples, or ≥ the max label
  horizon) after each test fold to kill serial-correlation leakage.
- **Combinatorial Purged CV (CPCV)**: N=8 groups, k=2 test groups → 28 backtest paths.
  Produces a *distribution* of Sharpe ratios, not a point estimate. This distribution
  is what you use for the **Probability of Backtest Overfitting (PBO)**.
- **Walk-forward** as the final, most-honest evaluation (Phase 6).

### 6.3 L3 — Gradient boosted trees (the workhorse)
LightGBM and XGBoost with:
- Monotonic constraints where economically justified (e.g. higher forecast vol should
  not increase position confidence).
- `scale_pos_weight` from the uniqueness weights.
- Optuna hyperparameter search **inside** the purged CV, nested, with the outer loop
  untouched. Search budget logged for the deflated-Sharpe multiple-testing correction.
- SHAP for interpretation, computed on OOS folds only.

On 6–8 years of H1/M15 data with 60 features, this will usually be the best single model.
Expect it to be. That is a finding, not a failure.

### 6.4 L4 — Deep sequence models (as you requested, held to the bar)

All implemented in `seq_models.py`, all trained on M15/M5/M1 where sample size permits:

| Architecture | Role | Notes |
|---|---|---|
| **ANN / Residual MLP** | tabular baseline | with GELU, LayerNorm, dropout |
| **1D CNN** | local pattern extraction | causal padding, mandatory |
| **Dilated Causal TCN** | long receptive field, cheap | WaveNet-style; usually best DL model here |
| **LSTM** | sequence memory | 1–2 layers, 32–64 units. Bigger overfits. |
| **GRU** | LSTM alternative | fewer params → often better on this data size |
| **BiLSTM** | ⚠️ **lookahead** | Only valid on a fully-contained past window. Never across the prediction boundary. Implemented, but flagged. |
| **CNN-LSTM / CNN-GRU** | hybrid | CNN extracts local features, RNN sequences them |
| **Transformer encoder** | attention | RoPE, pre-LN, causal mask. Needs the most data → M1/M5 only. |
| **Cross-asset / cross-TF attention** | multi-TF fusion | attends across the 7 TF representations |
| **Neural SDE / Neural CDE** | continuous-time | L5; handles irregular sampling; optional |
| **State-space (S4/Mamba-style)** | long-range, efficient | strong alternative to Transformer at this scale |

**Training discipline (all of it enforced in code):**
- **Optimizer:** AdamW, decoupled weight decay 1e-2 to 1e-4.
- **LR schedule:** linear warmup (5–10% of steps) → cosine decay. Warmup is not
  optional for the Transformer; without it, attention entropy collapses early and
  the model never recovers.
- **LR range test** to set the peak LR rather than guessing.
- **Gradient clipping** at global norm 1.0 — financial data has fat tails and will
  produce exploding gradients on the 5σ bars.
- **Normalization:** pre-LN for Transformers (post-LN is unstable at this depth
  without careful warmup); RMSNorm as the cheaper alternative; **never BatchNorm**
  on sequences with regime-varying statistics.
- **Initialization:** He for ReLU-family, Xavier for tanh/sigmoid gates, orthogonal
  for recurrent weights, residual-branch scaling by 1/√(2L).
- **Regularization:** dropout 0.1–0.3, stochastic depth on deep residual stacks,
  label smoothing 0.05 on classification, early stopping on the purged validation fold.
- **Ensembling:** 5–10 seeds per architecture. Seed variance on financial DL is large;
  a single seed's result is not evidence of anything.

**Loss functions — do not default to MSE/cross-entropy:**
- Classification: focal loss (class imbalance from meta-labeling) or label-smoothed BCE.
- Regression: Huber (fat tails destroy MSE).
- Distributional: quantile/pinball loss at τ ∈ {0.05, 0.25, 0.5, 0.75, 0.95} — gives
  you prediction intervals for free, which feed position sizing.
- **Custom trading objective** (used carefully, as a fine-tuning stage only):
  ```
  L = −E[r_net] + λ_v · σ(r_net) + λ_d · E[DD] + λ_t · turnover + λ_c · cost
  ```
  Do **not** directly optimize Sharpe. Sharpe is a ratio of sample estimates; gradient
  descent on it finds degenerate solutions (near-zero variance from near-zero
  positions, or a handful of lucky trades). Optimize the penalized-return form above,
  then *evaluate* on Sharpe.

### 6.5 Calibration & uncertainty (this is where DL pays off most)

A raw model output of P(up)=0.73 is meaningless until validated.
- **Isotonic regression** or **Platt scaling** fit on OOS folds only.
- **Expected Calibration Error (ECE)** and reliability diagrams — reported per regime,
  because a model calibrated on average can be badly miscalibrated in stress.
- **Conformal prediction** for distribution-free coverage guarantees on the return
  interval. Mondrian/regime-conditional conformal, so coverage holds *within* regime.
- **Deep ensembles** + **MC dropout** for epistemic uncertainty.

**Uncertainty routes directly into sizing:** high epistemic uncertainty → smaller size
or no trade. This is a large and underrated source of drawdown reduction, and it is
the concrete justification for using deep learning here at all.

### 6.6 Model selection & the multiple-testing problem
- **Deflated Sharpe Ratio** (Bailey–López de Prado), with the trial count = the true
  number of configurations tested across Optuna trials, architectures, seeds, and
  feature sets. Log every trial. Under-reporting the trial count invalidates the DSR.
- **PBO** from the CPCV path distribution. Reject if PBO > 0.35.
- **White's Reality Check** and **Hansen's SPA** against the L1/L2 baselines.
- **Stationary bootstrap** (Politis–Romano) for confidence intervals on all statistics.

### 6.7 Ensemble construction
Weights from constrained convex optimization on OOS CPCV predictions:
maximize expected utility subject to `w ≥ 0`, `Σw = 1`, and a diversity penalty on
the correlation of model residuals. **Models that fail their gate get weight zero and
are recorded as such in `model_comparison.json`.** Full transparency about what got
dropped is part of the deliverable.

**Gate:** ensemble OOS deflated Sharpe > 0.8; PBO < 0.35; beats best L2 baseline on
SPA test; ECE < 0.05; conformal coverage within 3% of nominal in every regime.

---

## 7. PHASE 5 — Signal Fusion, Sizing & Risk

### 7.1 Multi-timeframe fusion
Hierarchical, not flat:
- **D1 / H4** → regime posterior + directional bias + risk budget multiplier.
  These *permission* trading; they do not trigger it.
- **H1 / M30** → structural setup, trade direction, barrier placement.
- **M15 / M5 / M1** → entry timing and execution only.

Fusion rule: the lower-TF signal is scaled by higher-TF agreement.
```
signal_final = signal_LTF · align(HTF_bias) · regime_confidence · (1 − uncertainty)
```
Trades against D1/H4 regime are size-capped at 25% of normal or blocked entirely,
depending on regime. **This single rule does more for drawdown than the entire ML stack.**

### 7.2 Position sizing
Layered, each layer able only to *reduce* size:

1. **Volatility targeting**: `size ∝ σ_target / σ̂_forecast`, σ_target ≈ 10–12% annualized.
2. **Fractional Kelly**: f* from regime-conditional edge estimates, then take
   **0.20–0.30 × f***. Full Kelly on estimated (not known) parameters has ~50%
   drawdown expectation and estimation error makes it strictly worse than that.
3. **Uncertainty scaling**: multiply by `(1 − normalized_epistemic_uncertainty)`.
4. **Regime scalar**: from Phase 2 confidence; stress regime → cap at 0.3×.
5. **Drawdown governor**: piecewise reduction as current DD approaches the limit —
   at 4% DD size × 0.75, at 7% × 0.50, at 9% × 0.25, at 12% flat + mandatory
   re-validation before restart. This is the hard constraint that makes the whole
   design honest.
6. **Broker constraints**: round to `volume_step`, respect `volume_min/max`, margin.

### 7.3 Risk engine
- **EVT / POT** with Generalized Pareto fit to the loss tail → true tail VaR/ES,
  not the Gaussian version which understates gold tail risk by 2–3×.
- **CVaR at 97.5%** as the primary risk number.
- Gap risk: Sunday-open gap distribution from Phase 0 → cap weekend exposure.
- **Event blackout**: no new positions ±30 min around Tier-1 releases; existing
  positions size-reduced or hedged. Enforced in backtest and live identically.
- Correlated-exposure cap across timeframes — the 7 TF signals are *not* independent
  bets; treat total gold exposure as one position with one risk budget.

### 7.4 Execution model
- Almgren–Chriss framework for any size requiring splitting.
- **Square-root market-impact law**: `impact ≈ Y·σ·√(Q/V)`. At retail size on XAUUSD
  this is negligible — but it must be in the model so capacity limits are known before
  you scale up, not after.
- Slippage model conditioned on hour-of-day spread profile from Phase 0 tick data,
  with a fat-tailed component for event windows.
- Limit-vs-market decision: adverse-selection cost vs fill probability.

### 7.5 Trade lifecycle — the missing specification

Sizing tells you *how much*. This tells you *what happens after entry*. It must be
identical in backtest and live, and it must be defined before Phase 6 or the backtest
is measuring a strategy you cannot execute.

**Entry**
- Signal fires at bar *t* close → order at bar *t+1* open.
- Entry type by timeframe: H1+ uses market orders (cost is immaterial at that bar range);
  M15/M5 uses limit orders at mid ± k·spread, with a **2-bar expiry** and explicit
  no-fill accounting. Unfilled limits must be logged — a backtest that assumes all
  limits fill is a backtest of a strategy that doesn't exist.
- Adverse-selection check: limit fills that occur because price ran through you are
  the fills you don't want. Model fill probability as a function of realized bar range.

**Stop loss**
- Placed at the triple-barrier lower barrier: `entry − k_l · σ̂_t · √h`.
- **Volatility-scaled, never fixed-pip.** A 300-pip stop is reckless in June and
  trivially tight in a March-2020 regime.
- Hard floor at `2 × current_spread` — a stop inside the spread is guaranteed to be
  taken out by the bid/ask oscillation alone.
- Stops are placed **with the broker**, not held in software. Software stops fail
  during exactly the disconnection events where you need them.

**Take profit / exit**
- Primary: upper barrier `entry + k_u · σ̂_t · √h`.
- **Time stop** at `h` bars — mandatory. Positions that have not resolved within the
  label horizon have, by construction, no remaining predicted edge; holding them is
  unmodelled risk. This is one of the largest and least-appreciated sources of
  drawdown in ML trading systems.
- **Partial exit:** close 50% at 1R, move stop to breakeven + spread on the remainder.
  This is a variance-reduction trade, not an expectancy improvement — it lowers Sharpe
  denominator and hit-rate-weighted return slightly, but materially cuts MaxDD.
  Given your objective function, take that trade. Verify the sign empirically in Phase 6.
- **Trailing:** Chandelier stop at `3 × ATR(22)` from the running extreme, engaged only
  after 1R. Never trail from entry — it converts winners into scratches.

**Scaling in**
- **Prohibited by default.** Pyramiding into a winner is a leveraged bet on
  autocorrelation that gold's return series does not support at intraday horizons, and
  it concentrates risk at exactly the worst moment (peak exposure at peak unrealized
  profit, immediately before mean reversion).
- Permitted only if a dedicated Phase 6 test shows regime-conditional continuation with
  DSR > 1.0. Treat as a separate strategy with its own gate.

**Position aggregation across timeframes**
- The 7 timeframes will frequently signal simultaneously. They are **not** independent
  positions. Net them into one target exposure, apply one risk budget, and route the
  delta to execution. Running an H4 long and an M15 short as separate tickets pays
  the spread twice to hold zero risk.

### 7.6 Swap-aware holding period constraints

Gold swap is asymmetric and materially negative on the long side at most retail brokers
(commonly −4 to −12 USD per lot per night on longs, near zero or slightly positive on
shorts). Wednesday carries triple swap.

Consequences that must be encoded, not discovered later:
- **Long-side holding cost** ≈ 5–15% annualized. Any long strategy with a multi-day
  horizon must clear this hurdle before it clears zero. Many D1 gold momentum systems
  are profitable gross and negative net purely from swap.
- The system develops a structural short bias in carry terms. Check whether reported
  edge is actually a carry artifact rather than a directional signal.
- H1 and below should generally flatten before the daily rollover unless the expected
  overnight move exceeds the swap cost — make this an explicit, testable rule with the
  threshold read from `costs.yaml`.
- Pull actual swap values from `mt5.symbol_info()` in Phase 0. Do not use a placeholder.

**Gate:** simulated MaxDD < 12% across all CPCV paths; no path with daily loss > 2.5%;
turnover within capacity; sizing distribution sane (no single position > 3× median);
trade lifecycle rules fully specified and identical between backtest and live config.

---

## 8. PHASE 6 — Backtesting & Validation

### 8.1 Engine requirements
- **Event-driven, bar-by-bar**, no vectorized shortcuts that permit lookahead.
- Signal at bar *t* close → execution at bar *t+1* open, with slippage. Never
  same-bar fills.
- Intrabar path handling: when both barriers are inside one bar's range, use M1 data
  to resolve the actual sequence. If M1 is unavailable, **assume the adverse barrier
  hit first.** Conservative resolution here is worth more than any model improvement.
- Full cost stack: spread (time-varying, from Phase 0) + commission + slippage +
  overnight swap (asymmetric long/short — gold swaps are materially negative on
  longs at most brokers) + weekend triple swap.
- Margin, leverage limits, and margin-call simulation.

### 8.2 Validation protocol
1. **Anchored walk-forward**: expanding train, fixed OOS window, retrain quarterly.
   Report per-window statistics, not just aggregate.
2. **Rolling walk-forward**: fixed-length train window, to test whether older data
   helps or hurts (in gold, pre-2013 regime data often hurts).
3. **CPCV path distribution** → full Sharpe distribution + PBO.
4. **Monte Carlo**: block-bootstrap the trade sequence 10,000× → distribution of
   MaxDD, terminal wealth, and time-to-recovery. **The MaxDD you should plan for is
   the 95th percentile of this distribution, not the historical one.**
5. **Stress tests**: 2013 taper crash, 2015 CHF-flash-crash analog, March 2020,
   2022 rate shock, 2023 banking stress, 2024–25 gold parabolic phases.
   Plus synthetic stress via rough-Bergomi simulation with H shocked downward.
6. **Parameter sensitivity**: perturb every parameter ±20%. If performance collapses,
   the parameter is fit to noise. Report the stability surface, not just the peak.

**Path-dependence caveat (subtle, and it breaks two of the tests above).**
The Phase 5 drawdown governor makes position size a function of the *current* equity
path. This means:
- **CPCV paths are no longer independent** — each path has its own DD history, so
  position sizes differ across paths for the same bar. The Sharpe distribution is still
  usable for PBO, but the paths are not exchangeable and naive confidence intervals on
  them are wrong.
- **Trade-sequence bootstrapping is invalid** if applied to governed returns. Shuffling
  the trade order changes when the governor fires, so you'd be bootstrapping a
  different strategy.

Correct handling: run the Monte Carlo and CPCV analysis on **ungoverned** returns to get
the raw edge distribution, then apply the governor as a deterministic overlay to each
resampled path. Report both — ungoverned tells you whether the edge is real, governed
tells you what you'd actually experience. Conflating them is a common and expensive
mistake.

### 8.3 Reported metrics
CAGR, volatility, Sharpe, **Deflated Sharpe**, Sortino, Calmar, Omega, MaxDD,
average DD, DD duration, time underwater, ulcer index, hit rate, profit factor,
average win/loss, expectancy per trade, tail ratio, skew, kurtosis, VaR/CVaR,
turnover, cost as % of gross P&L, capacity estimate.

**Broken out by:** regime, session, day-of-week, year, timeframe, and long vs short.
A system profitable only in one year or one session is not a system.

**Weekly analysis** (your stated focus): distribution of weekly returns, % positive
weeks, worst week, longest negative streak, and — importantly — the count of
zero-trade weeks. Presented honestly.

### 8.4 Final acceptance criteria

| Metric | Minimum |
|---|---|
| OOS Deflated Sharpe | > 1.0 |
| PBO | < 0.35 |
| MaxDD (95th pct MC) | < 15% |
| Calmar | > 0.8 |
| Cost as % of gross P&L | < 40% |
| Profitable in ≥ 3 of 4 regimes | yes |
| Positive in ≥ 70% of WF windows | yes |
| Parameter sensitivity | no collapse at ±20% |
| Live-vs-backtest slippage check | within 20% after paper trading |

**Below any of these → do not deploy.** Return to the failing phase.

---

## 9. Deployment Path (post-Phase 6)

1. **Paper trade on live MT5 feed for a minimum of 3 months.** Compare realized
   slippage, spread, and fill rates against the backtest assumptions. Backtest-to-live
   degradation of 30–50% in Sharpe is normal and expected; plan for it.
2. **Micro-live** at 10% of intended size for 3 months.
3. Scale only after live tracking error vs backtest stays within bounds.
4. **Kill switches:** DD limit breach, data feed staleness, latency spike, model input
   distribution shift (PSI/KL divergence vs training distribution), consecutive-loss
   limit. Any trigger → flat + halt + human review.
5. **Monitoring:** daily drift report on feature distributions and calibration.
   Model decay in FX/metals is real; expect quarterly retraining and annual
   architecture review.

---

## 9A. Gate Failure Playbook

The orchestrator halts on `FAIL`. Halting is not a plan. Below is the remediation
decision tree, so a failure produces a next action rather than an all-nighter of
random parameter twiddling — which is itself a multiple-testing disaster.

| Failing gate | Most likely cause (in order) | Action |
|---|---|---|
| **P0** coverage < 99.5% | Broker history limit; DST/timezone misalignment | Re-fetch with backward pagination; verify UTC via volume trough; if genuinely absent, shorten the sample and record it |
| **P0** cross-TF reconciliation fails | Bar-label convention (left vs right); broker bar-close ambiguity | Fix resampling convention; if mismatch persists, trust the lower TF and rebuild higher TFs from it |
| **P1** feature AUC > 0.65 | Leakage, near-certainly | Do **not** keep the feature. Bisect: recompute on truncated series, check for centered windows / bfill / global normalization |
| **P1** everything non-stationary | Wrong fracdiff `d`; regime break mid-sample | Re-run the `d` search per fold; consider truncating pre-2013 data |
| **P2** regimes not distinguishable | Wrong feature set for HMM; too many states | Drop to 2–3 states; feed log-RV and return-autocorrelation only; if still indistinguishable, **use the vol-tercile baseline and move on** — this is an acceptable outcome |
| **P3** no baseline has positive expectancy | This is the important one | **Stop. Do not proceed to Phase 4.** No amount of deep learning creates edge where none exists at L1/L2. Either the cost model is too pessimistic (verify against live spreads), the timeframe is non-viable (§0.5), or gold genuinely offers no edge in your sample. Widen the timeframe, revisit the regime conditioning, or accept the finding |
| **P3** vol forecast fails QLIKE | Contaminated RV from bad ticks / jumps | Apply bipower/threshold estimators; re-check the Phase 0 anomaly list |
| **P4** PBO > 0.35 | Overfitting; under-counted trials | Reduce model complexity, shrink the feature set, increase embargo. Recount trials honestly — PBO is usually *understated* because trial counts are |
| **P4** DL underperforms GBM | Expected, ~60% of the time | Accept it. Set DL weight to zero, log it, proceed with GBM. This is not a failure to fix |
| **P4** calibration ECE > 0.05 | Miscalibration concentrated in one regime | Fit regime-conditional (Mondrian) calibration rather than global |
| **P5** MaxDD breach in simulation | Sizing too aggressive; correlated multi-TF exposure | Halve the Kelly fraction first; then check whether TF signals are being double-counted |
| **P6** Sharpe > 3 | **A bug, essentially always** | Check in this order: intrabar fill resolution, same-bar execution, label leakage, cross-phase fitting (§0.6), survivorship in the event calendar, missing swap |
| **P6** Sharpe collapses at ±20% params | Fit to noise | Coarsen the parameter grid; prefer the widest stable plateau over the peak |
| **All gates pass first try** | Suspicious | Re-run §0.6 fold-hash test. Genuine first-pass success on a system this size is rare |

**The escalation rule:** three consecutive failed remediation attempts on the same gate
means the hypothesis is wrong, not the implementation. Go back one phase and reconsider
the premise rather than continuing to tune.

---

## 9B. Reproducibility & Model Registry

A result you cannot reproduce is not a result, and in a system with this many moving
parts you will otherwise lose the ability to tell whether an improvement is real.

**Determinism**
- Seed everything: `random`, `numpy`, `torch` (+ `torch.use_deterministic_algorithms(True)`),
  `PYTHONHASHSEED`, LightGBM `deterministic=True` / `force_row_wise=True`.
- Note that full GPU determinism costs throughput; accept it for final runs, relax it
  for exploration, and never compare a deterministic run against a non-deterministic one.
- Because seed variance is large on financial DL, **report the seed distribution
  (5–10 seeds), not a single run.** A single-seed improvement is not evidence.

**Environment lock**
- Pin every dependency (`uv.lock` / `requirements.txt` with hashes), record Python
  version, CUDA version, and OS.
- Record the MT5 build number and broker server name — different brokers give different
  gold histories, and results are not portable across them.

**Run manifest** — every pipeline execution writes `results_phase{n}/run_manifest.json`:
```json
{
  "run_id": "2026-08-21T10:00:00Z_a3f9c1",
  "git_commit": "a3f9c1e",
  "config_hash": "sha256:...",
  "data_hash": "sha256:...",
  "seeds": [0,1,2,3,4],
  "env_lock_hash": "sha256:...",
  "walk_forward_folds": 24,
  "component_state_hashes": {"phase2_hmm": ["...x24"], "phase3_har": ["...x24"]},
  "global_trial_counter": 147,
  "wall_clock_seconds": 18420
}
```

**The global trial counter is cumulative across the project lifetime**, stored in
`config/trial_ledger.json`, incremented by every hyperparameter evaluation, every
architecture tried, every feature set variant, and every backtest re-run after a
parameter change. It feeds the Deflated Sharpe calculation in Phase 4 and Phase 6.

This ledger is the most uncomfortable file in the repository and the most important.
By the time a system like this is finished, the honest trial count is typically in the
hundreds or low thousands — which raises the Sharpe threshold for significance
substantially. Systems that ignore this are the systems that fail live.

**Model registry** — `results_phase4/model_zoo/` holds, per accepted model:
weights, the exact feature list and their order, the fitted calibration map, the
training window, the seed set, OOS metrics, and the `state_hash`. A model without a
complete registry entry cannot be promoted to Phase 5.

---

## 10. Change Management

This document is versioned. Any modification must record:

```
## CHANGELOG
### v1.1 — YYYY-MM-DD
- Change: [what]
- Phase affected: [n]
- Rationale: [hypothesis being tested]
- Evidence required to accept: [specific statistical test + threshold]
- Result: [PASS/FAIL + numbers]
- Multiple-testing impact: trial count incremented from X to Y
```

**Rule:** every change increments the global trial counter used in the Deflated Sharpe
calculation. You cannot iterate 200 times on the backtest and then report the DSR as
though you tried once. Tracking this honestly is the difference between research and
self-deception, and it is the main reason systems that look good in backtest fail live.

---

## 11. Expected Realistic Outcome

Stated plainly, because you deserve a number rather than an inspirational one.
For a well-built, cost-honest, retail-executable XAUUSD system of this type:

- **Sharpe:** 0.8 – 1.5 OOS (anything > 2.0 in backtest on gold is almost certainly overfit)
- **CAGR:** 15 – 40% at 10–12% vol target
- **MaxDD:** 8 – 15%
- **Positive weeks:** 55 – 62%
- **Zero-trade weeks:** 15 – 25%
- **Worst losing streak:** 5 – 9 consecutive losing trades — this *will* happen and it
  is not evidence the system is broken

If the backtest shows Sharpe 4 and 5% drawdown, the correct response is to find the
bug, not to increase size. There is always a bug. Usually it is intrabar fill
resolution, label leakage, or an under-counted trial number.

---

---

## CHANGELOG

### v1.1 — 2026-08-21
Self-audit of v1.0. Six substantive gaps found and closed:

1. **§0.5 Timeframe viability screen (new).** v1.0 accepted M1–D1 uncritically. Added
   the edge-to-cost ratio test. M1 demoted to a support timeframe (fill resolution +
   microstructure features only); M5 made provisional pending measured spread. This
   removes an entire class of guaranteed-loss research before it starts.
2. **§0.6 Global fitting protocol (new).** v1.0's leakage audit was within-phase only
   and could not detect the far more damaging cross-phase leak — fitting Phase 2/3
   models on full history and feeding them to Phase 4. Added the per-fold re-fit
   requirement, the `PhaseComponent` interface, and the fold-hash test. This was the
   most serious defect in v1.0.
3. **§6.1 Meta-model training protocol (new).** v1.0 specified meta-labeling but not
   that primary signals must be generated out-of-sample. Nested purged CV now required.
4. **§7.5–7.6 Trade lifecycle and swap constraints (new).** v1.0 specified position
   *size* but never stop placement, time stops, partial exits, trailing, scaling rules,
   or cross-timeframe netting — so Phase 6 would have been backtesting an
   underspecified strategy. Also added gold's asymmetric swap, which silently kills
   many multi-day long strategies.
5. **§8.2 Path-dependence caveat (new).** The drawdown governor makes CPCV paths
   non-exchangeable and invalidates naive trade-sequence bootstrapping. Added the
   ungoverned/governed two-track analysis.
6. **§9A/§9B Failure playbook and reproducibility (new).** v1.0 halted on gate failure
   with no remediation path, and had no trial ledger, seed policy, or model registry —
   meaning the Deflated Sharpe calculation it mandated could not actually be computed
   honestly.

Also added **§1.1 config schema** so that no threshold lives in code and Phase 6
sensitivity analysis can perturb every parameter programmatically.

Multiple-testing impact: none. No backtests have been run; the trial counter remains 0.

---

*End of v1.1. Next step: implement Phase 0 — `mt5_fetch.py`, `validate.py`, and the
§0.5 viability screen — and produce `results_phase0/data_quality_report.json`.*
