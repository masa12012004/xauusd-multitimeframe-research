# XAUUSD Multitimeframe Research — A Validation Harness, Not a Strategy

A seven-phase spot-gold research pipeline (D1 → M1) with gate-controlled
progression, built around a **reusable validation library** and a **blocking,
four-test leakage audit** that a feature set must clear before any model is allowed
to see it.

**This repository publishes the machinery and no performance claims.** It was
superseded by a sibling project before its gates were run end-to-end, and it is
presented as what it actually is: the research infrastructure, with the findings
living elsewhere.

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Phases](https://img.shields.io/badge/phases-7%20gated-blue.svg)](#architecture)
[![Leakage audit](https://img.shields.io/badge/leakage%20audit-4%20blocking%20tests-important.svg)](#the-leakage-audit)
[![Results](https://img.shields.io/badge/performance%20claims-none-lightgrey.svg)](#status-superseded)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

---

## Status: superseded

Gold research in this portfolio continued in
**[`gold-strategy-validation`](https://github.com/masa12012004/gold-strategy-validation)**,
which carries the measured results, the phase 4–5 methodology and the figures.
This repository stopped at the framework stage.

It is published anyway because the framework is the part worth reading. Several of
the ideas implemented here — purged and embargoed cross-validation, label
uniqueness, deflated Sharpe, PBO, the leakage tests — went on to be used across the
rest of the portfolio, and this is where they are written out cleanly as a library
rather than inlined into one study.

> **No gate in this repository has been passed and recorded as a validated result,
> and no equity curve is claimed.** `--force` exists for diagnostics and must never
> be read as validation. Full pipeline execution, clean-environment dependency
> installation and MT5 integration are unverified for publication.

---

## The validation library

`common/validation.py` — 247 lines that most of the portfolio ended up depending on:

| Function | What it is for |
|---|---|
| `anchored_walkforward` / `rolling_walkforward` | Expanding and fixed-window out-of-sample folds |
| `purged_kfold_indices(t1, …)` | K-fold with **purging and embargo**, driven by a label-end series `t1` rather than row position |
| `cpcv_paths(t1, n_groups, n_test)` | **Combinatorially purged cross-validation** — multiple backtest paths instead of one |
| `non_overlapping_mask(t1)` / label uniqueness | Thins overlapping labels so the effective sample is honest |
| `probabilistic_sharpe(sr, n, skew, kurt, …)` | Sharpe significance accounting for non-normal returns |
| `deflated_sharpe(sr, n, skew, kurt, …)` | Sharpe **deflated for the number of trials** |
| `pbo(oos_by_path, is_by_path)` | **Probability of backtest overfitting** from the CPCV paths |
| `stationary_bootstrap(x, n_boot, …)` | Block-resampling that preserves serial dependence |

The reason these sit in one module rather than inside a notebook is that the whole
point is to apply them *uniformly*. A deflated Sharpe computed for the final model
only, after thirty discarded ones, is not a deflated Sharpe.

## The leakage audit

`phase1_features/leakage_audit.py` is **mandatory and blocking**: Phase 1 does not
hand a feature set to Phase 2 until all four tests pass.

**1. Shift test** — rebuild every feature on a truncated series and require the
overlapping region to match **bitwise** (tolerance 1e-6). A feature at time `t` that
is not recomputable from data up to `t` fails here. Bounded to the last 12,000 bars
so cost stays linear on the fast timeframes.

**2. Future-shuffle test** — scramble *only* the future rows, keep the index, rebuild,
and require the past features to be unchanged. This catches the leaks the shift test
misses: anything that silently reads forward through a centred window, a
full-sample `fit`, or a backfill.

**3. Perfect-predictor test** — single-feature out-of-sample AUC. Above 0.65, treat
it as a probable leak. The subtlety is in the implementation: samples are **thinned
to every horizon-th bar**, because overlapping labels inflate AUC and would make
genuine features look like leaks. A survivor above the threshold after thinning is a
real suspect.

**4. Fold-hash test** — two folds with different training windows must produce a
**different `state_hash()` for every fitted component**. If a scaler, a selector or
a model hashes identically across folds, something was fitted once on everything.
This is the test that catches the leak no feature-level check can see.

Most published backtests have no equivalent of tests 2 and 4.

---

## Architecture

```mermaid
flowchart TD
    A[Local MT5 history or prepared inputs] --> B[Phase 0 · Data validation and viability]
    B --> C[Phase 1 · Features + BLOCKING leakage audit]
    C --> D[Phase 2 · Market regimes · HMM + BOCPD]
    D --> E[Phase 3 · Statistical baselines · HAR-RV, GARCH family]
    E --> F[Phase 4 · Models, labelling, calibration]
    F --> G[Phase 5 · Portfolio, sizing, risk]
    G --> H[Phase 6 · Backtest, costs, stress]
    O[Orchestrator reads gate files] -. blocks progression .-> B
    O -. blocks progression .-> H
```

A failed gate stops normal execution. Passing a gate is an experimental check, not
proof of a deployable strategy — the gates are there to stop work early, not to
license it.

| Phase | Contents |
|---|---|
| **0 · Data** | MT5 acquisition, validation, resampling, recurring-event skeleton, viability screen |
| **1 · Features** | Fractional differentiation, realized/Parkinson/Garman–Klass/Rogers–Satchell volatility, bipower variation, Hurst exponent, microstructure features, **truncated path signatures (depth 2–3, pure numpy)**, selection, and the leakage audit above |
| **2 · Regime** | HMM regimes and **Bayesian online change-point detection** |
| **3 · Baselines** | **HAR-RV**, the GARCH family, L1 statistical signals — the models the ML has to beat |
| **4 · Models** | Triple-barrier labelling, meta-labelling, GBM and sequence models, **calibration (isotonic, Platt), conformal prediction**, tuning with trial accounting |
| **5 · Portfolio** | Signal fusion, **Kelly-based sizing**, CVaR risk engine, trade lifecycle, execution model |
| **6 · Backtest** | Engine, cost model, statistics, **Monte-Carlo max-drawdown (10,000 draws)**, stress windows, reports |

Phase 3 existing *before* phase 4 is deliberate. HAR-RV and GARCH are the baselines a
sequence model must beat on volatility, and running them first means the comparison
is pre-registered rather than chosen once the neural results are in.

Path signatures are **gated**: computed only for M5/M15, and kept only if Phase 4
feature selection shows they add incremental value over the base set. The
implementation is a self-contained numpy iterated-integral computation up to depth 3
with no `iisignature` dependency.

---

## Setup and running

Python 3.10+ (the source uses modern type syntax).

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -r requirements-models.txt   # LightGBM, PyTorch
```

On Windows use `.venv\Scripts\python`. The MT5 dependency is Windows-only, and
omitting it does not provide market data by some other route.

```bash
python orchestrator.py --status          # read local gate status
python orchestrator.py --phase 0         # acquire and validate via the MT5 terminal
python -m phase0_data.build_events       # recurring-event skeleton, for review
python orchestrator.py --from 1 --to 6   # continue through the gates
```

Read [`docs/data-and-configuration.md`](docs/data-and-configuration.md) first.
Acquisition needs a locally installed, logged-in MetaTrader 5 terminal with access
to the appropriate gold instrument. `--all` starts at phase 0 and may refetch.
Invoking phase modules directly bypasses the orchestrator's progression check.

Outputs land in `results_phase0/` … `results_phase6/`. **No historical gate files,
results or account state are shipped.**

See [STRATEGY.md](STRATEGY.md) for the original design specification — it describes
intended methods and requirements, not verified implementation coverage.

---

## Limitations

1. **Nothing here has been run end-to-end for publication.** Syntax and
   selected-file secret checks were performed; pipeline execution, dependency
   installation and MT5 integration were not verified.
2. **The cost configuration is illustrative, including zero swap values.** On a
   multi-day gold strategy, swap is not a rounding error. Calibrate `config/costs.yaml`
   against a real account before interpreting any output.
3. **The event generator is a recurring-event skeleton, not a verified economic
   calendar.** Gold is heavily news-driven, so this is a material gap rather than a
   cosmetic one.
4. **Synthetic data is for development.** `common/synth.py` is useful for exercising
   the pipeline and is not evidence of market predictability.
5. **Timestamp conventions, gaps and broker-specific coverage need independent
   review** — the same class of problem that a sibling project priced at two thirds
   of its apparent edge.
6. **Trial accounting only works if trial history is preserved** within an
   experiment. Deflated Sharpe and PBO are both functions of how many things you
   tried, and a reset ledger silently restores the overfitting the metrics exist to
   measure.

### What I would check first, as a reviewer

**(a)** The fold-hash test — run it and confirm it actually fails when you
deliberately fit a scaler on the full sample, because a leakage test that never
fires is decoration. **(b)** `config/costs.yaml`, specifically the zero swap. **(c)**
Whether `cpcv_paths` and `pbo` agree with a reference implementation on a synthetic
case with known overfitting.

---

## Publication scope

Source modules, design documentation and configuration templates are included. Raw
data, models, logs, measured cost tables, event files, trial ledgers and generated
reports remain local. Account identifiers were removed from the MT5 connection log in
the publication copy. No credentials are needed in repository files — MT5 acquisition
uses the locally authenticated terminal. Terminal logs, account state and populated
secret files should not be shared.

## License

MIT — see [LICENSE](LICENSE).

**Not investment advice, and not a strategy.** This repository makes no performance
claim of any kind. For measured gold results see
[`gold-strategy-validation`](https://github.com/masa12012004/gold-strategy-validation).
