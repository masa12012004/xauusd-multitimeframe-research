# XAUUSD Multitimeframe Research

A Python research pipeline for spot-gold data, features, market regimes, statistical baselines, predictive models, portfolio risk and historical evaluation across D1 through M1.

The orchestrator controls progression using phase-gate files. A failed gate stops normal execution; passing a gate is an experimental check, not proof of a profitable or deployable strategy.

## Architecture

```mermaid
flowchart TD
    A[Local MT5 history or prepared inputs] --> B[Phase 0 Data validation and viability]
    B --> C[Phase 1 Features and leakage checks]
    C --> D[Phase 2 Market regimes]
    D --> E[Phase 3 Statistical baselines]
    E --> F[Phase 4 Models and calibration]
    F --> G[Phase 5 Portfolio and risk]
    G --> H[Phase 6 Backtest and stress analysis]
    O[Orchestrator reads gate files] -. controls progression .-> B
    O -. controls progression .-> H
```

## Project map

| Location | Purpose |
|---|---|
| `orchestrator.py` | Run selected phases, inspect gate status and stop on failed gates |
| `common/` | Configuration, storage, validation, splits and synthetic-data utilities |
| `phase0_data/` | MT5 acquisition, validation, resampling, event skeleton and viability |
| `phase1_features/` | Statistical and microstructure features, selection and leakage checks |
| `phase2_regime/` | HMM regimes and change-point methods |
| `phase3_baselines/` | Statistical signals and volatility forecasting baselines |
| `phase4_models/` | Labels, GBM/sequence models, calibration and tuning |
| `phase5_portfolio/` | Signal fusion, sizing, risk and trade-lifecycle modelling |
| `phase6_backtest/` | Historical engine, costs, statistics, stress and reports |
| `config/` | Research settings and illustrative cost assumptions |

Read [STRATEGY.md](STRATEGY.md) for the original design specification. It describes intended methods and requirements, not independently verified implementation coverage or performance.

## Setup

Use Python 3.10 or newer. The source uses modern type syntax. From the repository root:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

For optional LightGBM and PyTorch models:

```powershell
.venv\Scripts\python -m pip install -r requirements-models.txt
```

On macOS/Linux use `.venv/bin/python`. The MT5 dependency is Windows-only; omitting it does not provide market data automatically. The manifests specify minimum versions, not a tested version lock. Clean-environment installation has not been verified for this release.

## Run the pipeline

Review [the data and configuration guide](docs/data-and-configuration.md) first. Real acquisition requires a locally installed, logged-in MetaTrader 5 terminal with access to the appropriate gold instrument.

```powershell
# Read local gate status
.venv\Scripts\python orchestrator.py --status

# Acquire and validate data through the configured MT5 terminal
.venv\Scripts\python orchestrator.py --phase 0

# Build an approximate recurring-event skeleton for review
.venv\Scripts\python -m phase0_data.build_events

# Continue through the remaining gates
.venv\Scripts\python orchestrator.py --from 1 --to 6
```

`--all` starts at phase 0 and may fetch data again. `--force` bypasses failed gates for diagnostics only; it must not be treated as successful validation. Directly invoking phase modules bypasses the orchestrator's progression check.

Outputs are written to `results_phase0/` through `results_phase6/`, with logs and trial state stored locally. No historical gate files, results or account state are shipped.

## Research limitations

- No performance claims or previously passed gates are presented as validated results.
- Historical data coverage, timestamp conventions, gaps and broker costs need independent review.
- The cost configuration contains illustrative placeholders, including zero swap values; calibrate it before interpreting results.
- The event generator is a recurring-event skeleton, not a verified economic calendar.
- Synthetic data is useful for development, not evidence of market predictability.
- Repeated model selection and trial accounting affect evaluation; preserve trial history within a research experiment.
- Syntax and selected-file secret checks were performed. Full pipeline execution, dependency installation and MT5 integration have not been verified for publication.

## Publication scope

Source modules, design documentation and configuration templates are included. Raw data, models, logs, measured cost tables, event files, historical trial ledgers and generated reports remain local. Account identifiers were removed from the MT5 connection log in the publication copy. Original local research files are unchanged.

No credentials are needed in repository files; MT5 acquisition uses the locally authenticated terminal. Do not share terminal logs, account state or populated secret files.

## License

No open-source license has been selected. Public visibility alone does not grant general reuse or redistribution rights.
