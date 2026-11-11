# Data and configuration

## Settings

`config/config.yaml` defines the symbol candidates, timeframe roles, history window, labels, validation settings, risk assumptions, gates and seeds. The current defaults request six years of bars and a recent tick window. Broker history availability can be shorter than requested.

`config/costs.yaml` is an illustrative starting template, not a measured broker cost schedule. Review point size, tick value, contract size, volume limits, swaps, spread, commission and slippage. Phase 0 may rewrite this file from local observations. Inspect changes before committing; do not publish your measured output by accident.

The full-model dependencies are optional. The code includes fallback paths for unavailable accelerators; the resulting model choices can differ, so record package versions with any experiment.

## Local inputs and outputs

The default raw and clean directories are `results_phase0/raw` and `results_phase0/clean`. MT5 candles are open-time stamped; preprocessing shifts bars to a close-time convention used downstream. Preserve that convention when supplying equivalent inputs. Consult `phase0_data/mt5_fetch.py` and `phase0_data/validate.py` for exact fields and validation rules.

If MT5 is importable, phase 0 attempts acquisition. Existing files do not by themselves guarantee an offline run. Without MT5, validation can consume previously prepared inputs, but the expected datasets must already exist. The repository bundles neither broker history nor prepared market inputs.

Generated gate files record each phase's status and diagnostics. A failed gate is an outcome to investigate, not a reason to fabricate or copy a PASS file. Keep logs and output datasets private unless reviewed for sharing and permitted by the data provider.

## Events and trial history

`python -m phase0_data.build_events` creates a recurring-event skeleton. Verify actual release dates, timezone handling and holiday changes before using it for event exclusions.

`config/trial_ledger.json` is generated research state for trial accounting. It is excluded from Git but should be retained locally throughout a research campaign. Starting a fresh publication checkout must not be used to erase prior searches when reporting statistical significance.

## Synthetic development utility

`common/synth.py` provides a synthetic-data generator. Inspect its API and output paths before using it. Work in a separate checkout so synthetic fixtures do not mix with real market data. Synthetic results do not validate predictive performance, and calling the orchestrator on a Windows machine with MT5 installed may trigger acquisition.
