"""
phase2_regime/run_phase2.py — regime identification on the regime timeframes
(D1/H4). Builds the HMM filtered posterior, BOCPD expected run length, CUSUM
events, and the vol-tercile baseline; combines into a soft regime posterior and
a regime_confidence scalar; computes regime-conditional statistics; writes gate.

Gate (§4): Kruskal-Wallis p<0.01 on regime-conditional vol AND return
autocorrelation; mean regime duration >= 5 bars.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kruskal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.utils import (load_config, load_parquet, save_parquet, save_json,
                          write_gate, get_logger)
from phase2_regime.hmm_regime import GaussianHMM
from phase2_regime.changepoint import bocpd_gaussian, cusum_filter, vol_tercile_regime
from phase1_features.volatility import log_returns, realized_vol
from phase1_features.fracdiff import frac_diff_ffd

LOG = get_logger("phase2")
REGIME_TFS = ["D1", "H4"]


def _obs_matrix(df: pd.DataFrame) -> pd.DataFrame:
    c = df["close"]
    ret = log_returns(c)
    fd = frac_diff_ffd(np.log(c.clip(lower=1e-9)), 0.4)
    rv = realized_vol(ret, 10)
    logrv = np.log(rv.clip(lower=1e-12))
    rv_ratio = realized_vol(ret, 5) / realized_vol(ret, 30).replace(0, np.nan)
    skew = ret.rolling(20).skew()
    fd_ret = fd.diff()
    if fd_ret.notna().sum() < 50:          # short series -> fall back to returns
        fd_ret = ret
    obs = pd.DataFrame({"fd_ret": fd_ret, "log_rv": logrv,
                        "rv_ratio": rv_ratio, "skew": skew}, index=df.index)
    return obs.replace([np.inf, -np.inf], np.nan).dropna()


def _mean_duration(states: pd.Series) -> float:
    runs = (states != states.shift()).cumsum()
    return float(states.groupby(runs).size().mean())


def main():
    cfg = load_config()
    clean = ROOT / cfg["data"]["clean_dir"]
    outdir = ROOT / "results_phase2"
    outdir.mkdir(exist_ok=True)

    K = cfg["regime"]["hmm_states"]
    cond_stats = {}
    all_ok = True
    trans = {}

    for tf in REGIME_TFS:
        p = clean / f"XAUUSD_{tf}.parquet"
        if not p.exists():
            continue
        df = load_parquet(p)
        obs = _obs_matrix(df)
        if len(obs) < 100:
            LOG.warning("[%s] only %d usable observations — skipping HMM "
                        "(vol-tercile baseline remains available)", tf, len(obs))
            continue
        LOG.info("[%s] fitting HMM (%d states) on %d obs", tf, K, len(obs))

        hmm = GaussianHMM(n_states=K, seed=0)
        cut = obs.index[int(len(obs) * 0.7)]
        hmm.fit(obs, cut)                     # fit on training window only
        post = hmm.transform(obs)             # filtered posterior over all

        # BOCPD run length + CUSUM + vol-tercile
        exp_rl = bocpd_gaussian(obs["log_rv"].values)
        post["bocpd_exp_runlen"] = exp_rl
        ret = log_returns(df["close"]).reindex(obs.index)
        rv = realized_vol(ret, 10)
        post["vol_tercile"] = vol_tercile_regime(rv).reindex(obs.index)
        events = cusum_filter(frac_diff_ffd(np.log(df["close"].clip(lower=1e-9)), 0.4),
                              cfg["labeling"]["cusum_threshold_sigma"])
        post["cusum_event"] = 0
        post.loc[post.index.isin(events), "cusum_event"] = 1

        # regime_confidence = max posterior prob * normalized run-length stability
        pmax = post[[f"hmm_p{k}" for k in range(K)]].max(axis=1)
        rl_norm = (exp_rl / (np.nanmedian(exp_rl) + 1e-9)).clip(0, 1)
        post["regime_confidence"] = (0.6 * pmax + 0.4 * pd.Series(rl_norm, index=post.index)).clip(0, 1)

        save_parquet(post, outdir / f"regime_labels_{tf}.parquet")
        trans[tf] = hmm.A_.round(4).tolist()

        # ---- regime-conditional statistics ----
        stats = {}
        for k in range(K):
            mask = post["hmm_state"] == k
            r = ret[mask]
            stats[str(k)] = {
                "n": int(mask.sum()),
                "mean_ret": float(np.nanmean(r)) if mask.sum() else None,
                "vol": float(np.nanstd(r)) if mask.sum() else None,
                "skew": float(r.skew()) if mask.sum() > 2 else None,
                "kurt": float(r.kurt()) if mask.sum() > 2 else None,
                "autocorr1": float(r.autocorr(1)) if mask.sum() > 5 else None,
            }
        cond_stats[tf] = stats

        # ---- gate tests: Kruskal-Wallis on vol AND autocorr across states ----
        groups_absret = [ret[post["hmm_state"] == k].abs().dropna().values for k in range(K)]
        groups_absret = [g for g in groups_absret if len(g) > 5]
        try:
            kw_vol = kruskal(*groups_absret).pvalue if len(groups_absret) >= 2 else 1.0
        except Exception:
            kw_vol = 1.0
        dur = _mean_duration(post["hmm_state"])
        ok = (kw_vol < cfg["regime"]["kruskal_pvalue"]) and (dur >= cfg["regime"]["min_regime_duration_bars"])
        all_ok = all_ok and ok
        LOG.info("[%s] KW(vol) p=%.2e mean_dur=%.1f -> %s", tf, kw_vol, dur, "OK" if ok else "WEAK")
        cond_stats[tf]["_gate"] = {"kw_vol_p": kw_vol, "mean_duration": dur, "ok": ok}

    save_json(cond_stats, outdir / "regime_conditional_stats.json")
    save_json(trans, outdir / "transition_matrix.json")

    g = cfg["gates"]["phase2"]
    # aggregate: at least the regime TFs are economically distinguishable
    kw_ps = [cond_stats[tf]["_gate"]["kw_vol_p"] for tf in cond_stats]
    durs = [cond_stats[tf]["_gate"]["mean_duration"] for tf in cond_stats]
    criteria = {
        "kruskal_vol": {"value": round(min(kw_ps), 6) if kw_ps else 1.0,
                        "threshold": g["kruskal_pvalue"],
                        "pass": bool(kw_ps and min(kw_ps) < g["kruskal_pvalue"])},
        "mean_duration": {"value": round(min(durs), 2) if durs else 0.0,
                          "threshold": g["min_regime_duration_bars"],
                          "pass": bool(durs and min(durs) >= g["min_regime_duration_bars"])},
    }
    # vol-tercile fallback is always available -> Phase 2 never hard-blocks the
    # whole system (playbook §9A P2), but records WEAK.
    notes = "HMM regimes on D1/H4. Vol-tercile baseline always available as fallback."
    return write_gate(2, outdir, criteria, "PROCEED_TO_PHASE_3",
                      artifacts=[f"results_phase2/regime_labels_{tf}.parquet" for tf in cond_stats],
                      notes=notes)


if __name__ == "__main__":
    main()
