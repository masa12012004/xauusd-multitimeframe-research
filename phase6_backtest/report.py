"""
phase6_backtest/report.py — HTML tearsheet (self-contained, theme-aware).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def _spark(equity: pd.Series, w=900, h=180):
    if len(equity) < 2:
        return ""
    y = equity.values
    x = np.linspace(0, w, len(y))
    ys = h - (y - y.min()) / (y.max() - y.min() + 1e-12) * (h - 20) - 10
    pts = " ".join(f"{xi:.1f},{yi:.1f}" for xi, yi in zip(x, ys))
    return f'<polyline fill="none" stroke="#2f81f7" stroke-width="1.6" points="{pts}"/>'


def build_tearsheet(metrics, weekly, mc, brk, equity, out_path):
    rows = "".join(f"<tr><td>{k}</td><td>{_fmt(v)}</td></tr>" for k, v in metrics.items())
    wrows = "".join(f"<tr><td>{k}</td><td>{_fmt(v)}</td></tr>" for k, v in weekly.items())
    mcrows = "".join(f"<tr><td>{k}</td><td>{_fmt(v)}</td></tr>" for k, v in (mc or {}).items())
    html = f"""<title>XAUUSD Backtest Tearsheet</title>
<style>
:root{{--bg:#fff;--fg:#1a1a1a;--mut:#666;--line:#e5e5e5;--card:#fafafa}}
:root:not([data-theme=light]) @media (prefers-color-scheme:dark){{}}
@media (prefers-color-scheme:dark){{:root:not([data-theme=light]){{--bg:#0d1117;--fg:#e6edf3;--mut:#8b949e;--line:#30363d;--card:#161b22}}}}
:root[data-theme=dark]{{--bg:#0d1117;--fg:#e6edf3;--mut:#8b949e;--line:#30363d;--card:#161b22}}
body{{background:var(--bg);color:var(--fg);font:14px/1.5 system-ui,sans-serif;margin:0;padding:2rem}}
h1{{font-size:1.4rem}} h2{{font-size:1rem;color:var(--mut);margin-top:2rem}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:1rem}}
table{{border-collapse:collapse;width:100%}} td{{padding:.35rem .6rem;border-bottom:1px solid var(--line)}}
td:last-child{{text-align:right;font-variant-numeric:tabular-nums}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:1rem}}
svg{{width:100%;height:auto;background:var(--card);border:1px solid var(--line);border-radius:10px}}
</style>
<h1>XAUUSD Multi-Timeframe System — Backtest Tearsheet</h1>
<p style="color:var(--mut)">Event-driven, cost-adjusted, walk-forward. Deflated Sharpe & 95th-pct MC MaxDD reported.</p>
<svg viewBox="0 0 900 180">{_spark(equity)}</svg>
<div class="grid">
<div class="card"><h2>Performance</h2><table>{rows}</table></div>
<div class="card"><h2>Weekly analysis</h2><table>{wrows}</table></div>
<div class="card"><h2>Monte Carlo MaxDD</h2><table>{mcrows}</table></div>
</div>
"""
    Path(out_path).write_text(html)
    return out_path


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.4f}"
    if isinstance(v, dict):
        return json.dumps({k: (round(x, 3) if isinstance(x, float) else x) for k, x in list(v.items())[:6]})
    return str(v)
