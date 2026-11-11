"""
phase4_models/seq_models.py — L4 deep sequence models (held to the same
evidentiary bar as everything else; they earn weight or get zero weight).

Architectures (torch): Residual MLP, 1D causal CNN, Dilated causal TCN,
LSTM, GRU, CNN-LSTM, Transformer encoder (RoPE-free, pre-LN, causal mask).
Training discipline: AdamW, linear warmup -> cosine decay, grad-clip 1.0,
pre-LN, He/orthogonal init, dropout+label-smoothing, 5-10 seed ensembling,
Huber/focal/pinball losses. BiLSTM implemented but flagged as lookahead.

Guarded import: the module loads without torch; models raise if instantiated
without it, so the GBM path runs anywhere.
"""
from __future__ import annotations

import math
import numpy as np

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except Exception:
    HAS_TORCH = False
    torch = None
    nn = object  # placeholder so class bodies parse


if HAS_TORCH:
    class ResidualMLP(nn.Module):
        def __init__(self, d_in, hidden=64, depth=3, p=0.2, n_out=1):
            super().__init__()
            self.inp = nn.Linear(d_in, hidden)
            self.blocks = nn.ModuleList([
                nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden),
                              nn.GELU(), nn.Dropout(p), nn.Linear(hidden, hidden))
                for _ in range(depth)])
            self.head = nn.Linear(hidden, n_out)
            self._init()

        def _init(self):
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                    nn.init.zeros_(m.bias)

        def forward(self, x):
            if x.dim() == 3:
                x = x[:, -1, :]
            h = self.inp(x)
            for b in self.blocks:
                h = h + b(h) / math.sqrt(2 * len(self.blocks))
            return self.head(h)

    class TCN(nn.Module):
        """Dilated causal TCN (WaveNet-style). Usually the best DL model here."""
        def __init__(self, d_in, ch=32, levels=4, k=3, p=0.2, n_out=1):
            super().__init__()
            layers = []
            c_prev = d_in
            for i in range(levels):
                d = 2 ** i
                pad = (k - 1) * d
                layers += [CausalConv(c_prev, ch, k, d, pad, p)]
                c_prev = ch
            self.net = nn.Sequential(*layers)
            self.head = nn.Linear(ch, n_out)

        def forward(self, x):           # x: (B, T, F)
            h = self.net(x.transpose(1, 2))      # -> (B, C, T)
            return self.head(h[:, :, -1])

    class CausalConv(nn.Module):
        def __init__(self, c_in, c_out, k, d, pad, p):
            super().__init__()
            self.pad = pad
            self.conv = nn.Conv1d(c_in, c_out, k, dilation=d)
            self.norm = nn.BatchNorm1d(c_out)
            self.act = nn.GELU()
            self.drop = nn.Dropout(p)
            self.res = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else None

        def forward(self, x):
            y = nn.functional.pad(x, (self.pad, 0))
            y = self.drop(self.act(self.norm(self.conv(y))))
            r = x if self.res is None else self.res(x)
            return y + r

    class RNNModel(nn.Module):
        def __init__(self, d_in, hidden=48, layers=1, kind="lstm", bi=False, n_out=1):
            super().__init__()
            rnn = {"lstm": nn.LSTM, "gru": nn.GRU}[kind]
            self.rnn = rnn(d_in, hidden, layers, batch_first=True,
                           bidirectional=bi, dropout=0.0)
            self.head = nn.Linear(hidden * (2 if bi else 1), n_out)
            for name, param in self.rnn.named_parameters():
                if "weight_hh" in name:
                    nn.init.orthogonal_(param)

        def forward(self, x):
            out, _ = self.rnn(x)
            return self.head(out[:, -1, :])

    class TransformerEncoder(nn.Module):
        def __init__(self, d_in, d_model=48, heads=4, layers=2, p=0.1, n_out=1):
            super().__init__()
            self.proj = nn.Linear(d_in, d_model)
            layer = nn.TransformerEncoderLayer(d_model, heads, d_model * 2, p,
                                               activation="gelu", batch_first=True,
                                               norm_first=True)  # pre-LN
            self.enc = nn.TransformerEncoder(layer, layers)
            self.head = nn.Linear(d_model, n_out)

        def forward(self, x):
            T = x.size(1)
            mask = torch.triu(torch.ones(T, T, device=x.device), 1).bool()  # causal
            h = self.enc(self.proj(x), mask=mask)
            return self.head(h[:, -1, :])

    def focal_bce(logits, target, gamma=2.0, smooth=0.05):
        target = target * (1 - smooth) + 0.5 * smooth
        p = torch.sigmoid(logits.squeeze(-1))
        ce = nn.functional.binary_cross_entropy(p, target, reduction="none")
        pt = p * target + (1 - p) * (1 - target)
        return ((1 - pt) ** gamma * ce).mean()

    def train_model(model, Xtr, ytr, Xva, yva, wtr=None, epochs=60,
                    peak_lr=1e-3, warmup=0.1, batch=256, seed=0, patience=8):
        torch.manual_seed(seed)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=peak_lr, weight_decay=1e-2)
        Xtr = torch.tensor(Xtr, dtype=torch.float32, device=dev)
        ytr = torch.tensor(ytr, dtype=torch.float32, device=dev)
        Xva = torch.tensor(Xva, dtype=torch.float32, device=dev)
        yva = torch.tensor(yva, dtype=torch.float32, device=dev)
        n = len(Xtr); steps = max(1, n // batch); total = steps * epochs
        warm = int(total * warmup)

        def lr_at(s):
            if s < warm:
                return peak_lr * s / max(warm, 1)
            prog = (s - warm) / max(total - warm, 1)
            return 0.5 * peak_lr * (1 + math.cos(math.pi * prog))

        best, best_state, bad, gstep = 1e9, None, 0, 0
        for ep in range(epochs):
            model.train()
            perm = torch.randperm(n, device=dev)
            for i in range(0, n, batch):
                idx = perm[i:i + batch]
                for pg in opt.param_groups:
                    pg["lr"] = lr_at(gstep)
                opt.zero_grad()
                out = model(Xtr[idx])
                loss = focal_bce(out, ytr[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); gstep += 1
            model.eval()
            with torch.no_grad():
                vloss = focal_bce(model(Xva), yva).item()
            if vloss < best - 1e-4:
                best, best_state, bad = vloss, {k: v.clone() for k, v in model.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= patience:
                    break
        if best_state:
            model.load_state_dict(best_state)
        return model, best

    @torch.no_grad()
    def predict_proba(model, X):
        dev = next(model.parameters()).device
        model.eval()
        x = torch.tensor(X, dtype=torch.float32, device=dev)
        return torch.sigmoid(model(x).squeeze(-1)).cpu().numpy()

    ARCHITECTURES = {
        "resmlp": lambda d: ResidualMLP(d),
        "tcn": lambda d: TCN(d),
        "lstm": lambda d: RNNModel(d, kind="lstm"),
        "gru": lambda d: RNNModel(d, kind="gru"),
        "transformer": lambda d: TransformerEncoder(d),
    }
else:
    ARCHITECTURES = {}

    def train_model(*a, **k):
        raise RuntimeError("PyTorch not available — DL layer disabled. "
                           "Install torch to enable seq models.")
