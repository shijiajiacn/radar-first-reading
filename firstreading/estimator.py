"""One-dimensional CNN along the heart-rate axis, and its training on source participants only."""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .features import GRID


class RateNet(nn.Module):
    """rows = 128 for the Primary estimator (37,937 parameters), 32 for the Original (22,577)."""

    def __init__(self, rows=128):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(34, 32, 5, padding=2, bias=False), nn.BatchNorm1d(32), nn.SiLU(),
            nn.Conv1d(32, 32, 7, padding=3, bias=False), nn.BatchNorm1d(32), nn.SiLU(),
            nn.Dropout1d(0.1),
            nn.Conv1d(32, 32, 7, padding=9, dilation=3, bias=False), nn.BatchNorm1d(32), nn.SiLU(),
            nn.Conv1d(32, 16, 5, padding=2, bias=False), nn.BatchNorm1d(16), nn.SiLU(),
            nn.Conv1d(16, 1, 1))
        if rows != 32:      # replaced afterwards, so that a seed gives the initial weights of the published runs
            self.body[0] = nn.Conv1d(rows + 2, 32, 5, padding=2, bias=False)
        b = (torch.arange(40.0, 181.0) - 75.0) / 35.0
        self.register_buffer("coord", torch.stack([b, b ** 2]))

    def forward(self, x):
        return self.body(torch.cat([x, self.coord.expand(len(x), -1, -1)], 1))[:, 0]


def predict(net, x, device="cpu", batch=512):
    net.eval()
    with torch.no_grad():
        return np.concatenate([net(torch.as_tensor(x[i:i + batch], device=device)).softmax(1).cpu().numpy()
                               for i in range(0, len(x), batch)])


def validation_weights(hr, rest, subject):
    """Person-balanced weights: 0.30 rest, 0.35 post-exercise below 100 bpm, 0.35 at or above 100 bpm."""
    w = np.zeros(len(hr))
    for group, share in ((rest, 0.30), (~rest & (hr < 100), 0.35), (~rest & (hr >= 100), 0.35)):
        if group.any():
            _, i, n = np.unique(subject[group], return_inverse=True, return_counts=True)
            w[group] = share / (len(n) * n[i])
    return w / w.sum()


def fit(x, hr, train, val, fold, seed, select="mae", val_weight=None, subsets=None, js=0.0, false_high=0.0,
        epochs=24, device="cpu"):
    """Train one model. `train` and `val` index windows with a valid reference.

    select     "mae": weighted validation error (Primary); "crps": ranked probability score (Original).
    subsets    optional (K, N, rows, 141) features from channel subsets, for paired training.
    js         weight of the Jensen-Shannon term between full-array and subset outputs (JS model: 1).
    false_high weight of the mass at or above 100 bpm when the reference is below 95 bpm (JS+FH model: 0.3).
    """
    torch.manual_seed(261215 + 100 * seed + fold)
    net = RateNet(x.shape[1]).to(device)
    x = torch.as_tensor(x, device=device)
    y = torch.as_tensor(np.asarray(hr, "f"), device=device)
    tr, va = (torch.as_tensor(i, device=device) for i in (train, val))
    views = None if subsets is None else torch.as_tensor(subsets, device=device)
    grid = torch.as_tensor(GRID, dtype=torch.float32, device=device)
    target = F.softmax(-0.5 * ((y[:, None] - grid) / 2.0) ** 2, 1)
    w = None if val_weight is None else torch.as_tensor(val_weight, dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=0.0002)
    best, state, epoch = np.inf, None, -1
    for ep in range(epochs):
        net.train()
        for i in tr[torch.randperm(len(tr), device=device)].split(256):
            if len(i) < 2:
                continue
            inputs = x[i]
            if views is not None:
                pick = torch.randint(len(views), (len(i),), device=device)
                inputs = torch.cat([inputs, views[pick, i]], 0)
            logp = net(inputs).log_softmax(1).reshape(-1, len(i), len(GRID))
            p = logp.exp()
            loss = (-(target[i][None] * logp).sum(2) + 0.02 * torch.abs(p @ grid - y[i][None])).mean()
            if js and views is not None:
                mid = torch.logsumexp(logp, dim=0) - np.log(2.0)
                loss = loss + js * (p * (logp - mid[None])).sum(2).mean()
            low = y[i] < 95.0
            if false_high and low.any():
                loss = loss + false_high * p[:, low, 60:].sum(2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            scores = []
            for source in [x] if views is None else [x, views[0]]:
                p = torch.cat([net(source[i]).softmax(1) for i in va.split(512)])
                if select == "crps":
                    step = (grid[None] >= y[va, None]).float()
                    scores.append(float(((p.cumsum(1) - step) ** 2).sum(1).mean()))
                else:
                    scores.append(float(torch.abs(p @ grid - y[va]) @ w))
            score = float(np.mean(scores))
        if score < best:
            best, epoch = score, ep
            state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    return net.eval(), dict(epoch=epoch, validation=best)
