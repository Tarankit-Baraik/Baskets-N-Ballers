"""Neural challenger for the garbage-time alarm: a GRU that reads the last 20 minutes instead of hand-made features."""
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from bnb.data import NOW, TEST, TRAIN
from bnb.winprob import alarm_rows

STEPS = 20


def _windows(m, rows):
    """rows x STEPS x 5. Minutes before tip-off repeat the first one."""
    f = np.column_stack([m.p, m.margin / 20, m.secs_left / 2880, m.volatility, m.elo_diff / 400]).astype(np.float32)
    start = np.arange(len(m)) - m.minute.to_numpy()
    at = np.arange(len(m))[rows]
    return f[np.maximum(at[:, None] - np.arange(STEPS - 1, -1, -1), start[rows][:, None])]


class Net(torch.nn.Module):
    def __init__(self, width=48):
        super().__init__()
        self.gru = torch.nn.GRU(5, width, batch_first=True)
        self.out = torch.nn.Sequential(torch.nn.Linear(width, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1))

    def forward(self, x):
        return self.out(self.gru(x)[0][:, -1]).squeeze(1)


def challenge(m, horizon=10, epochs=4):
    """Same rows, same split and same score as `winprob.fit_alarm`."""
    torch.manual_seed(0)
    torch.set_num_threads(8)
    m = m.reset_index(drop=True)
    X, y = alarm_rows(m, horizon)
    season = m.season[X.index].to_numpy()
    rows, y = X.index.to_numpy(), y.to_numpy().astype(np.float32)
    x = torch.from_numpy(_windows(m, rows))
    fit, val = np.isin(season, range(2021, TRAIN)), season == TRAIN
    t = torch.from_numpy(y)
    net, loss = Net(), torch.nn.BCEWithLogitsLoss()
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    take = np.where(fit & (rows % 2 == 0))[0]  # neighbouring minutes are near copies

    def score(mask):
        with torch.no_grad():
            return torch.cat([net(b) for b in x[np.where(mask)[0]].split(20_000)]).numpy()

    best = (0, None)
    for epoch in range(epochs):
        for i in torch.from_numpy(np.random.default_rng(epoch).permutation(take)).split(1024):
            opt.zero_grad()
            loss(net(x[i]), t[i]).backward()
            opt.step()
        auc = average_precision_score(y[val], score(val))
        if auc > best[0]:
            best = (auc, {k: v.clone() for k, v in net.state_dict().items()})
    net.load_state_dict(best[1])
    out = {name: {"pr_auc": average_precision_score(y[season == s], score(season == s)),
                  "roc_auc": roc_auc_score(y[season == s], score(season == s))} for name, s in (("test", TEST), ("now", NOW))}
    return {**out, "parameters": sum(p.numel() for p in net.parameters())}
