"""Baselines + LSTM for 10/30/60 min ahead voltage forecasting from sparse measurements."""
import copy
import numpy as np
import torch, torch.nn as nn

SEED, WINDOW, HORIZONS, LIMIT = 42, 18, [1, 3, 6], 0.95
torch.manual_seed(SEED)
d = np.load("measurements.npz")
Z, V = d["Z"], d["V"]
N, T, _ = Z.shape
n_tr, n_va = int(0.7 * N), int(0.1 * N)            # split by whole days: 70/10/20
split = {"train": slice(0, n_tr), "val": slice(n_tr, n_tr + n_va), "test": slice(n_tr + n_va, N)}

zm, zs = Z[split["train"]].mean((0, 1)), Z[split["train"]].std((0, 1)) + 1e-9
vm, vs = V[split["train"]].mean((0, 1)), V[split["train"]].std((0, 1)) + 1e-9
ang = 2 * np.pi * np.arange(T) / T
clock = np.stack([np.sin(ang), np.cos(ang)], 1)

def windows(part):
    z, v = (Z[split[part]] - zm) / zs, V[split[part]]
    z = np.concatenate([z, np.broadcast_to(clock, (len(z), T, 2))], 2)
    ends = range(WINDOW - 1, T - max(HORIZONS))    # index of the latest measurement
    X = np.stack([z[:, e - WINDOW + 1:e + 1] for e in ends], 1)
    Y = np.stack([v[:, [e + h for h in HORIZONS]] for e in ends], 1)
    now = np.stack([v[:, e] for e in ends], 1)
    return X, Y, now                               # (days, ends, ...)

data = {p: windows(p) for p in split}
def tensors(p):
    X, Y, _ = data[p]
    return (torch.tensor(X.reshape(-1, WINDOW, X.shape[-1]), dtype=torch.float32),
            torch.tensor(((Y - vm) / vs).reshape(-1, len(HORIZONS), 33), dtype=torch.float32))

class StaticDNN(nn.Module):                        # sees one snapshot only
    def __init__(self, f):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(f, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(),
                                 nn.Linear(128, 33 * len(HORIZONS)))
    def forward(self, x):
        return self.net(x[:, -1]).view(-1, len(HORIZONS), 33)

class LSTM(nn.Module):                             # 64 and 32 units, as in the proposal
    def __init__(self, f):
        super().__init__()
        self.l1 = nn.LSTM(f, 64, batch_first=True)
        self.l2 = nn.LSTM(64, 32, batch_first=True)
        self.head = nn.Sequential(nn.Linear(32, 128), nn.ReLU(), nn.Linear(128, 33 * len(HORIZONS)))
    def forward(self, x):
        h, _ = self.l2(self.l1(x)[0])
        return self.head(h[:, -1]).view(-1, len(HORIZONS), 33)

def train(model, name, max_epochs=200, patience=8):
    Xtr, Ytr = tensors("train"); Xva, Yva = tensors("val")
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    best, state, bad = 1e9, None, 0
    for ep in range(1, max_epochs + 1):
        model.train()
        for idx in torch.randperm(len(Xtr)).split(256):
            opt.zero_grad()
            nn.functional.mse_loss(model(Xtr[idx]), Ytr[idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val = nn.functional.mse_loss(model(Xva), Yva).item()
        if val < best:
            best, state, bad = val, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
        if ep % 5 == 0:
            print(f"{name} epoch {ep} val {val:.4f}", flush=True)
        if bad >= patience:
            break
    model.load_state_dict(state); model.eval()
    print(f"{name} BEST val {best:.4f}")
    torch.save(state, f"{name}.pt")
    return model

def predict(model):
    X, Y, _ = data["test"]
    with torch.no_grad():
        out = model(tensors("test")[0]).numpy()
    return out.reshape(Y.shape) * vs + vm

def evaluate(name, P):
    Y, now = data["test"][1], data["test"][2]
    for k, h in enumerate(HORIZONS):
        e = P[:, :, k] - Y[:, :, k]
        true, pred = Y[:, :, k] < LIMIT, P[:, :, k] < LIMIT
        tp = (true & pred).sum()
        onset = true & (now >= LIMIT)              # violation that has not started yet
        print(f"{name:12s} {h*10:2d} min  RMSE {np.sqrt((e**2).mean()):.5f}  MAE {np.abs(e).mean():.5f}  "
              f"precision {tp/max(pred.sum(),1):.3f}  recall {tp/max(true.sum(),1):.3f}  "
              f"new violations warned {(onset & pred).sum()/max(onset.sum(),1):.3f}")

now = data["test"][2]
# Persistence is given the TRUE present voltage at all 33 buses, which real sensors cannot provide.
evaluate("persistence*", np.repeat(now[:, :, None], len(HORIZONS), 2))
f = data["train"][0].shape[-1]
evaluate("static DNN", predict(train(StaticDNN(f), "static_dnn")))
evaluate("LSTM", predict(train(LSTM(f), "lstm")))
