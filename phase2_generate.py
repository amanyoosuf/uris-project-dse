"""Generate N randomised days (same random model as ev_load_generator.py) on all CPU cores.
Saves bus voltages AND substation P/Q.   python phase2_generate.py --n-traj 1000"""
import argparse, json, os
from multiprocessing import Pool
import numpy as np
import pandapower as pp
import pandapower.networks as nw
import load_profiles as lp

SLACK_V = 1.05
try:
    import numba  # noqa: F401  (optional, makes pandapower faster)
    NUMBA = True
except ImportError:
    NUMBA = False

def draw(n, seed):
    """All random numbers are drawn first, in order, so results do not depend on core count."""
    rng, t = np.random.default_rng(seed), lp.time_axis()
    n_load = len(nw.case33bw().load)
    for _ in range(n):
        p = lp.random_params(rng)
        base = lp.base_curve(t, p["base_amp"], p["base_peak_h"])
        ev = lp.ev_curve(t, p["ev_amp"], p["ev_peak_h"])
        scale = 1 + rng.normal(0, 0.05, n_load)
        n_ev = int(rng.integers(8, 13))
        idx = rng.choice(n_load, size=n_ev, replace=False)
        w = np.zeros(n_load); w[idx] = n_load / n_ev
        noise = 1 + rng.normal(0, 0.01, (t.size, n_load))
        yield (base[:, None] * scale + ev[:, None] * w) * noise

def simulate(m):
    net = nw.case33bw()
    net.ext_grid["vm_pu"] = SLACK_V
    p0, q0 = net.load.p_mw.values.copy(), net.load.q_mvar.values.copy()
    v, s = np.full((len(m), 33), np.nan), np.full((len(m), 2), np.nan)
    for i, row in enumerate(m):
        net.load["p_mw"], net.load["q_mvar"] = p0 * row, q0 * row
        try:
            pp.runpp(net, numba=NUMBA)
        except Exception:
            return None  # drop the whole day, never keep a partial one
        v[i] = net.res_bus.vm_pu.values
        s[i] = net.res_ext_grid[["p_mw", "q_mvar"]].values[0]
    return v, s

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-traj", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    out = []
    with Pool(os.cpu_count()) as pool:
        for i, r in enumerate(pool.imap(simulate, draw(a.n_traj, a.seed)), 1):
            if r is not None:
                out.append(r)
            if i % 25 == 0:
                print(f"{i}/{a.n_traj} days done", flush=True)
    V = np.stack([r[0] for r in out]); S = np.stack([r[1] for r in out])
    np.savez_compressed("dataset_full.npz", V=V, S=S)
    info = {"seed": a.seed, "requested": a.n_traj, "kept": len(V), "slack_v": SLACK_V,
            "pandapower": pp.__version__, "min_v": float(V.min()), "share_below_095": float((V < 0.95).mean())}
    json.dump(info, open("dataset_full.json", "w"), indent=2)
    print(info)
