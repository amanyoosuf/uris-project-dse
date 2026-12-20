"""Static WLS on a sample of test snapshots, using pseudo-measurements at every load bus.
WLS estimates the PRESENT only, so its forecast is 'hold the estimate'."""
import warnings
import numpy as np
warnings.filterwarnings("ignore")
import pandapower as pp
import pandapower.networks as nw
from pandapower.estimation import estimate

N_SAMPLES, SLACK_V, HORIZONS = 300, 1.05, [1, 3, 6]
d = np.load("measurements.npz")
Z, V, sensors = d["Z"], d["V"], d["sensors"]
test = np.arange(int(0.7 * len(V)) + int(0.1 * len(V)), len(V))
rng = np.random.default_rng(0)
now_err, hold_err, failed = [], [], 0
for i in range(N_SAMPLES):
    print(f"snapshot {i + 1}/{N_SAMPLES}", flush=True)
    day, t = rng.choice(test), int(rng.integers(5, 138))
    z = Z[day, t]
    net = nw.case33bw()
    net.ext_grid["vm_pu"] = SLACK_V
    scale = z[6] / net.load.p_mw.sum()            # share substation power among loads
    for bus, p, q in zip(net.load.bus, net.load.p_mw, net.load.q_mvar):
        # bus power uses load convention: positive = consumption
        pp.create_measurement(net, "p", "bus", p * scale, max(0.3 * p * scale, 0.005), int(bus))
        pp.create_measurement(net, "q", "bus", q * scale, max(0.3 * q * scale, 0.005), int(bus))
    for k, b in enumerate(sensors):
        pp.create_measurement(net, "v", "bus", z[k], 0.002 * z[k], int(b) - 1)
    try:
        res = estimate(net, init="flat")
        if not (res["success"] if isinstance(res, dict) else res):
            raise RuntimeError
    except Exception:
        failed += 1
        continue
    est = net.res_bus_est.vm_pu.values
    now_err.append(est - V[day, t])
    hold_err.append([est - V[day, t + h] for h in HORIZONS])
e, h = np.array(now_err), np.array(hold_err)
print(f"solved {len(e)}, failed {failed}")
print(f"WLS now     RMSE {np.sqrt((e**2).mean()):.5f}  MAE {np.abs(e).mean():.5f}")
for k, hz in enumerate(HORIZONS):
    print(f"WLS {hz*10:2d} min  RMSE {np.sqrt((h[:,k]**2).mean()):.5f}  MAE {np.abs(h[:,k]).mean():.5f}")
