"""Sparse, noisy measurement streams: |V| at 6 buses + substation P and Q."""
import numpy as np

SENSORS = [1, 9, 18, 22, 25, 33]   # IEEE bus numbers - confirm with supervisor
V_NOISE, PQ_NOISE, SEED = 0.002, 0.01, 7   # std as a fraction of the reading (assumed)

d = np.load("dataset_full.npz")
rng = np.random.default_rng(SEED)
v = d["V"][:, :, [b - 1 for b in SENSORS]]
v = v * (1 + rng.normal(0, V_NOISE, v.shape))
s = d["S"] * (1 + rng.normal(0, PQ_NOISE, d["S"].shape))
Z = np.concatenate([v, s], axis=2)          # (days, 144, 8)
assert np.isfinite(Z).all()
np.savez_compressed("measurements.npz", Z=Z, V=d["V"], sensors=SENSORS)
print("measurements", Z.shape, "targets", d["V"].shape)
