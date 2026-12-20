# Data provenance and validation

All data in this project is synthetic. Nothing is measured and no private data is used.

## Where the data comes from
| Item | Source | Real or synthetic |
|---|---|---|
| Network (33 buses, 37 lines, base loads) | Pandapower built-in `case33bw`, from Baran & Wu (1989) | Standard public test case |
| Substation (slack) voltage | Raised from 1.00 to 1.05 p.u. by the author (`SLACK_V` in `ev_load_generator.py`) | Modelling choice, pending supervisor confirmation |
| Baseline daily load curve | Sine function chosen by the author (+/-20 % in the deterministic day, 15-25 % random in the randomised set, peak 18:00, or 17:00-20:00 in the randomised set) | Synthetic |
| EV charging curve | Parametric model in `load_profiles.py`: evening peak (19:30, sigma 1.5 h) plus a smaller overnight bump (01:00, 30 % of peak height) | Synthetic scenario assumptions, not fitted to charging data |
| Per-load variation (randomised set only) | Fixed size scale ~ N(1, 0.05) per load, plus per-step noise ~ N(0, 0.01) per load | Synthetic |
| EV placement (randomised set only) | 8-12 randomly chosen loads receive the EV charging; their weight keeps total EV energy similar to the uniform case | Synthetic |
| Bus voltages | AC power flow (Pandapower) at each timestep | Computed from the model, not measured |

## EV charging model and assumptions
Peak EV load (multiple of base load) = households x penetration x charger power x peak charging fraction / base load.

| Parameter | Value | Status |
|---|---|---|
| EV penetration (EVs per household) | 0.25 in the deterministic day; uniform 0.10-0.40 per trajectory in the randomised set | Scenario range chosen by the author |
| Households on the feeder | 2,000 | Assumption (base load 3,715 kW / about 1.9 kW per household) |
| Charger power | 7 kW | Assumption (typical home AC charger) |
| Fraction of EVs charging at the evening peak | 0.25 | Assumption |
| Evening peak time | 19.5 h (randomised set: normal, mean 19.5 h, sd 0.75 h) | Assumption |

These parameters are scenario assumptions motivated by Hong Kong EV adoption (about 149,000 EVs on the road, and over 70 % of new private car registrations being electric, as cited in the proposal [1][2]). They are not derived from Hong Kong statistics and are not fitted to measured charging data. The resulting peak EV load is about 0.09-0.38 times base load.

## Datasets
| File | Content |
|---|---|
| `ieee33_ev_voltage_dataset.npy` | One deterministic 24 h trajectory, shape (144, 33); loads scale together |
| `ieee33_ev_voltage_dataset_multi.npy` | Randomised trajectories, shape (N, 144, 33); currently N = 100 (planned: 1,000) |
| `simulation_time_axis.npy` | 144 time points, 10 minutes apart |
| `generation_params.json` | Seed, library versions, slack voltage, default profile and EV assumptions, and the parameters of every randomised trajectory |

Current summary values: single day, minimum 0.9291 p.u. at IEEE bus 18 (19:20), 5.9 % of readings below 0.95 p.u.; 100 randomised trajectories, minimum 0.8920 p.u., 6.0 % of readings below 0.95 p.u.

## How correctness is checked
1. `validate_base_case.py`: the original network at 1.0 p.u. slack is compared with commonly reported values (loads, minimum voltage, losses). It does not use the raised slack voltage.
2. `check_data.py`: shapes, 10-minute spacing, no NaN, slack bus at 1.05 p.u., voltages in a plausible range, and the multi dataset's shape, finiteness and trajectory diversity.
3. `ev_load_generator.py` refuses to save if any power flow fails to converge. In the randomised set, failed trajectories are skipped and re-drawn (up to 3 x N attempts).
4. Every dataset is regenerated from code. `generation_params.json` stores the seed, parameters and library versions.

## Known limitations
- The deterministic day scales all loads together. The randomised set varies each load and concentrates EV charging on 8-12 loads, but the EV locations are random and not based on real charger locations.
- The EV charging shape and all charging parameters are assumptions, not fitted to measured data.
- Raising the slack voltage to 1.05 p.u. removes the permanent undervoltage of the standard feeder (0.9131 p.u. at base load). The 0.95 p.u. violations in the data therefore come mostly from the evening peak load.
- No solar or other distributed generation, and no model error or topology changes.
- One feeder topology only.
- The sparse measurement (sensor) model is not implemented yet.

## References
- [1] E. Liu, "Commercial EV use needs boost after car owner tax break ends, green groups say," South China Morning Post, Feb. 28, 2026.
- [2] Environment and Ecology Bureau, HKSAR Government, "Government updates Hong Kong Roadmap on Popularisation of Electric Vehicles," Press Release, Feb. 12, 2026.
- M. E. Baran and F. F. Wu, "Network reconfiguration in distribution systems for loss reduction and load balancing," IEEE Trans. Power Delivery, vol. 4, no. 2, pp. 1401-1407, Apr. 1989.
- L. Thurner et al., "pandapower: An open-source Python tool for convenient modeling, analysis, and optimization of electric power systems," IEEE Trans. Power Systems, vol. 33, no. 6, pp. 6510-6521, Nov. 2018.

## Sparse measurements (Phase 2 final)
- 6 voltage-magnitude sensors at IEEE buses 1, 9, 18, 22, 25 and 33 (assumed locations)
- Voltage noise: Gaussian, std 0.2% of reading (assumed)
- Substation active and reactive power measured, noise std 1% (assumed)
- Substation voltage fixed at 1.05 p.u. (modelling choice, pending supervisor confirmation)
- All values are synthetic; nothing is measured data.
- Split: 70/10/20 by whole days (700/100/200 days), seed 42