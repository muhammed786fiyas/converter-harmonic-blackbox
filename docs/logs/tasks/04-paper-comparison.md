# Task Log 4: Comparison at Zanoun settings
_Last updated: 2026-12-15_

## Scope
Generate a dataset with the same settings as Zanoun et al. 2026 (only difference: simulated, not measured) and show that our MLP 2x64 beats the paper's MLP 1x32.

## Completed
- 2026-12-15: options added on main, defaults reproduce the current dataset: `data.voltage_limits` (iec / en50160, EN 50160 Table 1 for h <= 25) and `data.load_sampling: fixed` with `data.R_L_fixed: 208.3` in `sample_scenario.m`; new params section `features.extra_inputs` (inputs besides Re/Im Vh: G, L_up, P, Q) read by `build_xy` in `utils.py`; P, Q = 1.5 sum_h Re/Im(Vh Ih*) in new `power_pq`; MLflow run label now includes the inputs (e.g. `uniform_G-h25-G_L_up`). Checked: default inputs give exactly the old X; P / (559^2/R_L) mean 1.007, power factor >= 0.92.
- 2026-12-15: MATLAB 3-scenario trial with defaults (iec, uniform_G) identical to batch_001 (scenario settings and v, i waveforms, max diff 0.0).
- 2026-12-15: `dvc commit -f export_config generate`, then `dvc exp run` (experiment `gruff-farl`) re-ran the Python stages with the new code: all CV and test metrics identical (MLP_2x64 2.48 %, MLP 7.19 %, DT 31.67 %, RF 22.22 %). This commit becomes tag `v1-midterm` (moved from d1a2290).

## Key decisions
- 2026-12-15: asked by the professor (meeting 14 Dec). This comparison is shown only at the start of the slides; all later results show only our model.
- 2026-12-15: agreed as Stage 2.

## Data notes & gotchas
- Paper settings: fixed operating point 1.5 kW, 3000 scenarios (1000 per L_up in {100, 400, 800} uH, R_up 0.25 ohm), voltage magnitudes within EN 50160 limits, THDv < 8 %, phases uniform 0-360 deg, >= 10-period windows, h <= 25, inputs Re/Im of Vh, P, Q, Z_up.
- Fixed load for 1.5 kW: R_L = Vdc^2 / P = 559^2 / 1500 ~ 208 ohm (Vdc = 3 sqrt(3)/pi x 338 V).
- 1.5 kW is in the discontinuous (light-load) region at all three L_up levels.
- 2026-12-15: checked in the paper (Sec. 2.2, 2.4): upstream grid is series R 0.25 ohm + L {100, 400, 800} uH, same as ours; DC side is an "equivalent RC load" (no DC inductor, C and R not given), ours is LC filter + R; RRMSE (Eq. 4) is time-domain, relative to RMS of the true current, same as ours; NN 1x32 tanh ~3 %, RF ~10 %, DT ~15 %.
- 2026-12-15: P and Q in the paper are computed from measured V and I (train and test); P + jQ ~ 1.5 V1 I1*, so they nearly give I1. In their harmonic load flow (OpenDSS, CIGRE LV, bus R11) P and Q come from the load demand instead.

## Pending
- Commit on main, move tag `v1-midterm`.
- Branch `zanoun-settings`: fixed load, EN 50160; run with extra_inputs [P, Q, L_up] (paper) and [L_up]; compare MLP 1x32 vs 2x64.

## Ideas / under consideration
- Plan agreed 2026-12-15: EN 50160 limits; keep LC + R; two input sets from the same raw data: (a) paper inputs Re/Im Vh + P, Q + L_up, (b) Re/Im Vh + L_up only; also report h > 1 metrics; run on a git branch `zanoun-settings`.
- If MLP 1x32 is far from 3 %, one extra run with an RC load (no DC inductors) to see if the circuit is the reason.
