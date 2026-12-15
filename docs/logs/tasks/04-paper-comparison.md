# Task Log 4: Comparison at Zanoun settings
_Last updated: 2026-12-15_

## Scope
Generate a dataset with the same settings as Zanoun et al. 2026 (only difference: simulated, not measured) and show that our MLP 2x64 beats the paper's MLP 1x32.

## Completed
- 2026-12-15: options added on main, defaults reproduce the current dataset: `data.voltage_limits` (iec / en50160, EN 50160 Table 1 for h <= 25) and `data.load_sampling: fixed` with `data.R_L_fixed: 208.3` in `sample_scenario.m`; new params section `features.extra_inputs` (inputs besides Re/Im Vh: G, L_up, P, Q) read by `build_xy` in `utils.py`; P, Q = 1.5 sum_h Re/Im(Vh Ih*) in new `power_pq`; MLflow run label now includes the inputs (e.g. `uniform_G-h25-G_L_up`). Checked: default inputs give exactly the old X; P / (559^2/R_L) mean 1.007, power factor >= 0.92.
- 2026-12-15: MATLAB 3-scenario trial with defaults (iec, uniform_G) identical to batch_001 (scenario settings and v, i waveforms, max diff 0.0).
- 2026-12-15: `dvc commit -f export_config generate`, then `dvc exp run` (experiment `gruff-farl`) re-ran the Python stages with the new code: all CV and test metrics identical (MLP_2x64 2.48 %, MLP 7.19 %, DT 31.67 %, RF 22.22 %). Committed as b591f3a and tagged `v1-midterm` (moved from d1a2290).
- 2026-12-15: at a fixed load, `5-make_plots.py` error-by-load gives nan for the empty load bands (harmless warnings); waveform examples (600 W / 7500 W) pick the nearest scenarios, all near 1.5 kW.
- 2026-12-15: run 1 on `zanoun-settings` (experiment `alike-snog`): fixed 208.3 ohm, EN 50160, inputs [P, Q, L_up]. Simulation 11.4 min (0.22 s per scenario), 0 failed; I1 2.85-3.35 A; PoC THDv mean 5.08 %, max 8.06 %; truncation floor 4.26 %.
  - CV RRMSE: LR 14.08, MLP_32 2.46 +- 0.06, MLP_64 1.83, MLP_64x64 1.21 +- 0.04, MLP_128x128 1.21, best DT 25.54 (dNone_l16), best RF 18.56 (n500_dNone_f0.5) %.
  - Test (600): MLP 1x32 RRMSE 2.41 % (median 1.66), MAPE h>1 6.60 %, phase MAE 3.55 deg, I1 MAPE 0.10 %; MLP_2x64 1.06 % (median 0.63), MAPE h>1 2.98 %, phase 1.60 deg, I1 0.04 %; LR 13.92 %; DT 24.71 %; RF 17.54 %. Paper: NN ~3 %, RF ~10 %, DT ~15 %.
  - Our 1x32 reproduces the paper's ~3 %, so the 7.2 % on the main dataset comes from the varying load, not the circuit or training. MLP_2x64 halves the 1x32 error. No RC-load run needed.
  - I1 MAPE 0.10 % (vs 2.82 % on the main dataset) shows the P/Q leakage of I1.
  - Trees are worse than the paper's (RF 17.5 vs ~10, DT 24.7 vs ~15); they used MATLAB Bayesian tuning, we use our grid with multi-output sklearn trees.
  - Tree settings kept from main (DT d10_l8 25.77, RF n500_d20_f0.5 18.56 in CV): within one std of this dataset's best, so no change. MLP 128x128 ties 64x64 (1.21 %); 2x64 kept.
- 2026-12-15: run 2 on `zanoun-settings` (experiment `prest-curn`, `dvc exp run -S "features.extra_inputs=[L_up]"`): same data, inputs Re/Im Vh + L_up only (19 inputs).
  - CV RRMSE: LR 20.49, MLP_32 5.11 +- 0.11, MLP_64 4.12, MLP_64x64 2.03 +- 0.06 (best), MLP_128x128 2.38, best DT 31.24 (dNone_l16), best RF 23.32 (n500_dNone_f1.0) %.
  - Test (600): MLP 1x32 RRMSE 4.74 % (median 3.57), MAPE h>1 11.30 %, phase MAE 6.68 deg, I1 MAPE 0.18 %; MLP_2x64 1.71 % (median 1.05), MAPE h>1 3.93 %, phase 2.34 deg, I1 0.08 %; LR 20.51 %; DT 29.95 %; RF 22.81 %.
  - Run 1 vs run 2 (test RRMSE): 1x32 2.41 -> 4.74 %, 2x64 1.06 -> 1.71 %. Removing P, Q doubles the 1x32 error; 2x64 is hurt much less.
  - At a fixed load I1 is nearly constant (2.85-3.35 A), so I1 is easy even without P, Q (MAPE 0.18 %). The P, Q gain is mostly in the harmonics (1x32 MAPE h>1 6.60 -> 11.30 %): P and Q are sums over all orders of Re/Im(Vh Ih*), so they also carry harmonic-current information, and Q carries the fundamental phase, which is tied to the conduction pattern.
  - 2x64 vs 1x32: 2.3x lower RRMSE with paper inputs, 2.8x lower without P, Q. The claim holds in both setups and is stronger without the current-derived inputs.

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
- Branch `zanoun-settings`: params set to load_sampling fixed (208.3 ohm), voltage_limits en50160, extra_inputs [P, Q, L_up] (run label `fixed-h25-P_Q_L_up`); run 1 = paper inputs, run 2 = extra_inputs [L_up]; both done.
- Commit run 2 on the branch; comparison table for the slides (Stage 4).

## Ideas / under consideration
- Plan agreed 2026-12-15: EN 50160 limits; keep LC + R; two input sets from the same raw data: (a) paper inputs Re/Im Vh + P, Q + L_up, (b) Re/Im Vh + L_up only; also report h > 1 metrics; run on a git branch `zanoun-settings`.
- If MLP 1x32 is far from 3 %, one extra run with an RC load (no DC inductors) to see if the circuit is the reason.
