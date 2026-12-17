# Task Log 5: More light-load data and higher harmonic orders
_Last updated: 2026-12-17_

## Scope
New dataset with more scenarios in the light-load (discontinuous conduction) region and harmonic orders up to the 49th; retrain and compare error by load band.

## Completed
- 2026-12-15: analysis of the 3000 existing scenarios (pulses per cycle of i_r, threshold 1 % of peak). Share whose current touches zero inside the conduction block:

| Load | 100 uH | 400 uH | 800 uH |
|---|---|---|---|
| 0.4-1 kW | 1.00 | 1.00 | 0.98 |
| 1-2 kW | 1.00 | 0.97 | 0.95 |
| 2-3 kW | 0.91 | 0.92 | 0.81 |
| 3-4 kW | 0.76 | 0.69 | 0.45 |
| 4-5 kW | 0.65 | 0.57 | 0.26 |
| 5-6 kW | 0.51 | 0.26 | 0.11 |
| 6-7 kW | 0.21 | 0.17 | 0.05 |
| 7-8.6 kW | 0.19 | 0.03 | 0.01 |

- 2026-12-17: wrote `matlab/find_ccm_boundary.m` (pure sine, sweep 0.4-8.6 kW in 0.05 kW steps per L_up, reuses `run_scenario.m`; dip ratio = lowest i_r between the two humps / peak, boundary = first ratio above 1 %, interpolated; writes `results/tables/ccm_boundary.csv`). Checked the dip-ratio logic in Python on the 3000 main-dataset waveforms: share with ratio < 1 % per load band matches the earlier pulse-count table (e.g. 3-4 kW: 0.75 / 0.68 / 0.43 vs 0.76 / 0.69 / 0.45); light-load ratio about 0.001.
- 2026-12-17: ran `find_ccm_boundary` (495 runs, 2.5 min). Boundary (P_nom where the dip ratio first exceeds 1 %): 100 uH 4.62 kW (R_L 67.7 ohm), 400 uH 3.72 kW (84.1 ohm), 800 uH 2.96 kW (105.7 ohm); measured P 4.56 / 3.67 / 2.93 kW. Curves monotonic, light-side ratio <= 0.33 %, crossing within one 0.05 kW step. Saved `results/tables/ccm_boundary.csv`.
- 2026-12-17: options for Stage 3: `load_sampling: uniform_G` renamed `uniform_P` (same draw: uniform in 1/R_L = uniform in power); `light_heavy` takes `light_max_kW` as one value or one per L_up (order of `L_up_uH`); new input `P_nom` = 559^2 / R_L in kW in `build_xy` (`G` kept as an option). Checked: standardised P_nom equals standardised G (max diff 1e-15); Python copy of the light_heavy draw gives 71-72 % light per L_up over 0.43-8.5 kW.
- 2026-12-17: Stage 3 step 1 run (experiment `world-jota`): light_heavy, h <= 25, inputs [P_nom, L_up]. Simulation 10.6 min (0.20 s per scenario), 0 failed; I1 0.94-16.81 A; PoC THDv max 8.38 %; truncation floor 4.32 %.
  - CV RRMSE: LR 28.58, MLP_32 7.82, MLP_64 5.51, MLP_64x64 2.83 +- 0.11 (best), MLP_128x128 3.35, best DT 36.13, best RF 26.19 %.
  - Test (600, about 70 % light): MLP_2x64 RRMSE 2.38 % (median 1.43), MAPE h>1 5.32 %, phase 3.29 deg; MLP 1x32 7.01 %; LR 26.05 %; DT 33.98 %; RF 24.00 %.
  - Test RRMSE by load band (< 1, 1-2, 2-4, > 4 kW), uniform dataset (v1-midterm) -> light_heavy: MLP_2x64 [12.49, 5.92, 1.84, 0.87] -> [6.70, 3.41, 1.72, 1.24]; MLP 1x32 [38.92, 14.42, 5.93, 2.48] -> [20.37, 9.81, 5.46, 3.22].
  - Light-load error about halved (< 1 kW 12.5 -> 6.7 %, 1-2 kW 5.9 -> 3.4 %), 2-4 kW unchanged, > 4 kW worse (0.87 -> 1.24 %) with 30 % of the data there. Overall 2.38 vs 2.48 % although the test set now holds many more light-load cases.
  - The two test sets differ (different scenarios and load mix); per-band numbers are the fair comparison for now, a common test set check is pending.
  - Tree settings kept (DT d10_l8 36.44, RF n500_d20_f0.5 26.21 in CV, within one std of this dataset's best).

## Key decisions
- 2026-12-15: Prof. Krishna Vasudevan: find the R_L where the phase current just touches zero between the two humps; more scenarios above that R_L (light load), fewer below.
- 2026-12-15: do the higher harmonic orders (up to 49th, 6k +- 1: 17 orders) in the same simulation run as the light-load data.
- 2026-12-15: agreed as Stage 3, after the paper comparison.
- 2026-12-17: the load range R_L 36.75-720 ohm (from the professor) is 5-100 % of an 8.5 kW rectifier (559^2/R_L); kept, and presented that way.
- 2026-12-17: use the pure-sine boundary to find the light/heavy threshold (the standard definition, for an ideal sinusoidal supply); the harmonics blur the boundary between scenarios, but the threshold only sets where the data is densest.
- 2026-12-17: light/heavy split: threshold per L_up = pure-sine boundary [4.62, 3.72, 2.96] kW, light_fraction 0.7, uniform in power on each side.
- 2026-12-17: Stage 3 plan, one change at a time: (1) 3000 scenarios, h <= 25, light_heavy vs the uniform dataset (tag `v1-midterm`), compared per load band and on a common test set, since the light_heavy test set holds more hard light-load cases; (2) h <= 49 (17 orders, IEC limits) as a separate simulation, compared on RRMSE vs the simulated waveform and the per-order errors for h <= 25 (RRMSE vs the truncated reconstruction is not comparable across harmonic sets); (3) learning curve (25/50/75/100 % of the training set) on the final setup; (4) scale up (e.g. 9000) only if the error is still falling.
- 2026-12-17: Stage 3 runs on main as the next version of the main model; the uniform baseline stays at tag `v1-midterm`.
- 2026-12-15: replace the input G = 1/R_L by P_nom = 559^2 / R_L (nominal DC power) in Stage 3. Same information up to a constant (identical results after scaling), but it is what a grid study knows and every device has one. Q only as an input for devices with a Q setting (e.g. PV inverter with reactive-power control); a diode rectifier has none. Measured P, Q are not used as inputs (computed from the current, they leak the targets).

## Data notes & gotchas
- Error grows at light load (MLP 2x64 test RRMSE: < 1 kW 12.5 %, 1-2 kW 5.9 %, 2-4 kW 1.8 %, > 4 kW 0.9 %).
- The boundary depends on L_up (more inductance -> boundary at lighter load) and is blurred by the random voltage harmonics.
- 2026-12-17: the pure-sine boundary lies 0.3-1.2 kW below the load where half of the 3000 harmonic scenarios still touch zero (about 5.2 / 4.9 / 3.2 kW for 100 / 400 / 800 uH): the voltage harmonics keep the current touching zero up to heavier loads, and the band is wide (at 100 uH ~17 % still touch zero at 8 kW). Below the pure-sine boundary almost every scenario is pulsed; above it is a mixed zone.
- Storage at 20 kHz covers up to 10 kHz, enough for the 49th (2450 Hz).
- 2026-12-15: Stage 2 shows MLP 1x32 at 2.4 % at a fixed 1.5 kW, so most of the error on the main dataset comes from the load variation, mainly light load.
- EN 50160 limits are defined only up to h = 25: Stage 3 (h <= 49) must use `voltage_limits: iec`.

## Pending
- Step 1: commit the run; common test set comparison with `v1-midterm` (both models on both test sets, per load band).
- Step 2: h <= 49 dataset (separate simulation, IEC limits); compare as in the plan.
- Step 3: learning curve on the final setup; step 4: scale up if worthwhile.

## Ideas / under consideration
