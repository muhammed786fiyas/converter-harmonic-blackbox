# Task Log 5: More light-load data and higher harmonic orders
_Last updated: 2026-12-15_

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

## Key decisions
- 2026-12-15: Prof. Krishna Vasudevan: find the R_L where the phase current just touches zero between the two humps; more scenarios above that R_L (light load), fewer below.
- 2026-12-15: do the higher harmonic orders (up to 49th, 6k +- 1: 17 orders) in the same simulation run as the light-load data.
- 2026-12-15: agreed as Stage 3, after the paper comparison.
- 2026-12-15: replace the input G = 1/R_L by P_nom = 559^2 / R_L (nominal DC power) in Stage 3. Same information up to a constant (identical results after scaling), but it is what a grid study knows and every device has one. Q only as an input for devices with a Q setting (e.g. PV inverter with reactive-power control); a diode rectifier has none. Measured P, Q are not used as inputs (computed from the current, they leak the targets).

## Data notes & gotchas
- Error grows at light load (MLP 2x64 test RRMSE: < 1 kW 12.5 %, 1-2 kW 5.9 %, 2-4 kW 1.8 %, > 4 kW 0.9 %).
- The boundary depends on L_up (more inductance -> boundary at lighter load) and is blurred by the random voltage harmonics.
- Storage at 20 kHz covers up to 10 kHz, enough for the 49th (2450 Hz).
- 2026-12-15: Stage 2 shows MLP 1x32 at 2.4 % at a fixed 1.5 kW, so most of the error on the main dataset comes from the load variation, mainly light load.
- EN 50160 limits are defined only up to h = 25: Stage 3 (h <= 49) must use `voltage_limits: iec`.

## Pending
- `matlab/find_ccm_boundary.m`: pure sine, fine R_L sweep per L_up, find where the dip touches zero.
- Set the light/heavy split from the boundary (proposed ~70 % light / 30 % heavy, threshold per L_up) in params.yaml.
- Harmonics up to 49 in params.yaml; generate, train, compare by load band.
- Also build an h <= 25 dataset from the same raw data to separate the two effects.
- Rename the input G to P_nom (`build_xy`, `features.extra_inputs`, plot labels) with the Stage 3 re-run.

## Ideas / under consideration
