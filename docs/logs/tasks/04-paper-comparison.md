# Task Log 4: Comparison at Zanoun settings
_Last updated: 2026-12-15_

## Scope
Generate a dataset with the same settings as Zanoun et al. 2026 (only difference: simulated, not measured) and show that our MLP 2x64 beats the paper's MLP 1x32.

## Completed

## Key decisions
- 2026-12-15: asked by the professor (meeting 14 Dec). This comparison is shown only at the start of the slides; all later results show only our model.
- 2026-12-15: agreed as Stage 2.

## Data notes & gotchas
- Paper settings: fixed operating point 1.5 kW, 3000 scenarios (1000 per L_up in {100, 400, 800} uH, R_up 0.25 ohm), voltage magnitudes within EN 50160 limits, THDv < 8 %, phases uniform 0-360 deg, >= 10-period windows, h <= 25, inputs Re/Im of Vh, P, Q, Z_up.
- Fixed load for 1.5 kW: R_L = Vdc^2 / P = 559^2 / 1500 ~ 208 ohm (Vdc = 3 sqrt(3)/pi x 338 V).
- 1.5 kW is in the discontinuous (light-load) region at all three L_up levels.

## Pending
- Add a fixed-load option to params.yaml / sample_scenario.m.
- Generate the dataset, train MLP 1x32 and 2x64, compare.

## Ideas / under consideration
- Voltage limits: switch to EN 50160 for this run? (differs from IEC 61000-2-2 only slightly for h = 19-25).
- Inputs: use P and Q like the paper, since 1/R_L is constant at a fixed load?
- Keep our LC filter + R load rather than the paper's RC load (proposed).
