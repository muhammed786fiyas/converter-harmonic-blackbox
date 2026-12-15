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
- 2026-12-15: checked in the paper (Sec. 2.2, 2.4): upstream grid is series R 0.25 ohm + L {100, 400, 800} uH, same as ours; DC side is an "equivalent RC load" (no DC inductor, C and R not given), ours is LC filter + R; RRMSE (Eq. 4) is time-domain, relative to RMS of the true current, same as ours; NN 1x32 tanh ~3 %, RF ~10 %, DT ~15 %.
- 2026-12-15: P and Q in the paper are computed from measured V and I (train and test); P + jQ ~ 1.5 V1 I1*, so they nearly give I1. In their harmonic load flow (OpenDSS, CIGRE LV, bus R11) P and Q come from the load demand instead.

## Pending
- Add a fixed-load option to params.yaml / sample_scenario.m.
- Generate the dataset, train MLP 1x32 and 2x64, compare.

## Ideas / under consideration
- Plan agreed 2026-12-15: EN 50160 limits; keep LC + R; two input sets from the same raw data: (a) paper inputs Re/Im Vh + P, Q + L_up, (b) Re/Im Vh + L_up only; also report h > 1 metrics; run on a git branch `zanoun-settings`.
- If MLP 1x32 is far from 3 %, one extra run with an RC load (no DC inductors) to see if the circuit is the reason.
