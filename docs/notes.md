# Notes

## Decisions
- Circuit: ideal 3-phase source built from 3 Controlled Voltage Sources (spsControlledVoltageSourceLib/Controlled Voltage Source), each driven by a vector Sine Wave (9 orders) + Sum of Elements.
- Z_up: Series RLC Branch, type RL, R_up = 0.25 ohm, L_up in {100, 400, 800} uH.
- DC side: 1.25 mH on each rail, 500 uF (pre-charged to Vc0 = 559 V), RL.
- Model variables (H, W_h, V_amp, PH_r/y/b, R_up, L_up, R_L, Vc0) have defaults in the model PreLoadFcn; generate_dataset overrides them per run via Simulink.SimulationInput.
- Harmonic orders: 1, 5, 7, 11, 13, 17, 19, 23, 25. Magnitudes uniform in [0, IEC 61000-2-2 limit], redraw if THDv > 8 %. Phases uniform 0-360 deg, fundamental fixed at 338 V, 0 deg.
  (Paper uses EN 50160 limits; they differ only for h >= 19.)
- RL drawn uniform in 1/RL over [36.75, 720] ohm, i.e. uniform load power 0.43-8.5 kW. The paper used one fixed 1.5 kW load, so varying RL is an extension.
- Dataset: 3000 scenarios, 1000 per L level, seed 42, saved in 30 batches of 100.
- Window: StopTime 0.3 s, discard 0 to 0.1 s, keep 0.1-0.3 s (10 periods). Every 5th sample kept (5e-5 s, 400 per period).
- Phasors referenced to the PoC fundamental of phase R (rotate harmonic h by -h*theta1).
- Model inputs: Re/Im of PoC Vh (phase R), 1/RL, L_up. Outputs: Re/Im of Ih (phase R). Y and B by symmetry.
- Models: LR, MLP 1x32 tanh (paper), MLP 2x64 tanh (chosen by 5-fold CV), decision tree, random forest (200 trees). lbfgs solver for MLPs. 80/20 train/test split, seed 42. Inputs and outputs standardised.
- Model selection: 5-fold CV on the 2400 training scenarios only (2-cross_validate.py); the 600 test scenarios are used once, for final metrics.
- Run order: 1-build_dataset, 2-cross_validate, 3-train_models, 4-evaluate, 5-make_plots, 6-make_current_table (7-ood_test optional).

## Validation and timings
- Settling: per-cycle RMS of i_r flat from 0.04 s even at RL = 720 ohm, L_up = 800 uH.
- Trial data: first and last cycle identical; phase Y = R rotated by -120h within 0.6 deg.
- First interactive run 3.7 s (with compile); scripted run about 0.36 s per scenario, full 3000 in about 18 min.
- MLP solver: on the first 400 runs, lbfgs gave time-domain RRMSE about 10 % vs 18 % for adam.

## Lessons learned
- R2025b: open Specialized Power Systems with sps_lib; ignore the deprecation banner.
- Series RLC Branch defaults to RLC: set Branch type explicitly, or a series capacitor blocks the current.
- One Ground block only; every measurement reference branches off the same neutral net.
- Workspace variables vanish when MATLAB closes, hence the PreLoadFcn defaults.

## Results (3000 scenarios, 600 test, first full run)
- MLP: time-domain RRMSE mean 7.2 %, median 3.3 %; MAPE h>1 13.7 %; phase MAE h>1 8.9 deg.
- RF: RRMSE 22.4 %; DT: 37.4 %; LR: 24.6 %. Ranking NN < RF < DT matches the paper (3 / 10 / 15 %).
- MLP RRMSE by load: <1 kW 35.9 %, 1-2 kW 14.9 %, 2-4 kW 5.7 %, >4 kW 2.5 %. Error sits in the light-load (pulsed current) region.
- Truncation floor (9 orders vs full simulated waveform): 4.2 % RRMSE.
- Paper uses one fixed 1.5 kW load; here load varies 0.43-8.5 kW, which explains most of the gap for RF and DT.

## Cross-validation (5 folds on the 2400 training scenarios)
- RRMSE mean +- std: LR 24.0 +- 0.9 %, MLP 1x32 6.3 +- 0.2 %, MLP 1x64 4.6 +- 0.3 %, MLP 2x64 2.5 +- 0.1 %, MLP 2x128 3.1 +- 0.2 %, DT 38.1 +- 0.9 %, RF 22.9 +- 0.5 %.
- 2x64 is best; 2x128 is worse, consistent with overfitting at this dataset size.
- Also tried once on a validation split: extra trees 20.7 %, gradient boosting 12.3 %, average of 3 MLPs 3.0 % (no gain).

## Tuned model on the test set (MLP 2x64)
- RRMSE 2.5 % mean (1.0 % median), MAPE h>1 4.6 %, phase MAE h>1 3.1 deg, MAPE I1 1.3 %, RRMSE vs full simulated waveform 5.4 %.
- By load: <1 kW 13 %, 1-2 kW 5.3 %, 2-4 kW 1.8 %, >4 kW 0.8 % (paper 1x32 was 36 / 15 / 5.7 / 2.5 %).
- lbfgs prints "TOTAL NO. OF F,G EVALUATIONS EXCEEDS LIMIT": training stops at sklearn's max_fun budget (15000 evaluations). Harmless; results above are with that budget.
