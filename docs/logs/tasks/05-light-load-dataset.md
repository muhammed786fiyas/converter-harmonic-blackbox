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
- 2026-12-17: committed step 1 (baff570).
- 2026-12-17: new `python/cross_evaluate.py` (standalone): scores the models of two datasets on both test sets, per load band, each model with its own inputs (v1-midterm [G, L_up], light_heavy [P_nom, L_up]); writes `results/tables/cross_eval.csv`. v1-midterm files fetched with `dvc get . <path> --rev v1-midterm -o ../v1_midterm/...` (outside the repo). Same-dataset rows reproduce `4-evaluate.py` exactly.
  - MLP_2x64 on the light_heavy test set (bands < 1, 1-2, 2-4, > 4 kW; n = 51, 144, 201, 204): trained on light_heavy 2.38 % [6.70, 3.41, 1.72, 1.24] vs trained on uniform 2.83 % [10.20, 4.24, 1.94, 0.88].
  - MLP_2x64 on the uniform test set (n = 38, 72, 168, 322): trained on light_heavy 2.17 % [9.79, 4.17, 1.64, 1.11] vs trained on uniform 2.48 % [12.49, 5.92, 1.84, 0.87].
  - MLP 1x32, same order: light_heavy test 7.01 vs 8.80 %; uniform test 6.03 vs 7.19 %.
  - The light_heavy model is better on both test sets overall and in every band below 4 kW (light-load error down about 20-35 %); above 4 kW it is slightly worse (about 1.1-1.2 vs 0.9 %). Even on the uniform test set (54 % of scenarios above 4 kW) it wins overall.
  - Band means differ between the two test sets for the same model (e.g. < 1 kW: 6.70 vs 9.79 %): few scenarios per band (38-51 below 1 kW) and different scenarios; hence the common test set.
- 2026-12-17: `2-cross_validate.py` now also records the RRMSE on each fold's training part (printed as `(train x %)`, MLflow `cv_train_rrmse_mean_pct` / `_std_pct`, two new columns in `cv_results.csv`), to check overfitting (e.g. MLP 128x128 vs 2x64). Validation numbers unchanged. Tested on a scratch copy.
- 2026-12-17: ran it (experiment `dosed-whop`, only cross_validate re-ran; validation numbers identical). CV RRMSE validation vs train: LR 28.58 vs 28.28; MLP_32 7.82 vs 7.05; MLP_64 5.51 vs 4.62; MLP_64x64 2.83 vs 1.65; MLP_128x128 3.35 vs 1.01; DT full depth (dNone_l1) 43.00 vs 0.00, DT dNone_l16 36.13 vs 32.13; RF n500_dNone_f0.5 26.19 vs 9.70 %.
  - 128x128 has the lowest training error but a higher validation error than 2x64 (gap 3.3x vs 1.7x): overfitting confirmed. 1x32 and 1x64 have small gaps but high errors (too small, underfitting); LR has no gap and a high error (underfitting). 2x64 is the best trade-off.
  - Full-depth DT memorises the training data (train 0 %); min_samples_leaf 16 shrinks the gap. RF trains to about 10 % but validates at 26 %.
- 2026-12-17: ran `cross_evaluate.py` on the user's machine (v1-midterm files in ../v1_midterm): same numbers as the test run; saved `results/tables/cross_eval.csv`.
- 2026-12-17: `cross_evaluate.py` also logs to MLflow, experiment `cross-evaluation`: parent run `cross-<a_name>-vs-<b_name>` (params: both datasets, model dirs, inputs, split) and one child run per model / training set / test set (e.g. `MLP_2x64-light_heavy-on-uniform`) with overall, median and per-band RRMSE and band counts; CSV as artifact. Tested with a scratch MLflow store (1 parent + 8 children).
- 2026-12-17: committed (92ae1eb).
- 2026-12-17: step 2 setup: `data.harmonics` = 6k +- 1 up to 49 (17 orders, 34 outputs, 36 inputs), everything else as step 1 (IEC limits, light_heavy 70/30, [P_nom, L_up]). Checked the Simulink model: each phase source is one vectorised Sine Wave block (Amplitude V_amp, Frequency W_h, Phase PH_*) plus a Sum of elements, so any number of orders works (the 9 values in the model file are only defaults, overridden by `run_scenario.m`). Only hard-coded order count in Python was the overlay plot legend ("true, 9 orders"), now `len(H)`.
- 2026-12-17: tagged step 1 `stage3-light-h25`. Step 2 run (experiment `truer-more`, h <= 49, 17 orders): simulation 18 min (0.35 s per scenario), 0 failed; PoC THDv mean 5.28 %, max 8.87 %; truncation floor 4.32 -> 1.86 %.
  - CV RRMSE (vs 17-order reconstruction): LR 28.66, MLP_32 12.91, MLP_64 11.09, MLP_64x64 6.52 (train 3.59), MLP_128x128 9.55 (train 2.06) %. ConvergenceWarnings: lbfgs hit max_iter 20000 in several folds of MLP_32, MLP_64, MLP_64x64 and in the final MLP_2x64 fit.
  - Test: MLP_2x64 RRMSE 5.01 %, RRMSE vs simulated waveform 5.56 % (step 1: 5.24 %), MAPE h>1 17.89 %, phase 11.64 deg; MLP 1x32 11.35 % (vs simulated 11.63 %).
  - Per order h <= 25, MLP_2x64 step 1 -> step 2: MAPE h1 1.08 -> 2.59, h5 1.78 -> 3.18, h7 2.21 -> 4.89, h13 4.35 -> 7.81, h25 8.90 -> 16.40 %; phase errors also about doubled. Higher orders MAPE 17-38 % (h29-h49).
  - So more harmonics did not pay off yet: the truncation floor dropped, but the model error on every order <= 25 roughly doubled, and the error vs the simulated waveform got slightly worse (5.24 -> 5.56 %). Likely causes: (1) MLPs not converged (max_iter 20000 reached; 34 outputs instead of 18); (2) data-limited: 36 inputs, 34 outputs, still 2400 training scenarios, and 128x128 overfits strongly (9.55 vs 2.06 %); (3) one network shares its capacity and its loss equally over 34 standardised outputs, so the small, hard high orders take half the effort. I1 getting worse (1.08 -> 2.59 %) points to (1) and (3) rather than to harder physics.
  - Not committed yet; diagnosis first.
- 2026-12-17: decided (with the user): all 17 current orders are needed for the reconstruction, so no model limited to h <= 25. Order: (1) make every MLP converge, (2) learning curve and more data if it helps, (3) with more data, re-check model size (e.g. 128x128).
- 2026-12-17: new `python/convergence_check.py` (standalone diagnostic): fits MLPs on 80 % of the training set and validates on 20 % (test set untouched), continuing in chunks (default 10 000 iterations, warm_start) up to a cap (default 200 000); stops early when lbfgs converges by itself; writes `results/tables/convergence_check.csv` and MLflow experiment `convergence-check` (val/train RRMSE against iterations). Tested in the workspace (n_iter_ counts per chunk, so an early chunk end means converged). Note: each chunk restarts the lbfgs curvature memory.
- 2026-12-17: convergence check on the step 2 data (36 inputs, 34 outputs): MLP_32 converged by itself at 18 535 iterations (val 11.68 %, train 11.47 %); MLP_64x64 at 16 914 (val 6.31 %, train 3.69 %; at 10 000 already 6.34 %). Iterations are not the problem: the validation error is flat after 10 000. 2x64 has a large train/val gap (data-limited, more data should help); 1x32 has no gap but a high error (too small: 32 hidden units for 34 outputs).
- 2026-12-17: committed step 2 + convergence check (84a6be8).
- 2026-12-17: new `python/learning_curve.py` (standalone diagnostic): fixed 20 % of the training set for validation (test set untouched), MLPs fitted on 25/50/75/100 % of the other 80 % (480/960/1440/1920), scalers per subset; writes `results/tables/learning_curve.csv` and MLflow experiment `learning-curve` (val/train RRMSE against fit size). Tested in the workspace.
- 2026-12-17: learning curve on the step 2 data (h <= 49), max_iter 50 000, fit sizes 480/960/1440/1920, val / train RRMSE: MLP_64x64 57.81/3.06, 16.68/4.12, 8.49/3.60, 6.38/3.85 %; MLP_128x128 33.18/0.35, 28.67/0.99, 19.01/2.22, 9.08/2.03 %. All fits converged below 50 000 (largest 20 627, so max_iter 20 000 is too tight at this size).
  - 2x64 validation still falls steeply (1440 -> 1920: 8.49 -> 6.38 %, about -25 % for +33 % data); its training error stays at about 3.6-3.9 %, which is roughly where 2x64 should level off with much more data.
  - 128x128 falls even faster (19.01 -> 9.08 %) and has a lower training error (about 2 %), so with enough data it should overtake 2x64.
  - Conclusion: more data will help; generate more scenarios and re-check model size (include 128x128 and a larger net in CV).
- 2026-12-17: plan agreed: (1) 9000 scenarios (n_per_level 3000), generated with `dvc repro build_dataset` (stops before CV); (2) learning curve on the 9000 with 64x64, 128x128, 256x256 (wider) and 64x64x64, 128x128x128 (deeper), fit sizes up to 80 % of the 7200 training scenarios; (3) choose by lowest validation error at the largest size, the slope (still falling = gains from more data) and the train/validation gap; (4) if the best curve is still steep, go to about 18 000 and repeat; (5) put the 2-3 best sizes in `cv.mlp_sizes`, run `dvc exp run`, compare with steps 1 and 2 on error vs simulated waveform, per-order h <= 25 and per load band.
- 2026-12-17: params: n_per_level 3000, mlp_max_iter 100 000, mlp_max_fun 200 000 (lbfgs stops by itself when converged, so a high cap only limits runaway fits; most fits so far needed <= 20 600 iterations).
- 2026-12-17: generated 9000 scenarios with `dvc repro build_dataset`: 90 batches, 33.5 min (0.20-0.34 s per scenario), 0 failed; phase symmetry max 0.43 % of I1; PoC THDv mean 5.25 %, max 9.41 %; I1 0.91-17.01 A. DVC then failed to cache `dataset.npz` with WinError 32 (file in use, briefly: no Python process held it; likely Windows Defender or the VS Code DVC extension, which runs `dvc dag` in the background); fixed with `dvc commit -f build_dataset`.
- 2026-12-17: learning curve on the 9000 scenarios (1440 fixed validation, fit 1440/2880/4320/5760, max_iter 100 000; all converged, max 24 138 iterations), val / train RRMSE %:
  - 64x64: 7.88/3.64, 4.72/3.40, 4.22/3.51, 3.90/3.41 (saturating, capacity-limited)
  - 128x128: 18.54/2.10, 5.19/1.95, 3.60/1.96, 3.00/1.97
  - 256x256: 19.33/0.68, 8.79/1.12, 4.33/1.23, 3.40/1.22 (still steep, -21 % in the last step, large gap: data-hungry)
  - 64x64x64: 9.36/3.01, 4.11/2.48, 3.18/2.41, 3.16/2.55 (flat in the last step, saturated)
  - 128x128x128: 17.28/0.66, 4.99/1.40, 3.04/1.36, 2.51/1.38 (best; still -17 % in the last step)
  - Depth beats width at this data size: 128x128x128 (about 42 k weights) beats 256x256 (about 84 k). The small nets (64x64, 64x64x64) are capacity-limited; the large ones are still data-limited. Fit times at 5760: 64x64 326 s, 128x128 403 s, 256x256 786 s, 64x64x64 438 s, 128x128x128 613 s.
  - Data: the best models still improve about 17 % per +33 % data, so more data would still help (rough power-law extrapolation for 128x128x128: about 2.2 % with the full 7200 training scenarios of the 9000 set, approaching its training error of about 1.4 % with about 18 000 scenarios).
- 2026-12-17: for the full run at 9000: `cv.mlp_sizes` [[32], [64, 64], [128, 128, 128], [256, 256]] (paper baseline, previous choice, learning-curve winner, steepest curve); `train.tuned_layers` pre-set to [128, 128, 128] (model name `MLP_3x128`), to be confirmed by CV (if CV picks another size, change it and only train/evaluate/plots/current_table re-run). Checked: train, CV and plot code handle the 3-layer name. Note: `cross_evaluate.py` defaults to `MLP,MLP_2x64`; pass `--models` for other comparisons.
- 2026-12-17: full pipeline at 9000 scenarios (experiment `unbid-lich`, h <= 49, light_heavy, [P_nom, L_up]); 7200 train / 1800 test.
  - CV RRMSE (val / train): LR 28.35/28.14; MLP_32 11.19/10.90; MLP_64x64 3.90/3.26; MLP_128x128x128 2.72/1.37 (best); MLP_256x256 3.47/1.27; best DT dNone_l16 35.17; best RF n500_dNone_f0.5 26.50 %. CV agrees with the learning curve (the pre-set tuned_layers [128, 128, 128] was right). No ConvergenceWarnings. CV times: MLP_32 661 s, 64x64 2077 s, 128x128x128 3171 s, 256x256 2995 s. Tree settings kept (DT d10_l8 35.55, RF n500_d20_f0.5 26.54, within one std of the best).
  - Test (1800): MLP_3x128 RRMSE 2.23 % (median 1.34), RRMSE vs simulated waveform 3.14 %, MAPE h>1 7.14 %, phase 5.09 deg, I1 MAPE 1.25 %; MLP 1x32 10.44 % (vs simulated 10.74 %); LR 27.45 %; DT 34.73 %; RF 25.92 %. Truncation floor 1.85 %.
  - By load band (< 1, 1-2, 2-4, > 4 kW): MLP_3x128 [6.74, 2.85, 1.46, 1.25] %; MLP 1x32 [30.39, 13.92, 7.70, 4.91] %.
  - Error vs simulated waveform: step 1 (h <= 25, 3000, 2x64) 5.24 %, step 2 (h <= 49, 3000, 2x64) 5.56 %, now 3.14 %: more harmonics pay off once there is enough data and capacity.
  - MAPE per order, step 1 / step 2 / now: h1 1.08/2.59/1.25, h5 1.78/3.18/1.53, h7 2.21/4.89/2.09, h11 2.70/6.14/2.45, h13 4.35/7.81/3.18, h17 7.00/9.31/3.78, h19 6.87/10.37/4.71, h23 8.72/18.07/5.52, h25 8.90/16.40/6.56 %; h29-h49 now 7.1-13.5 % (step 2: 17-38 %). Phase MAE better than step 1 on every order (e.g. h25 6.22 -> 4.65 deg). Only I1 MAPE is slightly worse than step 1 (1.08 -> 1.25 %).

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
- Commit the 9000-scenario run (tag suggestion `stage3-9000-h49`).
- Pipeline improvements: CV writes `cv_best.json` and train/plots/current_table use `auto` (CV winner trained automatically); split `train` into `train_baselines` (LR, 1x32, DT, RF) and `train_tuned`; `cv.families` to run only the families being tuned; screen sizes with the learning curve and CV only the finalists.
- Decide on about 18 000 scenarios (128x128x128 val 2.72 % vs train 1.37 %: still a gap).
- At the next pipeline run: `train.mlp_max_iter` 50 000 and `mlp_max_fun` 100 000 (removes the ConvergenceWarnings; most fits converge at 17-19k).
- Step 2: h <= 49 dataset (separate simulation, IEC limits); compare as in the plan.
- Step 3: learning curve on the final setup; step 4: scale up if worthwhile.

## Ideas / under consideration
- 2026-12-17: Kaggle/Colab GPU: no gain with sklearn (CPU only; Kaggle CPU slower than the local 16-thread machine; MATLAB cannot run there). Worth it only after porting the MLPs to PyTorch (`torch.optim.LBFGS`), if training at about 18 000 scenarios and large nets becomes the bottleneck.
