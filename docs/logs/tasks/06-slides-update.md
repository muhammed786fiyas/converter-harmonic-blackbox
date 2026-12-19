# Task Log 6: Slides update
_Last updated: 2026-12-19_

## Scope
Changes to the MTP slides and the report asked by the professor in the 14 Dec meeting, with the results of Stages 1-3.

## Completed
- 2026-12-19: new `python/make_report_figures.py` (standalone): reads `results/tables` (ccm_boundary, cross_eval, learning_curve) and writes `report/figures/` ccm_boundary.png, light_load_gain.png, learning_curve.png, system_diagram.png, io_diagram.png; copies the pipeline figures from `results/figures` (error_vs_order, rrmse_by_load, spectrum_samples, time_overlay_MLP_3x128, waveforms_light_heavy; the first four replace the mid-term versions, kept in git at `v1-midterm`). Same palette as `5-make_plots.py`.

## Key decisions
- 2026-12-15: one comparison slide with the Zanoun paper at the start (result of the paper-comparison task); afterwards only our own results, no reference to the paper.
- 2026-12-19: same style as the mid-term deck and report: slides with one figure or table and very little text (details in speaker notes); report in plain words for a layman.
- 2026-12-19: slides show only the final design (17 orders, 9000 scenarios, light/heavy sampling, MLP 3x128), no history; the report tells the path (9 -> 17 orders, 3000 -> 9000, convergence check, learning curve, depth vs width).
- 2026-12-19: main deck (22): title (same, plus a small line "Mid-term review - revised December 2026"), problem, system diagram, Zanoun comparison, test circuit, Simulink, I/O diagram, scenario generation, line currents, conduction boundary, more light-load data helps, pipeline, choosing the model size (learning curve), 5-fold CV, test results, error vs order, error vs load, spectra, waveform, current table, summary, next steps. Backup: B2 9 vs 17 orders and why more data, B3 Zanoun details (with/without P, Q; circuit differences), B4 train vs validation error.
- 2026-12-19 (review): system diagram redrawn as a three-phase circuit (R, Y, B conductors, Z_up per phase, every device tapping all three phases), as the professor asked; I/O diagram reduced to a plain block diagram (V_h in, P_nom and L_up from the top, I_h out), details moved to speaker notes.
- 2026-12-19 (review 2): system diagram shows the final aim: every device on the feeder replaced by its own black-box model (Model 1 motor drive, Model 2 EV charger, Model 3 PV inverter, Model 4 diode rectifier = this work). I/O diagram: input Re(V_h), Im(V_h) and output Re(I_h), Im(I_h) for h = 1, 5, 7, ..., 49; parameters P_nom, L_up from the top; fixed conditions from below (50 Hz, balanced supply, V1 = 338 V, fixed converter L_dc, C).
- 2026-12-19 (review 3): I/O diagram tidied: Re/Im of V_h and I_h in their own Input / Output blocks; harmonic orders and fixed conditions gathered in one note panel below the model, with no arrow into the model (they are not inputs).
- 2026-12-19: I/O diagram: input = PoC voltage harmonics V_h (17 orders, Re/Im, phase R); parameters (from the top, known from the grid) = load power P_nom and grid inductance L_up; black box = MLP 3x128 tanh, weights learned from 7200 simulations; output = current harmonics I_h (17 orders), Y and B by symmetry, i(t) by inverse DFT; fixed: 50 Hz, balanced supply, V1 = 338 V, this converter. P_nom and L_up are input columns in training but parameters in real use (only V_h comes from the network).
- 2026-12-19: new deck file `report/MTP_slides_dec2026.pptx` (mid-term deck kept); report updated in place in `main.tex` (mid-term version at tag `v1-midterm`).

## Data notes & gotchas
- Current deck: `report/MTP_midterm_slides.pptx`.
- The deck still shows untuned trees (DT 37.4 %, RF 22.4 %) and MLP 1x32 7.2 %; current test numbers: DT 31.67 %, RF 22.22 %, MLP 1x32 7.19 %, MLP 2x64 2.48 %.

## Pending
- Build the deck (step 2) and show rendered slides; then update the report (step 3).

## Ideas / under consideration
