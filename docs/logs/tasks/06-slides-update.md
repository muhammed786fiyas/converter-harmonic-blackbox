# Task Log 6: Slides update
_Last updated: 2026-12-15_

## Scope
Changes to the MTP slides asked by the professor in the 14 Dec meeting.

## Completed

## Key decisions
- 2026-12-15: one comparison slide with the Zanoun paper at the start (result of the paper-comparison task); afterwards only our own results, no reference to the paper.

## Data notes & gotchas
- Current deck: `report/MTP_midterm_slides.pptx`.
- The deck still shows untuned trees (DT 37.4 %, RF 22.4 %) and MLP 1x32 7.2 %; current test numbers: DT 31.67 %, RF 22.22 %, MLP 1x32 7.19 %, MLP 2x64 2.48 %.

## Pending
- Opening comparison slide with the Zanoun paper: Stage 2 results, run 1 (paper inputs) and run 2 (no P, Q) vs the paper, with the differences (LC + R vs RC load, simulated vs measured) and the P/Q note. Numbers in 04-paper-comparison.md.
- Update the results slides with the tuned trees and the 5-fold CV table; remove "Tune the tree models" from Next steps.
- System block diagram: three-phase grid with several devices connected, one device replaced by our black-box model.
- Input-output model block diagram: inputs (voltage harmonics Re/Im, load, L_up), outputs (current harmonics Re/Im), parameters (architecture, weights, harmonic set). To be discussed first.

## Ideas / under consideration
