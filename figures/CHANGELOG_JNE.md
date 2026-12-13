# Figure changes for the JNE print layout

All six figures are now drawn at the printed width, 150 mm (425.2 pt). Only layout and type changed. No CSV file was edited, and no plotted value changed.

## Global changes (`style.py`)

- Type sizes: tick labels 9 pt, axis labels 9.5 pt, panel titles 10 pt. Panel letters are 12 pt bold, in the form "(a)".
- Line widths: axes and ticks 0.8, individual traces 0.9, error bars 1.0, paired lines 0.8, reference lines 0.7.
- Indy sessions use three blue shades, from dark to light: Indy 1 `#0d2f5a`, Indy 2 `#1f5fa8`, Indy 3 `#76a5de`. Text labels use readable versions of these colours. Each pair of shades differs by at least ΔE 8 under the simulated colour-vision deficiencies (ΔE in OKLab ×100). The marker shapes, the colours for N and L, and the CAR (open) and ZCA (filled) markers are unchanged.
- `end_labels` now groups labels that would overlap and spreads each group about its centre, with leader lines. It also takes font size, weight, alignment and an optional background box as arguments.
- `session_legend_handles` was removed because no figure uses it any more.

## Per figure

**Figure 1(b).** The title now reads "Excess highest at 0.4 mm". The legend rows are 5.1 mm apart.

**Figure 2.**
- (a): T2 and T3 are moved to the bottom as a group labelled "Other task". The held-out sessions keep their order. From top to bottom the rows are T5, T10, T6, T7, T9, T8, T11, then T2 and T3.
- (b, c): the panels are stacked to the right of (a), and each title fits on one line: "Survives removal of tuning and read-out subspaces" and "Survives electrode effects and tuning similarity". The mean and confidence interval sit to the right of each category (offset 0.32) on a white halo.
- (c): the y label is "0.4 mm − far (Fisher z)". The repeated legend was removed, because the key is the same as in (b).

**Figure 3.**
- (a): the colour-bar label is "Residual r with example electrode". The neighbours of the example electrode are outlined.
- (c): T11 and T3 are labelled at both ends of their lines. The labels are bold, on a white box.

**Figure 4.**
- (a): the layout titles are 9 pt or larger.
- (b): the zero line is labelled "random". The title runs over two lines.
- (d): the title now reads "Fit-free noise component near zero at every N".

**Figure 5.**
- (a) spans both rows. Its y ticks run from 0 to 0.2 in steps of 0.05. The N and L labels sit 0.011 from their points (previously 0.022).
- (b, c): the legend is gone. All five sessions are labelled at the ends of their lines, in the session colours. The (b) label now uses a true subscript: "Coincidence index (log₁₀ observed/expected)".

**Figure 6.**
- The global key is placed so that it is not crowded.
- (a): the session bracket and its label sit closer to the axis. The title runs over two lines.
- (b): the "Time-shifted" label runs over two lines. The legend is placed clear of the Real markers.
- (c): a compact key ("Common average", "ZCA whitened") repeats the marker code. The "N" label sits beside the N data, at the common-average value.

## Axis limits and ticks changed

Each limit was widened only to make room for labels. No data point is hidden or clipped.

| Panel | Before | After | Reason |
|:--|:--|:--|:--|
| 3(c) x | −0.35 to 4.65 | −0.75 to 4.75 | room for the end labels at both ends |
| 4(b) x | −0.85 to 2.6 | −0.95 to 2.6 | room for the "random" label |
| 4(b) y | −52 to 64 | −52 to 70 | room for the labels above the top point |
| 5(a) y ticks | 0, 0.1, 0.2 | 0 to 0.2, steps of 0.05 | (a) is taller now; the limits (0 to 0.2) are unchanged |

## Changed lines that are not purely style or layout

None of these lines changes a plotted value. The data-mark comparison below shows this.

- `figure_2/panel_a/plot.py`: rows are split by the existing `other_task` column and joined again (`pd.concat`), so that T2 and T3 are drawn last. This changes the order of the displayed rows only.
- `figure_3/panel_a/plot.py`: a loop draws outlines round the neighbours of each example electrode. It reads `grid_x`, `grid_y` and the finite cells of the grid; it does not change them.
- `figure_3/panel_c/plot.py`: the labels read the first and last condition values of T11 and T3 through `end_labels`.
- `figure_5/panel_b/plot.py` and `figure_5/panel_c/plot.py`: line-end labels for all five sessions, read from the last value of each line.
- `figure_6/panel_c/plot.py`: the y position of the "N" label is read from the N common-average value (previously the ZCA value).
- `style.py`: the `end_labels` placement algorithm.

## Not done, and why

- **Figure 3(b), broken or log axis.** This was optional. A broken axis would hide the gap between the large and small values, and a log axis would change how differences are read. The linear scale is kept.
- **Figure 6(c), end caps on intervals.** Intervals narrower than the markers would still be hidden by the markers, even with caps. The caption should say that intervals narrower than the marker are hidden behind it.
- **Split of Figure 6 into a Figure 7.** This needs the author's decision. Figure 6 is kept as one figure at 124 mm.
- **Figure 1(b), a label on the zero line.** This was optional and was not added. It can be added if the caption does not define the zero line.
- **Figure heights.** Two figures grew by more than the suggested 10–15%: Figure 2 from 80 to 102 mm, and Figure 5 from 96 to 112 mm. The panels were stacked so that 9-pt text fits without overlaps.
- **Panel letters in the single-panel files.** The single-panel `plot.py` outputs in this repository have no letters. The letters appear only in the assembled figures.

## Checks

- `git diff --stat -- '*.csv'` returns nothing.
- **Data marks.** Every plotted mark (line vertices, marker positions, bar extents, image arrays) was extracted from the old and new figures and matched one to one within each panel.
  - All marks match: Fig 1 9/9, Fig 2 47/47, Fig 3 42/42, Fig 4 146/146, Fig 5 22/22, Fig 6 203/203.
  - Failure control: shifting one value per panel was caught in 469 of 469 cases.
- **Single-panel outputs.** Each single-panel output matches the assembled figure mark for mark. A shifted value was caught in 16 of 16 panels.
- **Values against CSVs.** 173 value checks run, 173 pass.
- **Layout.** All six figures and all 16 panels pass these tests:
  - every text is at least 9 pt;
  - no text lies outside the figure, overlaps other text or falls inside another axes;
  - text contrast is at least 4.5:1.
- **Fonts.** The PyMuPDF audit of the final PDFs:

| Figure | Page | Text spans | Min (pt) | Median (pt) | Max (pt) | Fonts | Result |
|:--|:--|--:|--:|--:|--:|:--|:--|
| Fig1 | 150.0 × 64.0 mm | 31 | 9.0 | 9.0 | 12.0 | Arial, Arial Bold (embedded TrueType) | PASS |
| Fig2 | 150.0 × 102.0 mm | 61 | 9.0 | 9.0 | 12.0 | Arial, Arial Bold, Arial Italic (embedded TrueType) | PASS |
| Fig3 | 150.0 × 117.0 mm | 48 | 9.0 | 9.0 | 12.0 | Arial, Arial Bold (embedded TrueType) | PASS |
| Fig4 | 150.0 × 112.0 mm | 53 | 9.0 | 9.0 | 12.0 | Arial, Arial Bold (embedded TrueType) | PASS |
| Fig5 | 150.0 × 112.0 mm | 55 | 9.0 | 9.0 | 12.0 | Arial, Arial Bold (embedded TrueType) | PASS |
| Fig6 | 150.0 × 124.0 mm | 75 | 9.0 | 9.0 | 12.0 | Arial, Arial Bold (embedded TrueType) | PASS |

No figure has text in subscript or superscript size. The audit was also run on the previous Figure 5, and it failed as it should: the page was the wrong width and one subscript was 5.95 pt.

## Caption wording to update

- Figure 1(b): the panel title no longer mentions T11. If the caption relies on the title for the T11 result, state it in the caption.
- Figure 2(a): T2 and T3 are now grouped at the bottom under "Other task", below the held-out sessions.
- Figure 3(b): the axis stays linear, so no caption change is needed for it.
- Figure 4(b): the zero line is labelled "random".
- Figure 5: line-end labels replace the legend. Indy 1–3 are shown in three shades of blue, dark to light, and Figure 6 uses the same shades.
- Figure 6(c): add "Intervals narrower than the marker are hidden behind it."
- All figures: the panel letters are now "(a)", "(b)" and so on.
