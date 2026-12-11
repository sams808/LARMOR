# 2D processing — transform, phase, contour, measure

> The processing common to **every** 2D dataset — MQMAS, HMQC, DQ-SQ, HETCOR — is
> here: the second Fourier transform and its **quadrature** modes, **hypercomplex
> phasing** done exactly, the contour display, and measuring/calibrating on the
> map. Experiment-specific analysis lives in the **MQMAS** and **HMQC &
> correlation** manuals.

---

## 1 · From `ser` to a spectrum

A 2D is a stack of FIDs acquired at incremented $t_1$. Making it a spectrum means
two transforms — one in $t_2$ (direct), one in $t_1$ (indirect) — plus a rule for
recovering **sign** in the indirect dimension, since a single amplitude-modulated
$t_1$ series cannot tell $+\nu_1$ from $-\nu_1$. LARMOR reads the acquisition mode
and recombines accordingly:

| $t_1$ quadrature mode | Recombination |
|---|---|
| **States** (Haberkorn–Ruben) | cosine + i·sine → phase-sensitive, pure absorption |
| **TPPI** | time-proportional phase incrementation → real FT, folded reference |
| **States-TPPI** | States with alternating sign to move axial peaks to the edge |
| **Echo–Antiecho** | gradient/phase-encoded P- and N-type coherence combined |
| **QF** | magnitude (no sign) — a last resort |

For States, States-TPPI and Echo–Antiecho the transform is **hypercomplex**:
both $t_1$ components are transformed along $t_2$ first, only their real parts are
kept, and the $t_1$ series is made complex from those. A single line then comes
out in pure absorption in both dimensions. Before version 0.17 the components were
combined before the $t_2$ transform, which gives phase-twisted lines (measured on
one synthetic line: the real part dipped to −23 % of its peak instead of staying
positive); Echo–Antiecho was reduced to its even rows and States-TPPI was treated
as States. A `ser` with an odd number of rows is refused for these modes: its last
increment is incomplete.

The mode is the dataset's own (`acqu2s` FnMODE) unless one is chosen in the
**Open FID** dialog; *undefined* and *QSEQ* are transformed as QF. Before
version 0.17 a raw 2D opened from the main window was always transformed as
States whatever FnMODE said (a States-TPPI line landed half the F1 spectral
width away), and the dialog replaced a mode missing from its list by States.
In TPPI the $t_1$ series is sampled at twice the rate, and the window
functions now use that dwell, $1/(2\,	ext{SW}_1)$ (before 0.17 $1/	ext{SW}_1$,
which doubled an F1 line broadening).

**First $t_1$ point.** A $t_1$ series sampled from $t_1 = 0$ has its first
point halved before the F1 transform (F1 first-point factor 0.5, TopSpin's
`proc2s` FCOR), in every mode. Without it every F2 column that holds signal
carries a constant ridge of half that point along the whole F1 axis: 8–9 % of
the peak on the shipped 11-increment ²⁷Al `ser` before 0.17, against 0.5 % in
TopSpin's `2rr`. From the core the factor is `FT2DParams.f1_fcor`.

Opening a raw `ser` gives a 2D preview so you can process it; the reader loads the
**hypercomplex quadrants** (`2rr`, `2ri`, `2ir`, `2ii`) when they exist, which is
what makes exact phasing possible (§3). Apodization, zero-fill and FT are applied
per dimension (see the **Processing reference**); the indirect dimension is
usually short and benefits most from a window and zero-fill.

**Axes of a raw `ser`.** Each dimension is scaled with its own transmitter
frequency (`acqus` SFO1 for F2, `acqu2s` SFO1 for F1) and placed with its
carrier offset against the processed reference (`procs` / `proc2s` SF), the
values TopSpin uses for its own axes. An MQMAS is often recorded with a scaled
F1 frequency (for example 17/12 × SFO1 in a ²⁷Al 3QMAS); that scaling is
followed. Before version 0.17 a raw `ser` had both axes centred on 0 ppm (no
carrier offset) and F1 scaled with the F2 frequency: on the shipped ²⁷Al 3QMAS
example F2 was 41.5 ppm off and the F1 axis 17/12 too wide. A processed `2rr`
was never affected. When `procs` or `proc2s` is missing the offset falls back
to O1/BF1 and the map's notes say the axis is not referenced.

TopSpin's shearing AU program `xfshear` moves the processed MQMAS/STMAS data in
F1 by its "F1 shift" and, when it rescales F1, adds the same shift to
`proc2s` SF; it records the run as `procs` TI = "shearing done" and the shift as
`proc2s` NOISF1. The raw `ser` is not moved, so when both marks are present and
`proc2s` SF matches `xfshear`'s formula with that shift, the shift is taken out
of SF for the raw F1 axis and the map's notes say so; in every other case
`proc2s` SF is used as written. Before version 0.17 it was always used as
written: on the shipped ²⁷Al 3QMAS example (`xfshear` F1 shift −10 ppm) the
raw F1 axis, and the lines after LARMOR's own shear, sat 10 ppm high — the
sheared map was 4.3 F1 points (9.6 ppm) off TopSpin's `2rr`, now 0.25 points
(0.5 ppm).

**Apply shear** shears about the F2 transmitter (carrier) position, the pivot
`xfshear` uses, which LARMOR records when it reads a `2rr` or transforms a
`ser`; a map that does not know it (a transposed map, a text import) is sheared
about 0 ppm. Each F2 column is moved along F1 circularly and exactly (a linear
phase on its Fourier transform along F1): signal that leaves one edge of the
F1 window comes back at the other, as in TopSpin. The factor and the pivot are
recorded on the map. Before version 0.17 the pivot was always 0 ppm, which put
the lines of the shipped example factor × carrier = 46 ppm away in F1 from
TopSpin's sheared map, and the shift was a linear interpolation with zeros
outside the window, which dropped 8–10 % of the signal and widened lines along
F1. A map sheared in a 0.16 project replays as it was saved (about 0 ppm).

---

## 2 · Contour display

- **contours**: positive / negative / **both** (negatives red); set the number of
  **levels** and the **floor ×σ** above the noise.
- **display mode**: `contour`, `density` (viridis heat-map), `filled`, or
  `contour + values` (levels labelled with %); pick a **colormap**.
- **projections**: F2 (top) and F1 (left) skyline/sum projections track the map;
  pull either to the workbench to treat it as a 1D.
- **cursor readout**: live F2 / F1 / z under the mouse.
- performance: the grid is decimated for drawing, so even a 128 × 2048 map pans
  and zooms smoothly.

---

## 3 · Phasing — exact, hypercomplex

**Phase 2D** → click **1 or 2** reference peaks → the rows through them (F2) and
columns (F1) are shown **full-width**, stacked, with a red pivot line → adjust
**p0 / p1** with the sliders and **−90 / +90 / 180°** buttons → **Apply to all
rows/cols**; **Re-pick** or **Reset** to start over.

$$S_\text{corr}(\nu) = S(\nu)\,e^{i(\phi_0+\phi_1(\nu-\nu_\text{pivot})/\text{SW})}$$

is applied independently in each dimension. **With the four quadrants present the
correction is exact** — LARMOR rotates `2rr`/`2ri`/`2ir`/`2ii` together, so a
mis-set 50° recovers to ~10⁻⁹. When only a real `2rr` is available it
reconstructs the dispersive part by a **Hilbert transform** (Kramers–Kronig),
which is exact for *re*-phasing already-absorptive data and good enough
interactively.

Every applied phase is recorded on the map (with the shear, calibrate and 2D
operations below) and replayed on the freshly loaded data when a project that
contains the map is reopened. **Reset** undoes the phases applied since the last
shear / transpose / reverse / symmetrize; a calibration survives it.

---

## 4 · Measure & calibrate

- **Measure** — drop two markers → Δ in **ppm and Hz** on each axis, shown in the
  cursor label.
- **Calibrate** — click a peak → enter its known F2 and F1 ppm → the axes shift
  rigidly to reference the map. As always, the raw data is not modified; the
  shift is recorded and replayed with the map's other operations when a
  project is reopened.

---

## 5 · 2D operations (`2D ops ▾`)

| Op | Does |
|---|---|
| **Transpose F1↔F2** | swap the two axes |
| **Reverse F1 / F2** | flip an axis (spectral reversal) |
| **Flip F2 / F1 axis** | change display direction only (data untouched) |
| **Symmetrize** | average the map with its transpose (square grids) |
| **Diagonal → fit** | extract the diagonal trace to a workbench |
| **Projection → fit / CSV** | send or save an F1/F2 projection |
| **Apply shear** | shear an unsheared MQMAS dataset about the F2 carrier (§1, MQMAS manual) |

Transpose, Reverse, Symmetrize and Apply shear are recorded on the map and
replayed when a project containing it is reopened; Flip is a view setting and
is saved as such. A project stores the map **by reference** (its source path)
plus this record, never the processed arrays.

---

## References

- D. J. States, R. A. Haberkorn, D. J. Ruben, "A two-dimensional nuclear Overhauser
  experiment with pure absorption phase in four quadrants", *J. Magn. Reson.*
  **48**, 286 (1982). *(States quadrature)*
- D. Marion, K. Wüthrich, "Application of phase-sensitive 2D NMR by time-
  proportional phase incrementation (TPPI)", *Biochem. Biophys. Res. Commun.*
  **113**, 967 (1983).
- A. G. Palmer III, J. Cavanagh, P. E. Wright, M. Rance, "Sensitivity improvement
  in proton-detected two-dimensional heteronuclear correlation NMR" (echo–
  antiecho), *J. Magn. Reson.* **93**, 151 (1991).
- R. R. Ernst, G. Bodenhausen, A. Wokaun, *Principles of NMR in One and Two
  Dimensions*, Oxford (1987). *(2D transforms, quadrature, phasing)*
- J. Keeler, *Understanding NMR Spectroscopy*, 2nd ed., Wiley (2010). *(a very
  readable account of 2D quadrature detection)*

*LARMOR — Sami Soudani, NOME Laboratory (McCloy group), Washington State University.*
