# TransferFolio

TransferFolio checks photographs of double-sided transfer cards in a two-hole positioning fixture. It preserves original pixels and acquisition masks.

Open sample T-8 or import equally scaled, same-grid photographs. In **Transfer datum ledger**, give the rectangle, the two unnumbered hole points and two fixed detector locations for each of the two material marks. The report records both actual holes and the measured red and blue marks and their distances to the datum center. In **Transfer mark review**, open an independent witness and choose the real saved datum. The ordinary report gives individual native points, unsigned radius differences and the measured hole fit. **Native datum row** reads the actual source light and RGB along one row.

The independent film tools save and recheck a fixed patch, inspect actual dark marks, read bands and color cells, or compare two native photographs. The workbench includes original views, archived evidence and verification.

## Dual-scene lenticular strip film

Open **Open dual-scene lightbox D-9** for the two side-by-side paintings. The **Transfer film ledger** operation takes both painting captures and a work card (cell origin, cell width/height, row/column count, the nine true grey camera codes for grades 0–8, and an optional teaching cell). It reads each original cell as a 0–8 ink grade, then plans a binary black/clear film where every cell exposes only a left half strip `U` and a right half strip `V`.

On the calibrated lightbox the grades a visitor reads are

- left scene: `L_i = 5·U_i + 2·V_i + 1·V_(i-1)`
- right scene: `R_i = 4·V_i + 3·U_i + 1·U_(i+1)`

with out-of-field neighbours, blank strips and the protective border all contributing zero. Each cell row is planned independently with an exact dynamic program; the saved Pareto front holds only jointly unimprovable films. The report gives the printable strip film, both visitor views, per-cell absolute grade errors summed per scene, a left-budget/right-scene trade table, four named films spanning the front, and a teaching note comparing the selected film with an alternative at one fine-brush cell. Downloads cover the pure black/white strip film (plus separate U and V planes), both rendered visitor views and a strip-position CSV.

After exposure, **Transfer film repeat** re-shoots the actual film with its acquisition mask. Give the first micro-strip position and the photographed black/clear grey codes; each micro strip is re-read as black or clear. Half-grey or unphotographed strips are reported with their exact original bounds for re-inspection. Both scenes are recomputed from the real strips, and the finding verifies when the two scene totals and the teaching-cell grade errors are each no worse than the saved order—even when the strip positions differ from the original plan.

T-8 is a procedural example. The old measurements do not prove physical face orientation. Run with `docker compose up -d` and open `http://127.0.0.1:8263`. The shared image viewer, intake and archives are reused. Transfer datum and film inspection are specific here.
