# Fabrication files: 30 x 30 ring-and-disc metasurface

These Gerber files encode the cell radii **exactly as simulated** (seed-1 random-phase layout, from the public cell database). A round-trip check confirms this: all 900 rings and discs re-read from each copper file match the cell tables to within 0.05 um. The files were also rendered with an independent Gerber viewer (pygerber 2.4.3) to check that they parse.

| Zip | Board |
|---|---|
| `metasurface_optimized_gerbers.zip` | Optimized design (the one in the paper) |
| `metasurface_baseline_gerbers.zip` | Baseline (Song et al. 2016 parameters), for a fair comparison |
| `reference_plate_gerbers.zip` | Equal-size copper plate: the 0 dB reference for the measurement |

Each zip holds the top copper (`.gtl`, the pattern), the bottom copper (`.gbl`, a solid ground; the plate has none) and the board outline (`.gm1`). There are no drill holes, so there is no drill file; tell the fab "no drilling".

## What to order (tell the fab)
- 2 layers, **300 x 300 mm**, quantity 1 of each (or 2 for spares).
- **FR4, 3.0 mm thick.** The simulations assume eps_r 4.4 and tan d 0.02; the design was checked for eps_r 4.2-4.6. Ask for the laminate datasheet. 3.0 mm is not standard everywhere. A **3.2 mm** board would shift the response, and that thickness was **not simulated**.
- 1 oz (35 um) copper.
- **No solder mask on either side, no silkscreen.** A mask layer changes the reflection phase and was not in the model.
- Finish: bare copper with OSP, or ENIG. Avoid HASL, which leaves uneven solder on the thin rings.
- **Minimum track and space: the narrowest ring is 0.12 mm wide and the smallest ring-to-disc gap is 0.18 mm.** Choose a process rated for 0.1 mm (4 mil) track and space or finer. Many low-cost 2-layer processes stop at 0.127 mm (5 mil), which is not enough, so check this first.
- Etching tolerance up to about +/-0.05 mm is covered by the paper's tolerance study.

## How the boards validate the paper
Measure the specular reflection of each board against the copper plate, using the same setup:
- two horns covering 7-12 GHz;
- a VNA;
- a small bistatic angle at normal incidence (and 10-30 deg specular, if possible);
- time gating to remove room reflections.

Reduction (dB) = 10 log10(|S21_plate|^2 / |S21_board|^2).

What the PO model predicts at normal incidence, eps_r 4.4:
- optimized design: at least 11.4 dB from 7 to 12 GHz;
- baseline: about 7.2 dB at 12 GHz.

A measurement is the only check here that includes everything: finite size, edges, coupling, real laminate and etching. It would also settle the unexplained 12 GHz gap.

Files: `*_cells.csv` gives position and radii for every cell. `make_gerber.py` regenerates everything from the repository. The `preview_*.png` files are renders of the top copper.

## Flight (covered) version
`metasurface_covered_gerbers.zip` is the layout re-designed to work under a protective cover. It is made by
`make_gerber_covered.py`, and `durability/README.md` explains the design. Order it the same way, except:
- **High-Tg FR4 (Tg about 180 C), 2.8 mm**, not 3.0 mm;
- same copper, finish and 0.1 mm track and space (narrowest ring 0.124 mm, smallest gap 0.293 mm).
After etching, laminate on the pattern side: 0.1 mm epoxy film adhesive (177 C cure), 0.5 mm quartz/cyanate
ester and a 0.25 mm polyurethane rain-erosion coat. Bond the ground side to a CFRP/Nomex sandwich (0.25 mm
CFRP faces; a 10 mm core for an airliner, 25 mm for the supersonic case). Do not put CFRP or any other conductive layer on the pattern side.
