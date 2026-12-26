# Flight durability, protective cover and the RCS cost of the cover

Question: will the 300 x 300 mm ring/disc board survive on an aircraft surface (high-speed airflow, pressure,
vibration, heating, cold, rain)? If not, what GFRP/CFRP build-up makes it pass, and how much RCS reduction does
that build-up cost?

Short answer:
- **The bare board does not survive.** It deflects too much, its copper yields and fatigues, it has no rain
  protection, and standard FR4 is too hot at Mach 2.
- **A quartz/cyanate-ester cover over the pattern plus a CFRP/Nomex sandwich behind the ground plane passes every
  check below.**
- **The cover shifts the cells' resonances, so the paper's layout fails under it.** The worst-case reduction drops
  from 9.2 dB to 3.3 dB at 12 GHz.
- **I re-laid out the board with the paper's own layout rule, using the covered cell model and 2.8 mm FR4.**
  This recovers the worst case: 8.9 dB at normal incidence and at least 7.8 dB at 30 deg TE/TM and for
  eps_r 4.2-4.6. Gerbers are in `fabrication/metasurface_covered_gerbers.zip`.

## Airliner conditions (the intended use) — `PROFILE=transport FR4_MM=2.8 python structural.py`
These cases are for a commercial transport aircraft (CS-25 / FAR 25 type):

| Case | Value |
|---|---|
| Dive speed | VD 390 KEAS below the VD/MD crossover: q = 24.7 kPa; MD 0.89 and cruise M0.85 at 11 km (12.5 and 11.4 kPa) |
| Limit pressure | 1.0 x q = 24.7 kPa, both signs. The panel is an external fairing, so cabin pressure does not act on it; vent its cavity |
| Loads | +2.5 g manoeuvre on the panel's mass; ultimate factor 1.5; strength knockdown 0.8 |
| Noise | 150 dB, flat 20-2000 Hz (fuselage near the engine plane) |
| Temperature | -55 C cold soak to +85 C hot-day ground soak (recovery temperature at cruise is about -29 C) |
| Flutter | none: the panel is subsonic, so panel flutter does not apply |
| Same as before | 1 mm deflection limit, 300 mm edge-supported panel, skin strain 3000/4500 microstrain |

Results (`structural_transport_fr4_2.8mm.json`):
- **Bare board still fails.** It deflects 4.0 mm at limit pressure (allowed 1.0 mm), the copper ground yields
  (172 MPa vs 150 MPa), and there is no rain or erosion protection. Bonded straight to an aluminium or CFRP
  fuselage skin, the copper yields and fatigues under the skin's strain each flight, and the glue line overloads
  at the board edge.
- **Lightest build-up that passes:** the same front stack (0.25 mm PU coat, 0.5 mm quartz/cyanate ester, 177 C
  adhesive, pattern, 2.8 mm FR4, ground), with a **10 mm Nomex core and 0.25 mm CFRP faces** behind it. It is
  about 14.5 mm thick and 8.5 kg/m^2, which is 0.77 kg per 300 mm panel.
  - Smallest margins: deflection 0.93 mm (MS +0.08); CFRP face wrinkling MS +0.62; core shear MS +0.81; copper
    shakedown MS +1.10.
  - First mode 348 Hz.
  - The free panel bows 3.8 mm at -55 C. Fastening the edges flattens it, but check the fit-up.
- **Thermal:** standard FR4 (Tg 135 C) just passes at 85 C (MS +0.02). High-Tg FR4 is still recommended, for
  margin. The adhesive must be the 177 C-cure type: a 120 C-cure film fails at 85 C.
- **RCS is unchanged.** The front stack and the board are the same, so the cover loss, the re-design, its
  8.9 dB worst case and the Gerbers in sections 4-5 all apply as written. The core thickness does not affect
  the RF: it sits behind the ground plane.
- **Still to check by test:** copper fatigue over an airliner's life of 60,000-90,000 flight cycles. The
  analysis gives elastic shakedown with a 140 MPa stress range per cycle. Also lightning (fuselage zones 2/3),
  hail, and rain erosion.

The rest of this file is the first, harsher run: a supersonic combat-aircraft envelope.

All of this is **analysis**: closed-form and semi-analytic structural methods with typical datasheet properties,
and the periodic MoM of `data/mom` extended to cover layers. It is a sizing study, not a qualification. See
"Limits" at the end.

## 1. Load cases (`structural.py`)
| Case | Value |
|---|---|
| Flight envelope | M0.9 at sea level on a hot day (ISA+25), M1.0 at sea level, M1.2 at 5 km, M1.6 and M2.0 at 11 km |
| Limit pressure | 1.0 x q_max = 70.9 kPa (M1.0 at sea level), both suction and overpressure, plus the panel's own mass at 9 g |
| Ultimate | 1.5 x limit; non-metal strengths x 0.8 (hot/wet and scatter) |
| Deflection | at most 1.0 mm at limit pressure (span/300, aerodynamic smoothness) |
| Panel flutter | piston theory, lambda_cr = 343 (2-D simply supported panel, the lowest value), 15 % speed margin |
| Acoustic fatigue | 160 dB overall, flat 20-2000 Hz, 2 % damping, Miles' equation, 3-sigma against the 10^8-cycle endurance |
| Thermal | -55 C cold soak to +97.8 C (recovery temperature at M2.0 / 11 km; 85 C ground soak); stress-free at the 177 C bond cure |
| Skin strain (bonded case) | 3000 microstrain limit, 4500 ultimate |
| Support | 300 x 300 mm panel, simply supported edges (conservative for fastened edges) |

The solvers are checked against classical results. For a square simply supported plate, the Navier deflection
and moment coefficients are 0.00406 and 0.0490, the same as Timoshenko's tables. At small load, the von Karman
large-deflection solution agrees with the linear solution to 0.2 %.

## 2. The bare board fails
| Mounting | Failing checks (margin of safety MS < 0) |
|---|---|
| Edge-supported 300 mm panel | deflection 5.9 mm at limit pressure (von Karman, 2 times the board thickness; allowed 1.0 mm); copper ground yields at limit pressure (319 MPa vs 150 MPa); copper ground acoustic fatigue (92 MPa vs 60 MPa) |
| Bonded to 1.6 mm aluminium skin | copper yields at limit skin strain (779 MPa vs 150 MPa); copper fatigue at +/-1500 microstrain per flight; adhesive edge shear 131 MPa vs 24 MPa |
| Bonded to 2 mm CFRP skin | same failures; the thermal mismatch is larger (FR4 14 ppm/K vs CFRP 2.5 ppm/K) |
| Any mounting | standard FR4 (Tg 135 C, about 87 C maximum operating temperature when wet) is below the 97.8 C Mach-2 surface temperature; bare copper with no protection erodes in rain and corrodes |

Panel flutter passes even for the bare board (lambda 91 vs 343): the 300 mm panel is short.

The board must not carry airframe strain, whatever cover is used. Copper cannot follow 3000 microstrain without
yielding, and repeated yielding cracks the 0.12 mm rings. **The board therefore goes on a separate panel**,
fastened through slotted holes or elastomeric isolators so that the airframe's strain does not reach it.

## 3. Build-up that passes (`structural.py`, `structural_fr4_2.8mm.json`)
From the air side inward:

| Layer | Material | Thickness |
|---|---|---|
| Rain-erosion coat | polyurethane | 0.25 mm |
| Cover | quartz fabric / cyanate ester (GFRP family; eps_r 3.3, tan d 0.005) | 0.50 mm |
| Bond | epoxy film adhesive, **177 C cure** | 0.10 mm |
| Pattern | copper rings and discs (new Gerber) | 35 um |
| Substrate | **high-Tg FR4** (Tg about 180 C), eps_r 4.4 | **2.8 mm** |
| Ground | copper | 35 um |
| Bond | epoxy film adhesive | 0.10 mm |
| Sandwich face | CFRP woven, quasi-isotropic | 0.25 mm |
| Core | Nomex honeycomb 48 kg/m^3, 3.2 mm cell | 25 mm |
| Sandwich face | CFRP woven, quasi-isotropic | 0.25 mm |

Total about 29.6 mm thick and 9.2 kg/m^2, which is 0.83 kg for the 300 x 300 mm panel. The 2.8 mm FR4 alone is
5.2 kg/m^2 of that.

Smallest margins (all > 0): deflection 0.94 mm vs 1.0 (MS +0.07); core shear at the edge MS +0.41; CFRP face
wrinkling MS +0.47; copper shakedown over the thermal and pressure cycle MS +0.95 (first-cycle yield allowed,
then elastic); core shear acoustic fatigue MS +1.85. First mode 560 Hz, flutter lambda below 1 (vs 343),
cold-soak bow of the free panel 1.7 mm.

Where each material goes, and why:
- **CFRP only behind the ground plane.** CFRP conducts. A 0.5 mm CFRP cover on top cuts the reduction to
  0.08 dB at every frequency: the board becomes a metal plate (`cover_rcs.json`, `cfrp_0.5_on_top`). Behind the
  ground plane, the radar cannot see it.
- **GFRP/quartz on top.** E-glass/epoxy also passes structurally. Quartz/cyanate ester was chosen for its lower
  eps_r and loss and its higher Tg (about 230 C).
- E-glass backing faces work too (25 mm core, 0.5 mm faces, 10.4 kg/m^2).
- The deflection limit sizes the core. A panel with a support at mid-span would need much less.

## 4. What the cover does to the RCS reduction (`cover_rcs.py`, `cover_rcs.json`)
I extended the periodic MoM (`pmom_ml.py`) to dielectric layers above the pattern. It is checked against
`data/mom/pmom.py`, an air cover, a lossless stack (|Gamma| = 1) and an independent ABCD calculation in
`check_ml.py`; all agree to 1e-6 or better. The board reduction is the paper's PO model: the mean of the 900
locally periodic cell coefficients (seed-1 layout), with all cells on the 64-pixel super-cell mesh. The reference
is the bare metal skin.

Worst reduction over 7-12 GHz, normal incidence:

| Cover | Optimized design | Baseline design |
|---|---|---|
| none | 9.17 dB | 7.37 dB |
| quartz 0.25 mm + 0.15 mm PU | 4.46 | 2.67 |
| quartz 0.5 mm + 0.25 mm PU | 3.28 | 2.04 |
| E-glass 0.5 mm + 0.25 mm PU | 2.42 | 1.60 |
| E-glass 1.0 mm + 0.25 mm PU | 1.60 | 1.17 |
| CFRP 0.5 mm on top | 0.08 | 0.08 |

The cover loads the cells and pulls the response down in frequency, so the 11-12 GHz end collapses.

These numbers use the 64-pixel MoM, so the uncovered optimized design gives 9.17 dB here instead of the paper's
11.4 dB from openEMS. Compare the rows with each other, not with the paper.

## 5. Re-design under the cover (`retune_table.py`, `optimize_layout.py`, `verify_covered.py`)
Scaling every radius by one factor does not fix the cover loss: the best result is 6.0 dB at 2.6 mm FR4. The
paper's layout rule (Eq. 11) does fix it. Each of the 4 sub-lattices gets the radius whose phase at its
frequency f_s matches the cell's random target phase, here using the **covered** cell's phase curve. kappa2 and
kappa3 stay as optimized, and R1 stays within 1.5-4.5 mm. I searched f_s exhaustively for each FR4 thickness:

| FR4 | f_s (GHz) | Worst over 7-12 GHz | Mean |
|---|---|---|---|
| 2.4 mm | 7.0, 7.5, 8.5, 11.5 | 8.05 dB | 9.6 dB |
| 2.5 mm | 7.0, 7.5, 9.5, 11.0 | 8.88 | 10.7 |
| 2.6 mm | 7.0, 7.5, 9.5, 11.5 | 8.93 | 12.2 |
| 2.7 mm | 7.0, 7.5, 11.0, 11.5 | 8.92 | 13.7 |
| **2.8 mm** | **7.0, 10.0, 11.0, 11.5** | **8.88** | **17.1** |

I then solved the 2.8 mm design directly with the MoM, without the lookup table (`verify_h2.80.json`):

| Case | Worst over 7-12 GHz |
|---|---|
| normal incidence, 0.25 GHz steps | 8.88 dB (at 12 GHz; 32 dB peak at 10.25 GHz) |
| 30 deg TE | 7.83 dB |
| 30 deg TM | 7.96 dB |
| eps_r 4.2 | 8.51 dB |
| eps_r 4.6 | 7.92 dB |

The uncovered paper design, with the same MoM and the same cases (`verify_bare.json`):

| Case | Uncovered paper design | Covered re-design |
|---|---|---|
| normal, 0.25 GHz steps | 9.14 dB | 8.88 dB |
| 30 deg TE | 7.72 | 7.83 |
| 30 deg TM | 9.02 | 7.96 |
| eps_r 4.2 | 9.25 | 8.51 |
| eps_r 4.6 | 9.02 | 7.92 |
| **worst of all cases** | **7.72 dB** | **7.83 dB** |

**Net RCS cost of making the board flight-worthy:** about 0.3 dB in the worst case at normal incidence
(9.17 to 8.88 dB, same MoM). From 8 to 11 GHz, the covered design reduces more than the paper's uncovered
design (14-28 dB vs 9-15 dB). It reduces less at the band edges: 7-7.5 GHz and 11.5-12 GHz.

## 6. Files
| File | What it is |
|---|---|
| `pmom_ml.py`, `check_ml.py` → `check_ml.json` | cover-layer MoM and its 4 checks |
| `cover_rcs.py` → `cover_rcs.json` | reduction with six covers, both designs |
| `retune_table.py` → `retune_table_h*.npz`, `retune_scan.json` | covered cell tables (667 masks x 11 frequencies per FR4 thickness), radius-scale scan |
| `optimize_layout.py` → `optimize_layout.json` | Eq. 11 layout under the cover, for each FR4 thickness; holds the 30 x 30 radii |
| `verify_covered.py` → `verify_h2.80.json`, `verify_bare.json` | direct MoM checks of the covered design and of the uncovered paper design |
| `structural.py` → `structural.json` (3.0 mm FR4), `structural_fr4_2.8mm.json` (`FR4_MM=2.8`) | all structural and thermal checks and the sizing table |
| `../fabrication/make_gerber_covered.py` → `../fabrication/metasurface_covered_gerbers.zip` | Gerbers of the covered design, round-trip checked |

## Limits (read before building or flying)
- **Material values are typical, not certified.** Replace them with the supplier's datasheet and coupon data,
  especially FR4 and copper-foil yield and fatigue, and the cover's eps_r and tan d at X band.
- **The structure is checked by analysis only.** It still needs a panel pressure test, thermal cycling
  (-55/+100 C), acoustic or random vibration, rain erosion (whirling arm, for example 223 m/s in 25 mm/h rain),
  and hail and lightning checks. Lightning is open: the dielectric cover over copper needs a lightning-protection
  design that keeps metal off the radar face.
- **Not analysed:** edges, fasteners and the edge close-out; bird strike; local hot spots near engine exhausts.
  Panel flutter uses piston theory, which is approximate below about M1.6.
- **RF:** the reduction is the PO / locally periodic model with MoM cells. The coupling between neighbouring
  cells under the cover and the finite-board edges are not included, the same limitation as the paper's model.
  The 30 x 30 super-cell run in `data/mom` covers coupling for the uncovered board only.
- **The covered board needs its own measurement.** Order it from the new Gerber, laminate it with the cover, and
  measure it against a bare copper plate of the same size.
