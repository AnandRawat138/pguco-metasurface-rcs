# Periodic method of moments and revision analyses (JMMCT manuscript)

Run each script from this folder: `cd data/mom`, then `python3 <script>`.

| Item | Purpose |
|---|---|
| `pmom.py` | Periodic spectral-domain MoM (Galerkin, rooftop basis, FFT-accelerated) for zero-thickness PEC patterns on a grounded slab or free-standing, at any incidence, TE/TM. |
| `verify_analytic.py` → `verify_analytic.json` | Checks against Marcuvitz strip-grating formulas, power balance, a full-metal cell, and symmetry. |
| `t1.py`, `t2.py` | First strip-grating checks. |
| `conv.py` → `conv_N96/128/192.json`, `conv_report.py` | MoM mesh convergence. |
| `oblique_db.py` → `oblique_db_w*.jsonl` | Oblique TE/TM cell database, 10,176 solves. Rows from interrupted blocks are repeated with identical keys; readers keep the last one. |
| `compare_openems.py` → `compare_openems.json` | MoM against the openEMS database at normal incidence. |
| `worstcase_mom.py` → `worstcase_mom.json` | Worst case with the circuit ratio, the MoM ratio, and MoM cells throughout. |
| `supercell.py` → `supercell_*.json` | Neighbour-coupling test with M x M periodic windows of the layout. |
| `scatter_metrics.py` → `scatter_metrics.json` | Specular vs monostatic, the hemisphere peak lobe, and layout permutations. |
| `baseline_gap.py` → `baseline_gap.json` | The 12 GHz baseline gap: mesh, layouts, and frequency-scaling sensitivity. |
| `make_figs.py` | Figures of the manuscript; writes to `figures/`, which must exist. |
