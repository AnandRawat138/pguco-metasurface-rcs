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

## Full-layout coupling run (30 x 30 as one periodic cell)
This run includes the coupling among all 900 cells. Edge diffraction of the finite board is not included, because the layout repeats periodically. It needs only Python with numpy and scipy:

    cd data/mom
    python supercell.py optimized 0 0 30 0 TE 7.0 64
    python supercell.py baseline  0 0 30 0 TE 7.0 64

Repeat with `11.0` in place of `7.0`.

Cost, measured on a 4-core machine:
- about 1.5 million unknowns;
- 0.47 s per operator application;
- the 8 x 8 runs needed 15,600-19,200 GMRES iterations at 7 GHz.

Expect several hours per run (an estimate, not a measured full run). Memory is about 8 GB with the default GMRES restart of 300. Set `PMOM_RESTART=150` to halve it, at the cost of more iterations.

The output `supercell_<design>_0_0_M30_th0_TE_n64.json` holds the PO prediction (mean of the cell coefficients) and the full-layout result. The same 0.156 mm pixels as the 4 x 4 to 8 x 8 runs are used.

### GPU version (NVIDIA)
`supercell_gpu.py` takes the same arguments and solves the same discrete system, but runs the operator and a restarted GMRES on the GPU through CuPy (`pip install cupy-cuda12x`). It writes one file per frequency (`..._f7.json`).

Checks run on the CPU code path:
- `python supercell_gpu.py check` matches `pmom.solve` to 3e-7;
- a 4 x 4 super-cell at 9 GHz reproduces the stored result (|Gamma00 - PO| 0.365 against 0.3647).

GPU memory is about unknowns x (restart + 1) x 16 bytes, about 2.5 GB for the 30 x 30 case with the default `PMOM_RESTART=100`.
