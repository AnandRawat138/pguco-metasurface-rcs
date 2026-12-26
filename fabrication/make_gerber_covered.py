"""Gerber files for the covered (flight) version of the board: the layout re-designed under the protective cover
(durability/optimize_layout.py), same ring/disc ratios kappa2, kappa3 as the optimized design, FR4 2.8 mm.
Writes metasurface_covered/ and metasurface_covered_gerbers.zip next to this script, then re-reads the copper file
and checks every ring and disc against the design radii.
Usage: python make_gerber_covered.py [FR4_MM]   (default 2.8)"""
import sys, csv, json, re, zipfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from make_gerber import copper_top, plane, outline, P, N  # noqa: E402
from common import XOPT  # noqa: E402  (data/mom is on the path through make_gerber)

hmm = float(sys.argv[1]) if len(sys.argv) > 1 else 2.8
row = json.load(open(HERE.parent / "durability" / "optimize_layout.json"))["rows"][f"h{hmm:.2f}"]
R1 = np.array(row["R1_mm"]); k2, k3 = float(XOPT[4]), float(XOPT[5])
name = "covered"
d = HERE / f"metasurface_{name}"; d.mkdir(exist_ok=True)
gtl = copper_top(R1, k2, k3)
(d / f"{name}-F_Cu.gtl").write_text("\n".join(gtl) + "\n")
(d / f"{name}-B_Cu.gbl").write_text("\n".join(plane("Copper,L2,Bot")) + "\n")
(d / f"{name}-Edge_Cuts.gm1").write_text("\n".join(outline()) + "\n")
with open(d / f"{name}_cells.csv", "w", newline="") as fh:
    wr = csv.writer(fh); wr.writerow(["ix", "iy", "x_mm", "y_mm", "R1_outer_mm", "ring_inner_mm", "disc_mm", "ring_width_mm"])
    for ix in range(N):
        for iy in range(N):
            r = float(R1[ix, iy]); wr.writerow([ix, iy, (ix + .5) * P, (iy + .5) * P, round(r, 4), round(k2 * r, 4), round(k3 * r, 4), round(r * (1 - k2), 4)])
json.dump({"kappa2": k2, "kappa3": k3, "fr4_mm": hmm, "f_s_GHz": row["f_s_GHz"],
           "stack_from_air": ["PU rain-erosion coat 0.25 mm", "quartz/cyanate-ester 0.5 mm", "epoxy film adhesive 0.1 mm",
                              "copper pattern (this .gtl)", f"FR4 high-Tg {hmm} mm", "copper ground (.gbl)"]},
          open(d / "params.json", "w"), indent=1)

# round trip: ring outer radius = arc radius + width/2, disc radius = flash diameter/2
ap = {int(m.group(1)): float(m.group(2)) for m in re.finditer(r"%ADD(\d+)C,([\d.]+)\*%", "\n".join(gtl))}
cur, rings, discs = None, [], []
for ln in gtl:
    m = re.match(r"D(\d+)\*$", ln)
    if m and int(m.group(1)) >= 10:
        cur = ap[int(m.group(1))]; continue
    m = re.match(r"X(-?\d+)Y(-?\d+)I(-?\d+)J0D01\*", ln)
    if m:
        rings.append(-int(m.group(3)) / 1e6 + cur / 2)
    elif re.match(r"X(-?\d+)Y(-?\d+)D03\*", ln):
        discs.append(cur / 2)
err_r = np.max(np.abs(np.array(rings) - R1.ravel())); err_d = np.max(np.abs(np.array(discs) - k3 * R1.ravel()))
w_min = float((R1 * (1 - k2)).min()); g_min = float((R1 * (k2 - k3)).min())
print(f"{len(rings)} rings, {len(discs)} discs; max error ring {err_r * 1e3:.2f} um, disc {err_d * 1e3:.2f} um; "
      f"narrowest ring {w_min:.3f} mm, smallest ring-disc gap {g_min:.3f} mm")
assert len(rings) == len(discs) == N * N and err_r < 1e-3 and err_d < 1e-3
with zipfile.ZipFile(HERE / f"metasurface_{name}_gerbers.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(d.iterdir()):
        z.write(f, f"metasurface_{name}/{f.name}")
print("written", HERE / f"metasurface_{name}_gerbers.zip")
