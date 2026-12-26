"""RS-274X (Gerber X2) fabrication files for the 30 x 30 ring-and-disc metasurface (Song et al. 2016 geometry),
baseline and optimized parameters, seed-1 random-phase layout exactly as simulated (rc.ArrayModel.layout).
Units mm. Cell (ix, iy) centre at ((ix+0.5)*10, (iy+0.5)*10) mm; ix along x.
Ring: outer radius R1, inner radius kappa2*R1, drawn as a full circle stroked at the mean radius with a round
aperture of width R1*(1-kappa2). Disc: radius kappa3*R1, flashed."""
import sys, csv, json
from pathlib import Path
import numpy as np
# repository layout: fabrication/ sits next to data/mom/, which holds common.py
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data" / "mom"))
from common import models, X0, XOPT

P, N = 10.0, 30
W = P * N
def fmt(v):  # format 4.6, mm
    return f"{int(round(v * 1e6))}"

def header(func, polarity="Positive"):
    return [f"%TF.GenerationSoftware,metasurface-gerber,make_gerber.py,1.0*%", f"%TF.FileFunction,{func}*%",
            f"%TF.FilePolarity,{polarity}*%", "%FSLAX46Y46*%", "%MOMM*%", "%LPD*%"]

def copper_top(R1, k2, k3):
    L = header("Copper,L1,Top")
    ap = {}  # diameter (rounded to 1 um) -> D code
    def code(d):
        d = round(d, 4)
        if d not in ap:
            ap[d] = 10 + len(ap)
        return ap[d]
    body = ["G75*"]
    for ix in range(N):
        for iy in range(N):
            r = float(R1[ix, iy]); cx, cy = (ix + 0.5) * P, (iy + 0.5) * P
            w = r * (1 - k2); rm = r * (1 + k2) / 2
            body += [f"D{code(w)}*", f"X{fmt(cx + rm)}Y{fmt(cy)}D02*", "G02*", f"X{fmt(cx + rm)}Y{fmt(cy)}I{fmt(-rm)}J0D01*", "G01*"]
            body += [f"D{code(2 * k3 * r)}*", f"X{fmt(cx)}Y{fmt(cy)}D03*"]
    L += [f"%ADD{c}C,{d:.4f}*%" for d, c in ap.items()]
    return L + body + ["M02*"]

def plane(func):
    L = header(func)
    return L + ["G01*", "G36*", f"X0Y0D02*", f"X{fmt(W)}Y0D01*", f"X{fmt(W)}Y{fmt(W)}D01*", f"X0Y{fmt(W)}D01*", "X0Y0D01*", "G37*", "M02*"]

def outline():
    L = header("Profile,NP") + ["%ADD10C,0.100000*%", "D10*", "G01*"]
    return L + ["X0Y0D02*", f"X{fmt(W)}Y0D01*", f"X{fmt(W)}Y{fmt(W)}D01*", f"X0Y{fmt(W)}D01*", "X0Y0D01*", "M02*"]

if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    hf, lf, M = models(seed=1)
    for name, x in (("baseline", X0), ("optimized", XOPT)):
        d = out / f"metasurface_{name}"; d.mkdir(exist_ok=True)
        R1 = M.layout(x); k2, k3 = float(x[4]), float(x[5])
        (d / f"{name}-F_Cu.gtl").write_text("\n".join(copper_top(R1, k2, k3)) + "\n")
        (d / f"{name}-B_Cu.gbl").write_text("\n".join(plane("Copper,L2,Bot")) + "\n")
        (d / f"{name}-Edge_Cuts.gm1").write_text("\n".join(outline()) + "\n")
        with open(d / f"{name}_cells.csv", "w", newline="") as fh:
            wr = csv.writer(fh); wr.writerow(["ix", "iy", "x_mm", "y_mm", "R1_outer_mm", "ring_inner_mm", "disc_mm", "ring_width_mm"])
            for ix in range(N):
                for iy in range(N):
                    r = float(R1[ix, iy]); wr.writerow([ix, iy, (ix + .5) * P, (iy + .5) * P, round(r, 4), round(k2 * r, 4), round(k3 * r, 4), round(r * (1 - k2), 4)])
        json.dump({"kappa2": k2, "kappa3": k3, "x": [float(v) for v in x]}, open(d / "params.json", "w"), indent=1)
    # equal-size copper reference plate (measurement reference): copper on the top face only
    d = out / "reference_plate"; d.mkdir(exist_ok=True)
    (d / "plate-F_Cu.gtl").write_text("\n".join(plane("Copper,L1,Top")) + "\n")
    (d / "plate-Edge_Cuts.gm1").write_text("\n".join(outline()) + "\n")
    print("written", out)
