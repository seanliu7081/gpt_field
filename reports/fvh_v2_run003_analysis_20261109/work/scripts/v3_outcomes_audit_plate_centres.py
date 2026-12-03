"""Independent consistency check of the evaluator's T04 xy distances: solve for one fixed plate centre per plate
from the nine runs' object origins and reported distances (Gauss-Newton), report residuals, then re-derive each distance."""
import json, math
import numpy as np
P = "/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/results/v3_outcomes_audit_runs.json"
H1 = "/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/results/v3_outcomes_audit_h1.json"
OUT = "/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/results/v3_outcomes_audit_plate_centres.json"
D = json.load(open(P))
res = {}
for idx, plate in ((0, "plate_1"), (1, "plate_2")):
    pts, ds, names = [], [], []
    for n, r in D.items():
        if not n.startswith("t04"):
            continue
        for label in ("truth_terminal", "truth_after_hold"):
            a = r[label]["atoms"][idx]
            pts.append(a["origin"][:2]); ds.append(a["xy_dist_mm"] / 1000.0); names.append((n, label))
    pts = np.asarray(pts); ds = np.asarray(ds)
    c = pts.mean(axis=0)
    for _ in range(50):
        diff = c - pts; rng = np.linalg.norm(diff, axis=1)
        J = diff / rng[:, None]; resid = rng - ds
        step, *_ = np.linalg.lstsq(J, -resid, rcond=None)
        c = c + step
        if np.linalg.norm(step) < 1e-12:
            break
    rng = np.linalg.norm(c - pts, axis=1)
    resid_mm = 1000 * (rng - ds)
    res[plate] = {"centre_xy_m": c.tolist(), "max_abs_residual_mm": float(np.abs(resid_mm).max()), "rms_residual_mm": float(np.sqrt((resid_mm ** 2).mean())),
                  "per_run": [{"run": n, "state": l, "origin_xy": p.tolist(), "reported_mm": 1000 * d, "recomputed_mm": 1000 * g, "offset_xy_mm": (1000 * (p - c)).round(2).tolist()}
                              for (n, l), p, d, g in zip(names, pts, ds, rng)]}
    print(plate, "centre", np.round(c, 5).tolist(), "max |resid| %.3f mm rms %.3f mm over %d samples" % (np.abs(resid_mm).max(), np.sqrt((resid_mm ** 2).mean()), len(ds)))
    for row in res[plate]["per_run"]:
        if row["state"] == "truth_terminal":
            print("    %-22s origin %s reported %.2f recomputed %.2f offset(dx,dy) %s mm" % (row["run"], np.round(row["origin_xy"], 4).tolist(), row["reported_mm"], row["recomputed_mm"], row["offset_xy_mm"]))
json.dump(res, open(OUT, "w"), indent=1)
