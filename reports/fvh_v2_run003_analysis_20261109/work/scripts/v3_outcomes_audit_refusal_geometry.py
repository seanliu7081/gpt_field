"""Re-derive the geometry of every transit start refusal (route_start_blocked) from the stored routing diagnostics,
re-implementing FineCompactField.query (fine_distance_planner.py:79-130 of the frozen source):
a start is refused when it lies inside a clipped expanded box OR any corner of its interpolation cell does."""
import json, math, itertools
import numpy as np
P = "/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/results/v3_outcomes_audit_runs.json"
OUT = "/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/results/v3_outcomes_audit_refusal_geometry.json"
D = json.load(open(P))
EPS, GEPS = 1e-12, 1e-10

def analyse(start, goal, routing, spacing_override=None):
    center = np.asarray(routing["center_xyz_m"]); size = routing["grid_size"]; sp = routing["grid_spacing_m"]
    if spacing_override is not None:
        # same construction as TransitRoute.__init__ (routing.py:70-73) with another GRID_SPACING_M
        half_cells = math.ceil((float(np.max(np.abs(goal - start))) / 2 + 0.10) / spacing_override)
        size = 2 * half_cells + 1; sp = spacing_override
    half = (size - 1) * sp / 2.0
    lower, upper = center - half, center + half
    boxes = []
    for b in routing["expanded_boxes"]:
        lo, hi = np.asarray(b["lower_xyz_m"]), np.asarray(b["upper_xyz_m"])
        cl, ch = np.maximum(lo, lower), np.minimum(hi, upper)
        if np.all(cl <= ch):
            boxes.append((cl, ch, lo, hi))
    def inside(p):
        return [i for i, (cl, ch, lo, hi) in enumerate(boxes) if np.all(p >= cl - EPS) and np.all(p <= ch + EPS)]
    lattice = (start - lower) / sp
    axes = []
    for c in lattice:
        nearest = int(round(float(c)))
        if abs(float(c) - nearest) <= GEPS:
            axes.append((nearest,))
        else:
            axes.append((int(math.floor(c)), int(math.floor(c)) + 1))
    corners = [lower + np.asarray(c) * sp for c in itertools.product(*axes)]
    blocked = [bool(inside(c)) for c in corners]
    # distance from start to each (unclipped) expanded box: 0 if inside, else euclidean gap
    dists = []
    for cl, ch, lo, hi in boxes:
        gap = np.maximum(np.maximum(lo - start, start - hi), 0.0)
        pen = np.minimum(start - lo, hi - start)  # positive on all axes when inside
        dists.append({"outside_gap_mm": float(1000 * np.linalg.norm(gap)), "per_axis_gap_mm": (1000 * gap).round(3).tolist(),
                      "inside": bool(np.all(pen >= -EPS)), "penetration_min_axis_mm": float(1000 * pen.min())})
    return {"start_inside_box_indices": inside(start), "corners": len(corners), "corners_blocked": int(sum(blocked)),
            "query_refuses": bool(inside(start)) or any(blocked), "box_relations": dists, "grid_size": size, "spacing_m": sp,
            "lattice_frac": [float(x - math.floor(x)) for x in lattice]}

res = []
for name, r in D.items():
    for s in r["segments"]:
        if s["reason"] != "route_unavailable":
            continue
        rt = s["routing"]
        row = {"run": name, "revision": r["revision"], "step": s["end_step"], "event": s["event"], "detail": s["detail"], "actions": s["actions"],
               "goal": s["xyz"], "entry_xyz": s["entry_xyz"]}
        if rt is not None and rt.get("center_xyz_m") is not None and s["event"] == "candidate_failed":
            goal = np.asarray(s["xyz"]); start = np.asarray(s["entry_xyz"])
            start_from_center = 2 * np.asarray(rt["center_xyz_m"]) - goal
            row["start_consistency_mm"] = float(1000 * np.linalg.norm(start - start_from_center))
            row["clearance_m"] = rt["clearance_m"]; row["boxes"] = rt["obstacle_count"]
            row["as_run"] = analyse(start, goal, rt)
            for alt in (0.02, 0.005, 0.001):
                row["alt_grid_%g" % alt] = {k: v for k, v in analyse(start, goal, rt, spacing_override=alt).items() if k in ("start_inside_box_indices", "corners", "corners_blocked", "query_refuses", "grid_size")}
            row["expanded_boxes"] = rt["expanded_boxes"]
        res.append(row)
json.dump(res, open(OUT, "w"), indent=1)
for row in res:
    print("%-24s %-28s step %4d %-16s %-24s actions %s" % (row["run"], row["revision"], row["step"], row["event"], row["detail"], row["actions"]))
    if "as_run" in row:
        a = row["as_run"]
        print("     start %s goal %s clearance %.3f boxes %d grid %d x %.3f | start-consistency %.4f mm" % (
            np.round(row["entry_xyz"], 4).tolist(), row["goal"], row["clearance_m"], row["boxes"], a["grid_size"], a["spacing_m"], row["start_consistency_mm"]))
        print("     as run: inside boxes %s | cell corners blocked %d/%d | refuses=%s | lattice frac %s" % (
            a["start_inside_box_indices"], a["corners_blocked"], a["corners"], a["query_refuses"], np.round(a["lattice_frac"], 3).tolist()))
        for i, b in enumerate(a["box_relations"]):
            print("        box %d: inside=%s outside_gap=%.2f mm per-axis gap %s  penetration(min axis)=%.2f mm" % (i, b["inside"], b["outside_gap_mm"], b["per_axis_gap_mm"], b["penetration_min_axis_mm"]))
        for alt in ("alt_grid_0.02", "alt_grid_0.005", "alt_grid_0.001"):
            x = row[alt]
            print("        %-15s inside %s corners blocked %d/%d refuses=%s (grid size %d)" % (alt, x["start_inside_box_indices"], x["corners_blocked"], x["corners"], x["query_refuses"], x["grid_size"]))
