"""Measure tool usage: kinds, statuses, cross-view agreement, timing, and DA3 plate-point error against the frozen initial plate centres (T04)."""
import json, collections, math
import numpy as np
RUNS = "/workspace/gpt_field/runs/foundation_vision_harness_V3_"
D = json.load(open("/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/results/v3_outcomes_audit_runs.json"))
OUT = "/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/results/v3_outcomes_audit_measure.json"
# frozen T04 initial state (qpos layout: 9 robot + 6 free joints in BDDL object order; verified against trilateration to <=1 mm)
s = np.load(RUNS + "t04_can_obstacle_008/inputs/initial_state_override_initial_state.npy")
q = s[1:1 + 9 + 42]
objs = ["tomato_sauce_obstacle_1", "porcelain_mug_1", "red_coffee_mug_1", "white_yellow_mug_1", "plate_1", "plate_2"]
init = {o: q[9 + 7 * i: 9 + 7 * i + 3] for i, o in enumerate(objs)}
print("frozen T04 initial positions:", {k: np.round(v, 4).tolist() for k, v in init.items()})
tot = collections.Counter(); cross = collections.Counter(); out = {"t04_initial_positions": {k: v.tolist() for k, v in init.items()}, "runs": {}}
plate_err = []
for n, r in D.items():
    rec = {"tool_calls": 0, "elapsed": [], "points": []}
    for line in open(RUNS + n + "/trial/foundation_vision_harness_V3/events.jsonl"):
        e = json.loads(line)
        if e["event"] != "tool_result":
            continue
        rec["tool_calls"] += 1; rec["elapsed"].append(e["result"].get("elapsed_s"))
        for x in e["result"]["results"]:
            tot[(x.get("kind"), x.get("status"))] += 1
            cv = (x.get("crossview") or {}).get("status")
            cross[(x.get("kind"), cv)] += 1
            pw = x.get("point_world_m")
            row = {"step": e["step"], "id": x.get("id"), "kind": x.get("kind"), "status": x.get("status"), "crossview": cv, "point_world_m": pw, "view": x.get("view"), "pixel": x.get("pixel")}
            if n.startswith("t04") and pw is not None and abs(pw[1]) > 0.25 and pw[2] < 0.47:
                plate = "plate_1" if pw[1] < 0 else "plate_2"
                err = np.asarray(pw[:2]) - init[plate][:2]
                row["plate"] = plate; row["err_xy_mm"] = (1000 * err).round(1).tolist(); row["err_mm"] = float(1000 * np.linalg.norm(err))
                row["z_minus_plate_origin_z_mm"] = float(1000 * (pw[2] - init[plate][2]))
                plate_err.append((n, r["revision"], e["step"], x.get("id"), plate, row["err_xy_mm"], row["err_mm"], x.get("pixel"), x.get("view"), cv))
            rec["points"].append(row)
    out["runs"][n] = rec
print("results by (kind, status):", dict(tot))
print("results by (kind, crossview status):", dict(cross))
print("\nDA3 points on the plates (T04) vs frozen initial plate centre:")
for row in plate_err:
    print("   %-22s %-6s step %3d %-22s %-8s err(dx,dy) %-16s |err| %5.1f mm pixel %s view %s crossview %s" % (row[0], row[1].split("_")[2], row[2], row[3], row[4], row[5], row[6], row[7], row[8], row[9]))
e = np.array([r[5] for r in plate_err])
if len(e):
    print("   n=%d mean err (dx,dy) = %s mm; sd = %s; |err| mean %.1f median %.1f" % (len(e), e.mean(axis=0).round(1).tolist(), e.std(axis=0, ddof=1).round(1).tolist(),
          np.mean([r[6] for r in plate_err]), np.median([r[6] for r in plate_err])))
    out["t04_plate_point_error"] = {"n": len(e), "mean_dx_dy_mm": e.mean(axis=0).tolist(), "sd_dx_dy_mm": e.std(axis=0, ddof=1).tolist(),
                                    "rows": [{"run": r[0], "step": r[2], "id": r[3], "plate": r[4], "err_xy_mm": r[5], "err_mm": r[6], "pixel": r[7], "view": r[8]} for r in plate_err]}
out["totals_kind_status"] = {str(k): v for k, v in tot.items()}; out["totals_kind_crossview"] = {str(k): v for k, v in cross.items()}
json.dump(out, open(OUT, "w"), indent=1)
