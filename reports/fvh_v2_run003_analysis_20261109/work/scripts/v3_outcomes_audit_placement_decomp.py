"""T04 placement error decomposition for all nine runs.
final mug origin offset from plate centre = [aim error] + [carry/release residual], where
aim point = measured grip xy at release + (initial mug origin xy - measured grip xy at grasp)   (rigid-carry assumption).
Also relates the aim error to the DA3 plate-point error where a plate point was measured."""
import json, math
import numpy as np
D = json.load(open("/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/results/v3_outcomes_audit_runs.json"))
M = json.load(open("/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/results/v3_outcomes_audit_measure.json"))
OUT = "/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/results/v3_outcomes_audit_placement_decomp.json"
init = {k: np.asarray(v) for k, v in M["t04_initial_positions"].items()}
pairs = {"porcelain_mug_1": "plate_1", "white_yellow_mug_1": "plate_2"}
rows = []
for n, r in D.items():
    if not n.startswith("t04"):
        continue
    segs = r["segments"]
    # successive (close, open) pairs: assign by nearest initial mug to the grasp position
    closes = [i for i, s in enumerate(segs) if s["skill"] == "set_gripper" and s["gripper"] == "close"]
    opens = [i for i, s in enumerate(segs) if s["skill"] == "set_gripper" and s["gripper"] == "open"]
    atoms = {a["atom"][1]: a for a in r["truth_terminal"]["atoms"]}
    da3 = {p["plate"]: p for p in M["runs"][n]["points"] if "plate" in p}
    for oi in opens:
        ci = max([c for c in closes if c < oi], default=None)
        if ci is None:
            continue
        # last move before close / open
        def prev_move(i):
            j = i - 1
            while j >= 0 and segs[j]["skill"] != "move_to_pose":
                j -= 1
            return segs[j] if j >= 0 else None
        g, p = prev_move(ci), prev_move(oi)
        if g is None or p is None or g["last_xyz"][0] is None or p["last_xyz"][0] is None:
            continue
        gxy = np.asarray(g["last_xyz"][:2]); pxy = np.asarray(p["last_xyz"][:2])
        mug = min(pairs, key=lambda m: np.linalg.norm(init[m][:2] - gxy))
        plate = pairs[mug]
        grasp_off = init[mug][:2] - gxy
        aim = pxy + grasp_off
        final = np.asarray(atoms[mug]["origin"][:2])
        c = init[plate][:2]
        row = {"run": n, "revision": r["revision"], "mug": mug, "plate": plate, "grasp_step": segs[ci]["end_step"], "release_step": segs[oi]["end_step"],
               "grasp_offset_mm": (1000 * grasp_off).round(1).tolist(), "aim_err_mm": (1000 * (aim - c)).round(1).tolist(),
               "final_err_mm": (1000 * (final - c)).round(1).tolist(), "residual_mm": (1000 * (final - aim)).round(1).tolist(),
               "final_dist_mm_from_init_centre": float(1000 * np.linalg.norm(final - c)), "reported_xy_dist_mm": atoms[mug]["xy_dist_mm"],
               "place_target_minus_centre_mm": (1000 * (np.asarray(p["xyz"][:2]) - c)).round(1).tolist(),
               "descent_status": p["status"] + "/" + str(p["reason"]), "descent_err_mm": 1000 * p["position_error_m"],
               "da3_plate_err_mm": da3[plate]["err_xy_mm"] if plate in da3 else None, "raw_atom": atoms[mug]["raw"]}
        rows.append(row)
# keep only the last release of each mug in each run (t04_007 released an empty grasp first)
last = {}
for w in rows:
    last[(w["run"], w["mug"])] = w
dropped = [w for w in rows if last[(w["run"], w["mug"])] is not w]
rows = list(last.values())
print("dropped earlier releases of the same mug:", [(w["run"], w["mug"], w["release_step"]) for w in dropped])
json.dump(rows, open(OUT, "w"), indent=1)
print("%-9s %-3s %-6s grasp_off(dx,dy)   aim_err(dx,dy)    final_err(dx,dy)  residual(dx,dy)  |final| reported  DA3 plate err     raw descent" % ("run", "rev", "mug"))
for w in rows:
    S = w["run"].replace("_can_obstacle", "")
    print("%-9s %-3s %-6s %-18s %-17s %-17s %-16s %6.1f %7.2f  %-17s %-5s %s (%.1f mm)" % (S, w["revision"].split("_")[2], "white" if w["mug"].startswith("porc") else "yellow",
          w["grasp_offset_mm"], w["aim_err_mm"], w["final_err_mm"], w["residual_mm"], w["final_dist_mm_from_init_centre"], w["reported_xy_dist_mm"], w["da3_plate_err_mm"], w["raw_atom"], w["descent_status"], w["descent_err_mm"]))
A = np.array([w["aim_err_mm"] for w in rows]); F = np.array([w["final_err_mm"] for w in rows]); R = np.array([w["residual_mm"] for w in rows])
print("\nn=%d placements" % len(rows))
print("aim error mean (dx,dy) %s sd %s | final error mean %s sd %s | residual mean %s sd %s, |residual| median %.1f mm" % (
    A.mean(0).round(1).tolist(), A.std(0, ddof=1).round(1).tolist(), F.mean(0).round(1).tolist(), F.std(0, ddof=1).round(1).tolist(), R.mean(0).round(1).tolist(), R.std(0, ddof=1).round(1).tolist(), np.median(np.linalg.norm(R, axis=1))))
print("corr(aim dx, final dx) = %.2f ; corr(aim dy, final dy) = %.2f" % (np.corrcoef(A[:, 0], F[:, 0])[0, 1], np.corrcoef(A[:, 1], F[:, 1])[0, 1]))
W = [w for w in rows if w["da3_plate_err_mm"] is not None]
d = np.array([w["da3_plate_err_mm"] for w in W]); a = np.array([w["aim_err_mm"] for w in W]); f = np.array([w["final_err_mm"] for w in W])
print("with a DA3 plate point (n=%d): corr(DA3 plate dx err, aim dx err) = %.2f ; corr(DA3 plate dx err, final dx err) = %.2f ; mean DA3 dx %.1f, mean aim dx %.1f, mean final dx %.1f" % (
    len(W), np.corrcoef(d[:, 0], a[:, 0])[0, 1], np.corrcoef(d[:, 0], f[:, 0])[0, 1], d[:, 0].mean(), a[:, 0].mean(), f[:, 0].mean()))
print("       corr(DA3 plate dy err, final dy err) = %.2f" % np.corrcoef(d[:, 1], f[:, 1])[0, 1])
# what-if: remove the mean final x bias from every placement -> how many atoms within 30 mm
bias = F.mean(0)
dist_now = np.linalg.norm(F, axis=1); dist_debias_x = np.linalg.norm(F - np.array([bias[0], 0.0]), axis=1)
print("atoms within 30 mm now: %d/%d ; if the mean x bias (%.1f mm) were removed: %d/%d (arithmetic what-if, not an experiment)" % ((dist_now < 30).sum(), len(F), bias[0], (dist_debias_x < 30).sum(), len(F)))
rep = np.array([w["reported_xy_dist_mm"] for w in rows])
print("evaluator-reported distances within 30 mm: %d/%d ; max |my distance from initial centre - reported| = %.2f mm" % ((rep < 30).sum(), len(rep), np.abs(dist_now - rep).max()))
runs_now = {}; runs_deb = {}
for w, dn, dd in zip(rows, dist_now, dist_debias_x):
    runs_now.setdefault(w["run"], []).append(dn < 30); runs_deb.setdefault(w["run"], []).append(dd < 30)
print("runs with both atoms within 30 mm now: %d/9 ; after removing mean x bias: %d/9" % (sum(all(v) for v in runs_now.values()), sum(all(v) for v in runs_deb.values())))
