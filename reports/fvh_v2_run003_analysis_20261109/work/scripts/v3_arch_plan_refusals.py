#!/usr/bin/env python3
"""Every router refusal in the fifteen V3 runs (stage-entry start/goal refusal and
tracking-time invalid_measured_start), with exact geometry against the
model-written boxes, plus budget-exhausted and stalled segments by skill.
All quantities are harness-side (model-written boxes are PREDICTIONS).
Read-only. Writes results/v3_arch_plan_refusals.json."""
import json
import math
import os

RUNS = "/workspace/gpt_field/runs"
SCR = "/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003"
ORDER = ["t04_can_obstacle_001", "t08_bottle_obstacle_001", "t07_original_001", "t04_can_obstacle_006",
         "t04_can_obstacle_008", "t08_bottle_obstacle_004", "t04_can_obstacle_002", "t04_can_obstacle_009",
         "t08_bottle_obstacle_005", "t04_can_obstacle_003", "t04_can_obstacle_005", "t04_can_obstacle_007",
         "t08_bottle_obstacle_002", "t08_bottle_obstacle_003", "t04_can_obstacle_004"]


def depth_inside(p, lo, hi):
    """>0: inside by that many metres (min face distance); <0: outside (negative Euclid-ish gap, max axis gap)."""
    d = [min(p[i] - lo[i], hi[i] - p[i]) for i in range(3)]
    return min(d)


def outside_gap(p, lo, hi):
    g = [max(lo[i] - p[i], 0.0, p[i] - hi[i]) for i in range(3)]
    return math.sqrt(sum(x * x for x in g))


def cell_blocked(p, lower, spacing, size, boxes):
    """Replicates FineCompactField._point_valid's 8-corner rule for a point
    (fine_distance_planner.py:79-106): invalid when the point or any corner of its
    lattice cell is inside any (clipped, inflated) box."""
    eps, geps = 1e-12, 1e-10
    lat = [(p[i] - lower[i]) / spacing for i in range(3)]
    if any(v < -geps or v > size - 1 + geps for v in lat):
        return None  # outside the local map
    axes = []
    for c in lat:
        c = min(max(c, 0.0), size - 1.0)
        n = int(round(c))
        if abs(c - n) <= geps:
            axes.append((n,))
        else:
            axes.append((math.floor(c), math.floor(c) + 1))

    def vinvalid(q):
        return any(all(lo[i] - eps <= q[i] <= hi[i] + eps for i in range(3)) for lo, hi in boxes)

    if vinvalid(p):
        return "point_inside_box"
    for a in axes[0]:
        for b in axes[1]:
            for c in axes[2]:
                q = [lower[0] + a * spacing, lower[1] + b * spacing, lower[2] + c * spacing]
                if vinvalid(q):
                    return "cell_corner_inside_box"
    return False


def analyse(point, routing, raw_map):
    grid = routing.get("grid") or {}
    spacing, size = grid.get("spacing_m"), grid.get("size")
    center = routing.get("center_xyz_m")
    clearance = routing.get("clearance_m")
    res = {"point": [round(x, 5) for x in point], "grid_spacing_m": spacing, "clearance_m": clearance, "boxes": []}
    boxes_clipped = []
    if center is not None and spacing and size:
        half = spacing * (size - 1) / 2
        lower = [center[i] - half for i in range(3)]
        upper = [center[i] + half for i in range(3)]
    else:
        lower = upper = None
    for idx, eb in enumerate(routing.get("expanded_boxes", [])):
        lo, hi = eb["lower_xyz_m"], eb["upper_xyz_m"]
        d = depth_inside(point, lo, hi)
        raw_lo = [lo[i] + clearance for i in range(3)]
        raw_hi = [hi[i] - clearance for i in range(3)]
        draw = depth_inside(point, raw_lo, raw_hi)
        res["boxes"].append({"index": idx, "inside_inflated_m": round(d, 5) if d > 0 else None,
                             "gap_to_inflated_m": round(outside_gap(point, lo, hi), 5) if d <= 0 else 0.0,
                             "inside_raw_m": round(draw, 5) if draw > 0 else None,
                             "gap_to_raw_m": round(outside_gap(point, raw_lo, raw_hi), 5) if draw <= 0 else 0.0})
        if lower is not None and eb.get("intersects_local_map"):
            boxes_clipped.append(([max(lo[i], lower[i]) for i in range(3)], [min(hi[i], upper[i]) for i in range(3)]))
    res["inside_any_inflated"] = any(b["inside_inflated_m"] for b in res["boxes"])
    res["inside_any_raw"] = any(b["inside_raw_m"] for b in res["boxes"])
    res["min_gap_to_inflated_m"] = min([b["gap_to_inflated_m"] for b in res["boxes"]], default=None)
    res["max_depth_inflated_m"] = max([b["inside_inflated_m"] or 0 for b in res["boxes"]], default=None)
    res["max_depth_raw_m"] = max([b["inside_raw_m"] or 0 for b in res["boxes"]], default=None)
    if lower is not None:
        res["replicated_rule"] = cell_blocked(point, lower, spacing, size, boxes_clipped)
    return res


out = {}
for name in ORDER:
    path = f"{RUNS}/foundation_vision_harness_V3_{name}/trial/foundation_vision_harness_V3/events.jsonl"
    rows = {"refusals": [], "budget_exhausted": [], "stalls_by_kind": {}, "after_refusal_plan": []}
    events = [json.loads(line) for line in open(path)]
    last_map = None
    for i, e in enumerate(events):
        if e["event"] == "model_plan" and e["answer"].get("obstacle_map") is not None:
            last_map = e["answer"]["obstacle_map"]
        seglist = []
        kind = None
        if e["event"] == "candidate_failed":
            seglist = (e["outcome"].get("evidence") or {}).get("segments", [])
            kind = "stage_entry"
        elif e["event"] == "segment_result":
            seglist = (e["outcome"].get("evidence") or {}).get("segments", [])
            kind = "during_tracking"
        for seg in seglist:
            req = seg.get("request") or {}
            if seg.get("reason") == "route_unavailable":
                rt = seg.get("routing") or {}
                tr = seg.get("route_tracking") or {}
                start = (seg.get("entry_pose_wxyz") or [None] * 3)[:3]
                goal = seg.get("target_xyz_m")
                lastp = (seg.get("last_pose_wxyz") or start)[:3]
                reason = rt.get("reason") if rt.get("status") == "unavailable" else (tr.get("reason") or tr.get("status"))
                row = {"step": e["step"], "kind": kind, "reason": reason, "actions": seg.get("actions"),
                       "gripper": (e["outcome"].get("evidence") or {}).get("gripper_command"),
                       "object": (e.get("segment") or {}).get("object"),
                       "skill_requested": ((e.get("segment") or {}).get("candidates") or [{}])[0].get("skill"),
                       "map_revision": rt.get("map_revision"), "obstacle_count": rt.get("obstacle_count")}
                if reason == "route_start_blocked":
                    row["geom"] = analyse(start, rt, last_map)
                elif reason == "route_goal_blocked":
                    row["geom"] = analyse(goal, rt, last_map)
                    row["geom_start"] = analyse(start, rt, last_map)
                else:
                    row["geom"] = analyse(lastp, rt, last_map)
                # the next model plan after this refusal
                nxt = next((x for x in events[i + 1:] if x["event"] == "model_plan"), None)
                if nxt is not None:
                    a = nxt["answer"]
                    om = a.get("obstacle_map")
                    row["next_plan"] = {"status": a["status"], "why": a["why"][:300],
                                        "map": None if om is None else {"boxes": len(om["avoid_boxes"]),
                                                                        "clearance_m": om["clearance_m"]},
                                        "prev_map": None if last_map is None else {
                                            "boxes": len(last_map["avoid_boxes"]),
                                            "clearance_m": last_map["clearance_m"]}}
                rows["refusals"].append(row)
            if seg.get("reason") == "segment_budget_exhausted":
                rows["budget_exhausted"].append({"step": e["step"], "skill": seg.get("skill"),
                                                 "gripper": req.get("gripper"), "profile": req.get("profile"),
                                                 "max_steps": req.get("max_steps"), "actions": seg.get("actions"),
                                                 "gap_stable": seg.get("gap_stable"),
                                                 "pos_err_m": seg.get("position_error_m"),
                                                 "ori_err_rad": seg.get("orientation_error_rad"),
                                                 "last_gap_mm": seg.get("last_gap_mm")})
            if seg.get("reason") == "segment_stall":
                se = seg.get("stall_evidence") or {}
                key = f"{req.get('profile')}"
                near = (se.get("position_error_end_m") is not None and
                        se["position_error_end_m"] <= (0.004 if req.get("profile") == "transit" else 0.002) * 5)
                d = rows["stalls_by_kind"].setdefault(key, {"n": 0, "pos_err_end_mm": [], "ori_err_end_rad": [],
                                                            "actions": []})
                d["n"] += 1
                d["pos_err_end_mm"].append(round(1000 * se.get("position_error_end_m", float("nan")), 2))
                d["ori_err_end_rad"].append(round(se.get("orientation_error_end_rad", float("nan")), 4))
                d["actions"].append(seg.get("actions"))
    out[name] = rows

with open(f"{SCR}/results/v3_arch_plan_refusals.json", "w") as f:
    json.dump(out, f, indent=1, sort_keys=True)

tot = {"stage_entry": 0, "during_tracking": 0}
for name in ORDER:
    r = out[name]
    short = name.replace("_can_obstacle", "").replace("_bottle_obstacle", "").replace("_original", "")
    for row in r["refusals"]:
        tot[row["kind"]] += 1
        g = row["geom"]
        print(short, "step", row["step"], row["kind"], row["reason"], "actions", row["actions"], "grip", row["gripper"],
              "obj", row["object"], "| grid", g["grid_spacing_m"], "clr", g["clearance_m"],
              "| inside_inflated", g["inside_any_inflated"], "depth_mm", round(1000 * (g["max_depth_inflated_m"] or 0), 1),
              "| inside_raw", g["inside_any_raw"], "raw_depth_mm", round(1000 * (g["max_depth_raw_m"] or 0), 1),
              "| min_gap_inflated_mm", round(1000 * (g["min_gap_to_inflated_m"] or 0), 1),
              "| replicated", g.get("replicated_rule"))
        np_ = row.get("next_plan")
        if np_:
            print("      next:", np_["status"], "map", np_["prev_map"], "->", np_["map"], "|", np_["why"][:200])
    for b in r["budget_exhausted"]:
        print(short, "BUDGET step", b["step"], b["skill"], b["gripper"], b["profile"], "max", b["max_steps"], "actions",
              b["actions"], "gap_stable", b["gap_stable"], "pos_err_mm",
              None if b["pos_err_m"] is None else round(1000 * b["pos_err_m"], 2), "ori_err",
              None if b["ori_err_rad"] is None else round(b["ori_err_rad"], 4), "gap_mm",
              None if b["last_gap_mm"] is None else round(b["last_gap_mm"], 2))
    print(short, "STALLS", json.dumps(r["stalls_by_kind"]))
print("totals", tot)
