#!/usr/bin/env python3
"""Offline replay of every recorded transit stage of the fifteen V3 runs through the frozen
r4 TransitRoute (identical to r3; equals r1/r2 when grid_spacing_m=0.02) at three grid
spacings: 20 mm (H1/r1/r2), 5 mm (r3), 1 mm (r4). Inputs are the recorded measured start,
the model's target, the model-written map in force, and the recorded per-step measured
positions. No simulator, no model, no GPU; numpy only; nothing is written under gpt_field
(run with -B). Because every recorded route is a straight segment, the commanded motion
does not depend on the grid, so the replay is exact up to the first refusal.
Writes results/v3_arch_plan_route_replay.json."""
import json
import math
import os
import signal
import sys
import time

os.environ["GPT_FIELD_USER_CHECK_TRANSIT_ACTION_M"] = "0.10"   # launcher line 257
SRC = "/workspace/gpt_field/runs/foundation_vision_harness_V3_t04_can_obstacle_004/source_at_launch/src"
sys.dont_write_bytecode = True
sys.path.insert(0, SRC)
from gpt_field.agent_speedup_v2_user_check_routing import TransitRoute, RouteUnavailable  # noqa: E402
from gpt_field.agent_speedup_v2_user_check_fragments import PROFILES, validate_route  # noqa: E402

RUNS = "/workspace/gpt_field/runs"
SCR = "/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003"
ORDER = ["t04_can_obstacle_001", "t08_bottle_obstacle_001", "t07_original_001", "t04_can_obstacle_006",
         "t04_can_obstacle_008", "t08_bottle_obstacle_004", "t04_can_obstacle_002", "t04_can_obstacle_009",
         "t08_bottle_obstacle_005", "t04_can_obstacle_003", "t04_can_obstacle_005", "t04_can_obstacle_007",
         "t08_bottle_obstacle_002", "t08_bottle_obstacle_003", "t04_can_obstacle_004"]
REV = {"t04_can_obstacle_001": "r1", "t04_can_obstacle_006": "r1", "t04_can_obstacle_008": "r1",
       "t08_bottle_obstacle_001": "r1", "t08_bottle_obstacle_004": "r1", "t07_original_001": "r1",
       "t04_can_obstacle_002": "r2", "t04_can_obstacle_009": "r2", "t08_bottle_obstacle_005": "r2",
       "t04_can_obstacle_003": "r3", "t04_can_obstacle_005": "r3", "t04_can_obstacle_007": "r3",
       "t08_bottle_obstacle_002": "r3", "t08_bottle_obstacle_003": "r3", "t04_can_obstacle_004": "r4"}
RECORDED_GRID = {"r1": 0.02, "r2": 0.02, "r3": 0.005, "r4": 0.001}
GRIDS = (0.02, 0.005, 0.001)
MOTION = ("move_to_pose", "move_relative", "approach")


class Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise Timeout()


signal.signal(signal.SIGALRM, _alarm)


def gap_to_boxes(p, route):
    """Signed distance of p to the nearest INFLATED box: >0 outside (Euclidean), <0 inside (-depth)."""
    best = None
    c = route["clearance_m"]
    for b in route["avoid_boxes"]:
        lo = [b["lower_xyz_m"][i] - c for i in range(3)]
        hi = [b["upper_xyz_m"][i] + c for i in range(3)]
        inside = min(min(p[i] - lo[i], hi[i] - p[i]) for i in range(3))
        if inside > 0:
            d = -inside
        else:
            g = [max(lo[i] - p[i], 0.0, p[i] - hi[i]) for i in range(3)]
            d = math.sqrt(sum(x * x for x in g))
        best = d if best is None else min(best, d)
    return best


def replay(start, goal, quat, route, positions, grid):
    prof = PROFILES["transit"]
    res = {"grid": grid}
    t0 = time.perf_counter()
    signal.alarm(120)
    try:
        r = TransitRoute(start_xyz=start, goal_xyz=goal, orientation_wxyz=quat, route=route,
                         max_command_m=prof["action_translation_m"],
                         position_tolerance_m=prof["position_tolerance_m"], grid_spacing_m=grid)
    except RouteUnavailable as exc:
        signal.alarm(0)
        res.update(status="unavailable", reason=exc.reason, where="stage_entry",
                   build_s=time.perf_counter() - t0)
        return res
    except Timeout:
        res.update(status="timeout", reason="replay_time_limit_120s", where="stage_entry",
                   build_s=time.perf_counter() - t0)
        return res
    signal.alarm(0)
    d = r.diagnostics()
    res.update(build_s=time.perf_counter() - t0, straight=d.get("straight_path_valid"),
               methods=d["planner"]["methods"], path_length_m=d.get("path_length_m"),
               grid_size=d["grid"]["size"], settled=d["planner"]["settled_vertex_count"])
    t1 = time.perf_counter()
    worst = 0.0
    seq = [start] + list(positions)
    for i, p in enumerate(seq):
        s = time.perf_counter()
        try:
            r.command(p)
        except RouteUnavailable as exc:
            res.update(status="unavailable", reason=exc.reason, where="tracking", fail_index=i,
                       fail_gap_inflated_m=gap_to_boxes(p, route),
                       track_s=time.perf_counter() - t1, track_max_s=max(worst, time.perf_counter() - s))
            return res
        worst = max(worst, time.perf_counter() - s)
    res.update(status="ok", reason=None, where=None, track_s=time.perf_counter() - t1, track_max_s=worst,
               n_commands=len(seq))
    return res


out = {}
grand = {g: {"ok": 0, "unavailable_stage_entry": 0, "unavailable_tracking": 0, "timeout": 0} for g in GRIDS}
validation = {"stages": 0, "match": 0, "mismatch": []}
for name in ORDER:
    path = f"{RUNS}/foundation_vision_harness_V3_{name}/trial/foundation_vision_harness_V3/events.jsonl"
    route = {"avoid_boxes": [], "clearance_m": 0.0}
    stages = []
    for line in open(path):
        e = json.loads(line)
        if e["event"] == "model_plan":
            a = e["answer"]
            if a["status"] == "execute" and a.get("obstacle_map") is not None:
                route = validate_route(a["obstacle_map"])
            continue
        if e["event"] not in ("segment_result", "candidate_failed"):
            continue
        ev = e["outcome"].get("evidence") or {}
        trace = ev.get("segment_trace") or ev.get("segments") or []
        if not trace:
            continue
        seg = trace[0]
        req = seg.get("request") or {}
        if req.get("profile") != "transit" or seg.get("skill") not in MOTION:
            continue
        rt = seg.get("routing") or {}
        tr = seg.get("route_tracking") or {}
        start = seg["entry_pose_wxyz"][:3]
        goal = seg["target_xyz_m"]
        quat = seg["target_quaternion_wxyz"]
        positions = [m["xyz_m"] for m in seg.get("measurements", [])]
        # consistency: the map we tracked equals the recorded one (count and clearance)
        rec_ok = (rt.get("obstacle_count") == len(route["avoid_boxes"])
                  and abs((rt.get("clearance_m") or 0.0) - route["clearance_m"]) < 1e-12)
        if rt.get("status") == "unavailable":
            rec = {"status": "unavailable", "reason": rt.get("reason"), "where": "stage_entry"}
        elif seg.get("reason") == "route_unavailable":
            rec = {"status": "unavailable", "reason": tr.get("reason") or tr.get("status"), "where": "tracking"}
        else:
            rec = {"status": "ok", "reason": None, "where": None}
        row = {"step": e["step"], "event": e["event"], "start": start, "goal": goal, "n_positions": len(positions),
               "map_boxes": len(route["avoid_boxes"]), "clearance_m": route["clearance_m"], "map_consistent": rec_ok,
               "recorded": rec, "recorded_grid": (rt.get("grid") or {}).get("spacing_m"),
               "recorded_planning_s": rt.get("planning_s"),
               "start_gap_inflated_m": gap_to_boxes(start, route), "goal_gap_inflated_m": gap_to_boxes(goal, route),
               "straight_len_m": math.dist(start, goal), "segment_reason": seg.get("reason"), "replay": {}}
        for g in GRIDS:
            rp = replay(start, goal, quat, route, positions, g)
            row["replay"][str(g)] = rp
            key = ("ok" if rp["status"] == "ok" else "timeout" if rp["status"] == "timeout"
                   else "unavailable_" + rp["where"])
            grand[g][key] += 1
        # validation against the recorded outcome at the recorded grid
        rg = RECORDED_GRID[REV[name]]
        mine = row["replay"][str(rg)]
        validation["stages"] += 1
        same = (mine["status"] == rec["status"] and mine.get("reason") == rec["reason"] and mine.get("where") == rec["where"])
        if same and rec["status"] == "unavailable" and rec["where"] == "tracking":
            same = mine.get("fail_index") == len(positions)
        if same:
            validation["match"] += 1
        else:
            validation["mismatch"].append({"run": name, "step": e["step"], "recorded": rec, "replay": mine,
                                           "n_positions": len(positions)})
        stages.append(row)
    out[name] = {"revision": REV[name], "stages": stages}

summary = {"grand": {str(g): v for g, v in grand.items()}, "validation": validation, "per_run": {}}
for name in ORDER:
    st = out[name]["stages"]
    per = {"revision": REV[name], "n_transit_stages": len(st),
           "with_boxes": sum(1 for s in st if s["map_boxes"]),
           "map_consistent_all": all(s["map_consistent"] for s in st)}
    for g in GRIDS:
        rs = [s["replay"][str(g)] for s in st]
        per[f"g{g}"] = {"ok": sum(r["status"] == "ok" for r in rs),
                        "entry_refused": sum(r["status"] == "unavailable" and r["where"] == "stage_entry" for r in rs),
                        "tracking_refused": sum(r["status"] == "unavailable" and r["where"] == "tracking" for r in rs),
                        "timeout": sum(r["status"] == "timeout" for r in rs),
                        "non_straight": sum(r.get("straight") is False for r in rs),
                        "build_s_sum": sum(r.get("build_s", 0) for r in rs),
                        "build_s_max": max([r.get("build_s", 0) for r in rs], default=0),
                        "track_s_sum": sum(r.get("track_s", 0) for r in rs),
                        "track_max_s": max([r.get("track_max_s", 0) for r in rs], default=0),
                        "n_commands": sum(r.get("n_commands", r.get("fail_index", 0)) for r in rs)}
    gaps = [s["start_gap_inflated_m"] for s in st if s["start_gap_inflated_m"] is not None]
    ggaps = [s["goal_gap_inflated_m"] for s in st if s["goal_gap_inflated_m"] is not None]
    per["start_gap_min_mm"] = None if not gaps else round(1000 * min(gaps), 1)
    per["start_within_20mm_of_inflated"] = sum(1 for x in gaps if x < 0.02)
    per["goal_gap_min_mm"] = None if not ggaps else round(1000 * min(ggaps), 1)
    per["goal_within_20mm_of_inflated"] = sum(1 for x in ggaps if x < 0.02)
    summary["per_run"][name] = per

with open(f"{SCR}/results/v3_arch_plan_route_replay.json", "w") as f:
    json.dump({"summary": summary, "runs": out}, f, indent=1, sort_keys=True)

print("validation:", validation["stages"], "stages, match", validation["match"], "mismatch", len(validation["mismatch"]))
for m in validation["mismatch"]:
    print("  MISMATCH", json.dumps(m)[:500])
print("grand:", json.dumps(summary["grand"]))
for name in ORDER:
    p = summary["per_run"][name]
    print(name.replace("_can_obstacle", "").replace("_bottle_obstacle", "").replace("_original", ""), p["revision"],
          "stages", p["n_transit_stages"], "boxes", p["with_boxes"], "consistent", p["map_consistent_all"],
          "| start gap min mm", p["start_gap_min_mm"], "n<20mm", p["start_within_20mm_of_inflated"],
          "| goal gap min mm", p["goal_gap_min_mm"], "n<20mm", p["goal_within_20mm_of_inflated"])
    for g in GRIDS:
        q = p[f"g{g}"]
        print(f"    grid {g}: ok {q['ok']} entry_refused {q['entry_refused']} tracking_refused {q['tracking_refused']} "
              f"timeout {q['timeout']} non_straight {q['non_straight']} | build sum {q['build_s_sum']:.3f} max {q['build_s_max']:.3f} "
              f"| track sum {q['track_s_sum']:.2f} max/step {q['track_max_s']:.4f} n {q['n_commands']}")
