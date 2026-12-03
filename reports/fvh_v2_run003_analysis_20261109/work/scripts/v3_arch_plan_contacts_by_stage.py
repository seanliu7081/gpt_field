#!/usr/bin/env python3
"""EVALUATOR-recorded forbidden-contact samples per control step (trace.jsonl rows carry the
cumulative record-only contact counters), joined with the HARNESS stage kind in force
(routed transit / unrouted contact / gripper / hold), and grouped into contact EPISODES
(maximal runs of consecutive steps with new forbidden samples; a gap of >=1 clean step ends
an episode). This is what the evaluator physically recorded, not a harness prediction.
Read-only. Writes results/v3_arch_plan_contacts_by_stage.json."""
import collections
import json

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
CLASSES = ("points_robot_scene", "points_robot_nonfinger_manipulated_object", "points_robot_object",
           "points_manipulated_object_scene")

out = {}
for name in ORDER:
    base = f"{RUNS}/foundation_vision_harness_V3_{name}/trial"
    spans, cur = [], None
    for line in open(f"{base}/foundation_vision_harness_V3/events.jsonl"):
        e = json.loads(line)
        if e["event"] == "candidate_activated":
            r = e["resolved"]
            kind = r["profile"] if r["skill"] in ("move_to_pose", "move_relative", "approach") else r["skill"]
            cur = [e["step"], None, kind]
        elif e["event"] in ("segment_result", "candidate_failed") and cur is not None:
            cur[1] = e["step"]
            spans.append(tuple(cur))
            cur = None
    if cur is not None:
        spans.append((cur[0], 10 ** 9, cur[2]))

    def kind_of(step):
        for a, b, k in spans:
            if a <= step < b:
                return k
        return "unknown"

    prev = {c: 0 for c in CLASSES}
    prev_f = 0
    per_kind = collections.Counter()
    per_class_kind = collections.Counter()
    steps_kind = collections.Counter()
    episodes = []
    open_ep = None
    final_forbidden = 0
    for line in open(f"{base}/trace.jsonl"):
        r = json.loads(line)
        if r["event"] != "action":
            continue
        d = r["decision"]
        kind = "hold" if d["primitive"] == "observation_hold" else kind_of(d["step"])
        steps_kind[kind] += 1
        counts = (r["evaluator"].get("collision") or {}).get("counts") or {}
        f = counts.get("forbidden_contact_points", 0)
        df = f - prev_f
        prev_f = f
        final_forbidden = f
        cls = {}
        for c in CLASSES:
            v = counts.get(c, 0)
            if v - prev[c] > 0:
                cls[c] = v - prev[c]
            prev[c] = v
        if df > 0:
            per_kind[kind] += df
            for c, v in cls.items():
                per_class_kind[f"{kind}|{c.replace('points_', '')}"] += v
            if open_ep is None:
                open_ep = {"start_step": d["step"], "end_step": d["step"], "samples": df, "kinds": {kind: df},
                           "classes": dict(cls)}
            else:
                open_ep["end_step"] = d["step"]
                open_ep["samples"] += df
                open_ep["kinds"][kind] = open_ep["kinds"].get(kind, 0) + df
                for c, v in cls.items():
                    open_ep["classes"][c] = open_ep["classes"].get(c, 0) + v
        elif open_ep is not None:
            episodes.append(open_ep)
            open_ep = None
    if open_ep is not None:
        episodes.append(open_ep)
    for ep in episodes:
        ep["first_kind"] = kind_of(ep["start_step"])
        ep["steps"] = ep["end_step"] - ep["start_step"] + 1
    out[name] = {"revision": REV[name], "forbidden_samples_final": final_forbidden,
                 "samples_by_stage_kind": dict(per_kind), "samples_by_kind_and_class": dict(per_class_kind),
                 "steps_by_stage_kind": dict(steps_kind), "n_episodes": len(episodes),
                 "episodes_by_first_kind": dict(collections.Counter(ep["first_kind"] for ep in episodes)),
                 "episodes": episodes}

with open(f"{SCR}/results/v3_arch_plan_contacts_by_stage.json", "w") as f:
    json.dump(out, f, indent=1, sort_keys=True)

tot_kind = collections.Counter()
tot_ep = collections.Counter()
for name in ORDER:
    o = out[name]
    tot_kind.update(o["samples_by_stage_kind"])
    tot_ep.update(o["episodes_by_first_kind"])
    print(name.replace("_can_obstacle", "").replace("_bottle_obstacle", "").replace("_original", ""), o["revision"],
          "| forbidden samples", o["forbidden_samples_final"], "| by stage", o["samples_by_stage_kind"],
          "| episodes", o["n_episodes"], o["episodes_by_first_kind"],
          "| ep (start,steps,samples):", [(e["start_step"], e["steps"], e["samples"]) for e in o["episodes"]][:8])
    print("       by kind|class:", o["samples_by_kind_and_class"])
print("TOTAL samples by stage kind", dict(tot_kind), "| episodes by first stage kind", dict(tot_ep),
      "| total episodes", sum(tot_ep.values()), "| total samples", sum(tot_kind.values()))
