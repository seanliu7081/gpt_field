#!/usr/bin/env python3
"""Differential test of the shared fragments/routing modules on their H1 call path:
every recorded fragment activation of the fourteen r1-r3 V3 runs (integer budgets), plus the
25 segments H1's own model wrote in its T04 reference run, plus a few invalid inputs, is run
through (a) H1's standalone package, (b) the r1 frozen source, (c) the r4 frozen source
(= live tree) WITHOUT V3's keyword arguments. Identical outputs mean the r3/r4 edits of the
shared modules are behaviour-preserving for H1-style callers.
Writes results/v3_arch_plan_default_path.json. Read-only on all source trees."""
import glob
import json
import os
import subprocess
import sys

RUNS = "/workspace/gpt_field/runs"
SCR = "/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003"
PY = "/workspace/gpt_field/.venv-foundation-vision/bin/python"
WORKER = f"{SCR}/scripts/v3_arch_plan_default_path_worker.py"
ROOTS = {
    "H1_standalone": "/workspace/agent_speedup_v2_obstacle_harness_100mm/src",
    "r1": f"{RUNS}/foundation_vision_harness_V3_t04_can_obstacle_001/source_at_launch/src",
    "r4": f"{RUNS}/foundation_vision_harness_V3_t04_can_obstacle_004/source_at_launch/src",
    "live": "/workspace/gpt_field/src",
}
R123 = ["t04_can_obstacle_001", "t08_bottle_obstacle_001", "t07_original_001", "t04_can_obstacle_006",
        "t04_can_obstacle_008", "t08_bottle_obstacle_004", "t04_can_obstacle_002", "t04_can_obstacle_009",
        "t08_bottle_obstacle_005", "t04_can_obstacle_003", "t04_can_obstacle_005", "t04_can_obstacle_007",
        "t08_bottle_obstacle_002", "t08_bottle_obstacle_003"]

cases = []
for name in R123:
    base = f"{RUNS}/foundation_vision_harness_V3_{name}/trial"
    states = {}
    for line in open(f"{base}/trace.jsonl"):
        r = json.loads(line)
        if r["event"] == "action":
            states.setdefault(r["decision"]["step"], r["before_state"])
    route = {"avoid_boxes": [], "clearance_m": 0.0}
    revision, updated = 0, None
    gripper = "open"
    last_step_gripper = {}
    # gripper command in force at each step = sign of the previous dispatched action's 7th component
    prev = "open"
    for line in open(f"{base}/trace.jsonl"):
        r = json.loads(line)
        if r["event"] == "action":
            last_step_gripper[r["decision"]["step"]] = prev
            prev = "close" if r["action"][6] > 0 else "open"
    for line in open(f"{base}/foundation_vision_harness_V3/events.jsonl"):
        e = json.loads(line)
        if e["event"] == "model_plan":
            a = e["answer"]
            if a["status"] == "execute" and a.get("obstacle_map") is not None:
                route = {"avoid_boxes": a["obstacle_map"]["avoid_boxes"], "clearance_m": a["obstacle_map"]["clearance_m"]}
                revision += 1
                updated = e["step"]
        elif e["event"] == "candidate_activated":
            s = e["step"]
            snap = {**route, "revision": revision, "updated_at_step": updated,
                    "source": "model_estimate" if revision else "uninitialized"}
            cases.append({"id": f"{name}@{s}#{e['candidate']}", "candidate": e["resolved"], "state": states.get(s),
                          "gripper": last_step_gripper.get(s, "open"), "obstacle_map": snap})

# H1's own model-written segments (validation only)
h1 = f"{RUNS}/agent_speedup_v2_uc71_can_obstacle_transit100_t04_20261103_001/trial/requests"
for f in sorted(glob.glob(f"{h1}/*.response.json")):
    d = json.load(open(f))
    txt = "".join(part.get("text", "") for item in d.get("output", []) if item.get("type") == "message"
                  for part in item.get("content", []) if part.get("type") == "output_text")
    try:
        a = json.loads(txt)
    except Exception:
        continue
    for i, s in enumerate((a.get("execution") or {}).get("segments", [])):
        cases.append({"id": f"H1:{os.path.basename(f)[:6]}#{i}", "candidate": s, "state": None, "gripper": "open",
                      "obstacle_map": None})

# invalid / edge inputs
base_seg = {"skill": "move_to_pose", "xyz_m": [0.0, 0.0, 0.6], "quaternion_wxyz": None, "gripper": "keep",
            "profile": "transit", "max_steps": 120, "observation_after": False, "route": None}
for label, patch in [("uncapped_none", {"max_steps": None}), ("over_cap", {"max_steps": 121}),
                     ("zero", {"max_steps": 0}), ("bool", {"max_steps": True}),
                     ("contact_none", {"profile": "contact", "max_steps": None}),
                     ("ok_1", {"max_steps": 1}), ("ok_120", {"max_steps": 120})]:
    cases.append({"id": f"edge:{label}", "candidate": {**base_seg, **patch}, "state": None, "gripper": "open",
                  "obstacle_map": None})

os.makedirs(f"{SCR}/results", exist_ok=True)
cases_path = f"{SCR}/results/v3_arch_plan_default_path_cases.json"
json.dump(cases, open(cases_path, "w"))
outs = {}
for label, root in ROOTS.items():
    out_path = f"{SCR}/results/v3_arch_plan_default_path_{label}.json"
    p = subprocess.run([PY, "-I", "-B", WORKER, root, cases_path, out_path], capture_output=True, text=True, cwd="/tmp")
    if p.returncode != 0:
        print(label, "FAILED", p.stderr[-1500:])
        sys.exit(1)
    outs[label] = json.load(open(out_path))

ref = outs["H1_standalone"]
summary = {"n_cases": len(cases), "n_with_state": sum(1 for c in cases if c["state"] is not None),
           "package_files": {k: v["package_file"] for k, v in outs.items()}, "comparisons": {}}
for label in ("r1", "r4", "live"):
    other = outs[label]
    diffs = []
    for a, b in zip(ref["results"], other["results"]):
        if json.dumps(a, sort_keys=True) != json.dumps(b, sort_keys=True):
            keys = [k for k in set(a) | set(b) if json.dumps(a.get(k), sort_keys=True) != json.dumps(b.get(k), sort_keys=True)]
            diffs.append({"id": a["id"], "keys": keys,
                          "ref": {k: json.dumps(a.get(k))[:200] for k in keys},
                          "other": {k: json.dumps(b.get(k))[:200] for k in keys}})
    const_same = json.dumps(ref["constants"], sort_keys=True) == json.dumps(other["constants"], sort_keys=True)
    summary["comparisons"][f"H1_standalone_vs_{label}"] = {"identical_cases": len(ref["results"]) - len(diffs),
                                                           "different_cases": len(diffs), "constants_identical": const_same,
                                                           "diffs": diffs[:20]}
kinds = {}
for r in ref["results"]:
    k = ("validation_error" if "error" in r["validated"] else "primitive_error" if "primitive_error" in r
         else "validated_only" if "done" not in r else "done_at_entry" if r["done"] else "action_issued")
    kinds[k] = kinds.get(k, 0) + 1
summary["case_kinds_in_H1"] = kinds
summary["edge_cases"] = {lab: {r["id"]: (r["validated"].get("error") or "accepted")
                               for r in outs[lab]["results"] if r["id"].startswith("edge:")} for lab in outs}
summary["constants_H1"] = {k: v for k, v in ref["constants"].items() if k != "capabilities"}
json.dump(summary, open(f"{SCR}/results/v3_arch_plan_default_path.json", "w"), indent=1, sort_keys=True)
print(json.dumps({k: v for k, v in summary.items() if k not in ("constants_H1",)}, indent=1)[:5000])
print(json.dumps(summary["constants_H1"]))
