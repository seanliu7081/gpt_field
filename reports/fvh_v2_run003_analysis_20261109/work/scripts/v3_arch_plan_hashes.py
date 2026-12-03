#!/usr/bin/env python3
"""Hash inventory of the V3 package + shared modules across r1..r4 frozen sources,
the live tree, the H1 standalone package and the H1 run's frozen source.
Read-only. Writes results/v3_arch_plan_hashes.json."""
import hashlib
import json
import os
import sys

RUNS = "/workspace/gpt_field/runs"
SCR = "/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003"

ALL_RUNS = [
    "t04_can_obstacle_001", "t04_can_obstacle_002", "t04_can_obstacle_003",
    "t04_can_obstacle_004", "t04_can_obstacle_005", "t04_can_obstacle_006",
    "t04_can_obstacle_007", "t04_can_obstacle_008", "t04_can_obstacle_009",
    "t08_bottle_obstacle_001", "t08_bottle_obstacle_002", "t08_bottle_obstacle_003",
    "t08_bottle_obstacle_004", "t08_bottle_obstacle_005", "t07_original_001",
]

V3_FILES = [
    "foundation_vision_harness_V3/__init__.py",
    "foundation_vision_harness_V3/client.py",
    "foundation_vision_harness_V3/executor.py",
    "foundation_vision_harness_V3/protocol.py",
    "foundation_vision_harness_V3/recording.py",
    "foundation_vision_harness_V3/robot_guard.py",
    "foundation_vision_harness_V3/runner.py",
    "foundation_vision_harness_V3/telemetry.py",
    "foundation_vision_harness_V3/vision_tools.py",
]
SHARED = [
    "agent_speedup_v2_user_check_fragments.py",
    "agent_speedup_v2_user_check_routing.py",
    "fine_distance_planner.py",
    "agent_speedup_v2_client.py",
    "contact_skills.py",
    "action.py",
    "foundation_harness/robot_geometry.py",
]


def sha(path):
    if not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def nlines(path):
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as f:
        return f.read().count(b"\n")


roots = {}
for r in ALL_RUNS:
    roots["run:" + r] = f"{RUNS}/foundation_vision_harness_V3_{r}/source_at_launch/src/gpt_field"
roots["live"] = "/workspace/gpt_field/src/gpt_field"
roots["H1_standalone"] = "/workspace/agent_speedup_v2_obstacle_harness_100mm/src/gpt_field"
roots["H1_run_frozen"] = (
    f"{RUNS}/agent_speedup_v2_uc71_can_obstacle_transit100_t04_20261103_001/source_at_launch/src/gpt_field"
)

out = {"roots": roots, "files": {}, "exists": {}}
for name, root in roots.items():
    out["exists"][name] = os.path.isdir(root)
for rel in V3_FILES + SHARED:
    out["files"][rel] = {}
    for name, root in roots.items():
        p = os.path.join(root, rel)
        out["files"][rel][name] = {"sha256": sha(p), "lines": nlines(p)}

# group identical hashes per file
groups = {}
for rel, d in out["files"].items():
    g = {}
    for name, v in d.items():
        g.setdefault(v["sha256"], []).append(name)
    groups[rel] = {(k[:12] if k else "MISSING"): v for k, v in g.items()}
out["groups"] = groups

# whole-tree comparisons for the V3 runs: which .py files differ between revision reps
def tree(root):
    res = {}
    for dp, dn, fn in os.walk(root):
        dn[:] = [d for d in dn if d != "__pycache__"]
        for f in fn:
            p = os.path.join(dp, f)
            res[os.path.relpath(p, root)] = sha(p)
    return res


reps = {"r1": "t04_can_obstacle_001", "r2": "t04_can_obstacle_002", "r3": "t04_can_obstacle_003",
        "r4": "t04_can_obstacle_004"}
trees = {k: tree(roots["run:" + v]) for k, v in reps.items()}
trees["live"] = tree(roots["live"])
trees["H1_standalone"] = tree(roots["H1_standalone"])
if os.path.isdir(roots["H1_run_frozen"]):
    trees["H1_run_frozen"] = tree(roots["H1_run_frozen"])


def difft(a, b):
    ka, kb = set(trees[a]), set(trees[b])
    return {
        "only_in_" + a: sorted(ka - kb),
        "only_in_" + b: sorted(kb - ka),
        "changed": sorted(k for k in ka & kb if trees[a][k] != trees[b][k]),
        "n_common": len(ka & kb),
    }


out["tree_counts"] = {k: len(v) for k, v in trees.items()}
out["tree_diffs"] = {}
for a, b in [("r1", "r2"), ("r2", "r3"), ("r3", "r4"), ("r4", "live"), ("r1", "live")]:
    out["tree_diffs"][f"{a}->{b}"] = difft(a, b)
for a in ("r1", "r4", "live"):
    d = difft("H1_standalone", a)
    # only keep the changed list and counts (H1 package is a subset)
    out["tree_diffs"][f"H1_standalone->{a}"] = {
        "changed": d["changed"], "n_common": d["n_common"],
        "n_only_in_H1_standalone": len(d["only_in_H1_standalone"]),
        "only_in_H1_standalone": d["only_in_H1_standalone"][:40],
    }
if "H1_run_frozen" in trees:
    d = difft("H1_run_frozen", "H1_standalone")
    out["tree_diffs"]["H1_run_frozen->H1_standalone"] = {
        "changed": d["changed"], "n_common": d["n_common"],
        "n_only_in_H1_run_frozen": len(d["only_in_H1_run_frozen"]),
        "n_only_in_H1_standalone": len(d["only_in_H1_standalone"]),
    }
    d = difft("H1_run_frozen", "r1")
    out["tree_diffs"]["H1_run_frozen->r1"] = {
        "changed": d["changed"], "n_common": d["n_common"],
        "n_only_in_H1_run_frozen": len(d["only_in_H1_run_frozen"]),
        "n_only_in_r1": len(d["only_in_r1"]),
    }

# within-revision consistency across all runs of each revision (entire tree)
rev_runs = {
    "r1": ["t04_can_obstacle_001", "t04_can_obstacle_006", "t04_can_obstacle_008",
           "t08_bottle_obstacle_001", "t08_bottle_obstacle_004", "t07_original_001"],
    "r2": ["t04_can_obstacle_002", "t04_can_obstacle_009", "t08_bottle_obstacle_005"],
    "r3": ["t04_can_obstacle_003", "t04_can_obstacle_005", "t04_can_obstacle_007",
           "t08_bottle_obstacle_002", "t08_bottle_obstacle_003"],
    "r4": ["t04_can_obstacle_004"],
}
out["within_revision"] = {}
for rev, runs in rev_runs.items():
    base = tree(roots["run:" + runs[0]])
    res = {}
    for r in runs[1:]:
        t = tree(roots["run:" + r])
        ka, kb = set(base), set(t)
        res[r] = {
            "only_in_base": sorted(ka - kb), "only_in_this": sorted(kb - ka),
            "changed": sorted(k for k in ka & kb if base[k] != t[k]),
        }
    out["within_revision"][rev] = {"base": runs[0], "n_files": len(base), "others": res}

os.makedirs(f"{SCR}/results", exist_ok=True)
with open(f"{SCR}/results/v3_arch_plan_hashes.json", "w") as f:
    json.dump(out, f, indent=1, sort_keys=True)

print("exists:", json.dumps(out["exists"], indent=0))
print("tree_counts:", out["tree_counts"])
for rel, g in groups.items():
    print("\n", rel)
    for h, names in g.items():
        print("   ", h, names)
print("\nTREE DIFFS")
for k, v in out["tree_diffs"].items():
    print(k, json.dumps(v)[:1500])
print("\nWITHIN REVISION")
print(json.dumps(out["within_revision"], indent=0)[:3000])
