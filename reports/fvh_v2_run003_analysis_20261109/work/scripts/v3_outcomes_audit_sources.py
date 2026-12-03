"""Hash the frozen source trees of the 15 V3 runs; report which files differ between runs and the declared revision."""
import hashlib, json, os, sys, collections, difflib
RUNS_DIR = "/workspace/gpt_field/runs"
NAMES = ["t04_can_obstacle_%03d" % i for i in range(1, 10)] + ["t08_bottle_obstacle_%03d" % i for i in range(1, 6)] + ["t07_original_001"]
OUT = "/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/results/v3_outcomes_audit_sources.json"

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

trees = {}
for n in NAMES:
    root = f"{RUNS_DIR}/foundation_vision_harness_V3_{n}/source_at_launch"
    t = {}
    for d, _, fs in os.walk(root):
        for f in fs:
            if f.endswith(".pyc"):
                continue
            p = os.path.join(d, f)
            t[os.path.relpath(p, root)] = sha(p)
    trees[n] = t

allfiles = sorted(set().union(*[set(t) for t in trees.values()]))
varying = {}
for f in allfiles:
    hs = {n: trees[n].get(f) for n in NAMES}
    if len(set(hs.values())) > 1:
        varying[f] = hs
print("files per run:", {n: len(t) for n, t in trees.items()})
print("varying files:", len(varying))
for f, hs in varying.items():
    groups = collections.defaultdict(list)
    for n, h in hs.items():
        groups[(h or "MISSING")[:10]].append(n)
    print(f)
    for h, ns in groups.items():
        print("    ", h, ns)
# tree signature per run
sig = {}
for n in NAMES:
    h = hashlib.sha256(json.dumps(trees[n], sort_keys=True).encode()).hexdigest()[:12]
    sig[n] = h
groups = collections.defaultdict(list)
for n, h in sig.items():
    groups[h].append(n)
print("tree signatures:")
for h, ns in groups.items():
    print("   ", h, ns)
json.dump({"varying": varying, "tree_signature": sig}, open(OUT, "w"), indent=1)
