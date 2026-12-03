import json, collections
H = "/workspace/gpt_field/runs/agent_speedup_v2_uc71_can_obstacle_transit100_t04_20261103_001"
kinds = collections.Counter(); keysets = collections.defaultdict(collections.Counter); sizes = collections.defaultdict(int)
first = {}
with open(H + "/trial/trace.jsonl") as f:
    for i, line in enumerate(f):
        r = json.loads(line)
        k = r.get("event", r.get("type", r.get("kind")))
        kinds[k] += 1
        keysets[k][tuple(sorted(r.keys()))] += 1
        sizes[k] += len(line)
        if k not in first:
            first[k] = {kk: (vv if not isinstance(vv, (dict, list)) else (type(vv).__name__ + ":" + str(len(vv)) + ":" + (",".join(list(vv)[:25]) if isinstance(vv, dict) else ""))) for kk, vv in r.items()}
print(kinds)
for k in kinds:
    print("==", k, "bytes", sizes[k])
    for ks, n in keysets[k].items():
        print("    ", n, ks)
    print("    first:", json.dumps(first[k])[:1800])
