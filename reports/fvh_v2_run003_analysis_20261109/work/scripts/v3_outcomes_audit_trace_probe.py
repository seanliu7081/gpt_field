import json, sys, collections
path = sys.argv[1]
kinds = collections.Counter()
keysets = collections.Counter()
rows = []
with open(path) as f:
    for i, line in enumerate(f):
        r = json.loads(line)
        rows.append(r)
        k = r.get("kind", r.get("type", r.get("event")))
        kinds[k] += 1
        keysets[tuple(sorted(r.keys()))] += 1
print("rows", len(rows))
print("kinds", kinds)
for ks, n in keysets.most_common():
    print(n, ks)
