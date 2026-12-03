import json, sys, collections
sys.path.insert(0, '/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/scripts')
from v3_failures_contacts_skel import skel
path = sys.argv[1]
kinds = collections.Counter(); first = {}
with open(path) as f:
    for i, line in enumerate(f):
        d = json.loads(line)
        k = d.get('event')
        kinds[k] += 1
        if k not in first:
            first[k] = (i, d)
print(kinds)
for k, (i, d) in first.items():
    print('=== first', k, 'row', i)
    print(skel(d, maxdepth=8, maxlist=3, maxstr=300))
