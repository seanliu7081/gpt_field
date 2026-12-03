import json, sys
sys.path.insert(0, '/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/scripts')
from v3_failures_contacts_skel import skel
path = sys.argv[1]; rows = [int(x) for x in sys.argv[2].split(',')]
drop = sys.argv[3].split(',') if len(sys.argv) > 3 else []
with open(path) as f:
    for i, line in enumerate(f):
        if i in rows:
            d = json.loads(line)
            for k in drop:
                cur = d
                parts = k.split('.')
                try:
                    for p in parts[:-1]:
                        cur = cur[p]
                    cur.pop(parts[-1], None)
                except Exception:
                    pass
            print('ROW', i); print(skel(d, maxdepth=9, maxlist=4, maxstr=200))
