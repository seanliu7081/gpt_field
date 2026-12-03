import json, sys
sys.path.insert(0, "/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/scripts")
from v3_outcomes_audit_schema import show
path = sys.argv[1]
want = set(int(x) for x in sys.argv[2].split(","))
depth = int(sys.argv[3]) if len(sys.argv) > 3 else 6
with open(path) as f:
    for i, line in enumerate(f):
        if i in want:
            r = json.loads(line)
            # strip evaluator collision detail to stay small
            if "evaluator" in r and isinstance(r["evaluator"], dict):
                c = r["evaluator"].get("collision")
                if isinstance(c, dict):
                    r["evaluator"]["collision"] = {"counts": c.get("counts"), "detected": c.get("detected")}
            print("=== row", i)
            show(r, maxdepth=depth)
