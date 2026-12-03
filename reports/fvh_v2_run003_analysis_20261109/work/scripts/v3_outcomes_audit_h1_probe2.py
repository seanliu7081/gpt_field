import json, sys
sys.path.insert(0, "/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/scripts")
from v3_outcomes_audit_schema import show
H = "/workspace/gpt_field/runs/agent_speedup_v2_uc71_can_obstacle_transit100_t04_20261103_001"
want_action_steps = {60}
want_feedback_steps = {60}
with open(H + "/trial/trace.jsonl") as f:
    for line in f:
        if line.startswith('{"event": "action"') or line.startswith('{"event":"action"'):
            r = json.loads(line)
            if r["step"] in want_action_steps:
                d = r["diagnostics"]
                slim = {k: v for k, v in d.items() if k not in ("history_stats", "agent_belief", "observers", "parts_uv")}
                print("=== action row step", r["step"], "decision_latency_s", r["decision_latency_s"])
                show(slim, maxdepth=4)
        elif line.startswith('{"event": "feedback"') or line.startswith('{"event":"feedback"'):
            r = json.loads(line)
            if r["step"] in want_feedback_steps:
                print("=== feedback row step", r["step"])
                show(r["feedback"], maxdepth=4)
                break
