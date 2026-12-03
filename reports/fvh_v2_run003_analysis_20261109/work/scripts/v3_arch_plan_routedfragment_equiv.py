#!/usr/bin/env python3
"""Does V3's RoutedFragment (HoldingActionAdapter) dispatch a different action from H1's
FragmentSequencePrimitive (plain ActionAdapter + Primitive._refreshed) on the same input?
Runs the 346 recorded r1-r3 activations through the r1 frozen source. Read-only (-B)."""
import json, os, sys
os.environ["GPT_FIELD_USER_CHECK_TRANSIT_ACTION_M"] = "0.10"
sys.dont_write_bytecode = True
SCR = "/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003"
root = "/workspace/gpt_field/runs/foundation_vision_harness_V3_t04_can_obstacle_001/source_at_launch/src"
sys.path.insert(0, root)
from gpt_field.agent_speedup_v2_user_check_fragments import FragmentSequencePrimitive
from gpt_field.foundation_vision_harness_V3.executor import RoutedFragment
from gpt_field.contact_skills import StepView

class Obs:
    def __init__(self, state):
        self.state = state; self.prompt = "replay"; self.image = self.wrist_image = None

cases = json.load(open(f"{SCR}/results/v3_arch_plan_default_path_cases.json"))
n = same = both_done = diff = zero_rot = 0
diffs = []
for c in cases:
    if c.get("state") is None:
        continue
    view = StepView(Obs(c["state"]))
    a = FragmentSequencePrimitive(view, {"segments": [c["candidate"]]}, keep_gripper=c["gripper"], obstacle_map=c["obstacle_map"])
    b = RoutedFragment(view, c["candidate"], c["gripper"], c["obstacle_map"])
    n += 1
    if a.done or b.done:
        both_done += (a.done and b.done)
        if a.done != b.done:
            diffs.append((c["id"], "done mismatch"))
        continue
    x, y = a.next_action(view), b.next_action(view)
    zero_rot += (abs(x[3]) < 1e-8 and x[4] == 0 and x[5] == 0)
    if tuple(x) == tuple(y):
        same += 1
    else:
        diff += 1
        diffs.append((c["id"], x, y))
res = {"cases": n, "identical_first_action": same, "different": diff, "both_done_at_entry": both_done,
       "first_actions_with_refresh_only_rotation": zero_rot, "diffs": diffs[:5]}
json.dump(res, open(f"{SCR}/results/v3_arch_plan_routedfragment_equiv.json", "w"), indent=1)
print(json.dumps(res))
