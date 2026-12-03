#!/usr/bin/env python3
"""Worker: run recorded fragment activations through ONE frozen source root's shared modules
with H1's call signature (no V3 keyword arguments), and dump the results.
usage: python -I -B v3_arch_plan_default_path_worker.py <src_root> <cases.json> <out.json>
Nothing is written under the source root (bytecode disabled)."""
import json
import os
import sys

os.environ["GPT_FIELD_USER_CHECK_TRANSIT_ACTION_M"] = "0.10"
sys.dont_write_bytecode = True
root, cases_path, out_path = sys.argv[1:4]
sys.path.insert(0, root)
from gpt_field.agent_speedup_v2_user_check_fragments import (  # noqa: E402
    FragmentSequencePrimitive, validate_execution, fragment_capabilities, PROFILES, MAX_SEGMENTS,
    MAX_SEGMENT_STEPS, MAX_EXECUTION_STEPS, STALL_WINDOW_STEPS, STALL_MIN_STEPS, STALL_PROGRESS_M,
    MIN_GRIPPER_STEPS, ARRIVAL_STABLE_SAMPLES, GAP_STABLE_SAMPLES, GAP_STABLE_RANGE_MM, GAP_RISE_YIELD_MM,
    GAP_RISE_SAMPLES)
from gpt_field.agent_speedup_v2_user_check_routing import GRID_SPACING_M, DETOUR_MARGIN_M, MAX_PATH_PREFIXES  # noqa: E402
from gpt_field.contact_skills import StepView  # noqa: E402
import gpt_field  # noqa: E402


class Obs:
    def __init__(self, state):
        self.state = state
        self.prompt = "replay"
        self.image = self.wrist_image = None


def strip(o):
    """Drop wall-clock fields so two roots can be compared byte for byte."""
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if k not in ("planning_s",)}
    if isinstance(o, list):
        return [strip(v) for v in o]
    return o


cases = json.load(open(cases_path))
res = []
for c in cases:
    row = {"id": c["id"]}
    try:
        row["validated"] = validate_execution({"segments": [c["candidate"]]})
    except Exception as exc:  # noqa
        row["validated"] = {"error": f"{type(exc).__name__}: {exc}"}
    if c.get("state") is not None and "error" not in row["validated"]:
        try:
            view = StepView(Obs(c["state"]))
            prim = FragmentSequencePrimitive(view, {"segments": [c["candidate"]]}, keep_gripper=c["gripper"],
                                             obstacle_map=c["obstacle_map"])
            row["done"] = prim.done
            row["progress"] = strip(prim.progress())
            if prim.done:
                row["outcome"] = strip(prim.outcome())
            else:
                row["action"] = list(prim.next_action(view))
        except Exception as exc:  # noqa
            row["primitive_error"] = f"{type(exc).__name__}: {exc}"
    res.append(row)

constants = {"PROFILES": PROFILES, "MAX_SEGMENTS": MAX_SEGMENTS, "MAX_SEGMENT_STEPS": MAX_SEGMENT_STEPS,
             "MAX_EXECUTION_STEPS": MAX_EXECUTION_STEPS, "STALL_WINDOW_STEPS": STALL_WINDOW_STEPS,
             "STALL_MIN_STEPS": STALL_MIN_STEPS, "STALL_PROGRESS_M": STALL_PROGRESS_M,
             "MIN_GRIPPER_STEPS": MIN_GRIPPER_STEPS, "ARRIVAL_STABLE_SAMPLES": ARRIVAL_STABLE_SAMPLES,
             "GAP_STABLE_SAMPLES": GAP_STABLE_SAMPLES, "GAP_STABLE_RANGE_MM": GAP_STABLE_RANGE_MM,
             "GAP_RISE_YIELD_MM": GAP_RISE_YIELD_MM, "GAP_RISE_SAMPLES": GAP_RISE_SAMPLES,
             "GRID_SPACING_M": GRID_SPACING_M, "DETOUR_MARGIN_M": DETOUR_MARGIN_M,
             "MAX_PATH_PREFIXES": MAX_PATH_PREFIXES, "capabilities": fragment_capabilities()}
json.dump({"root": root, "package_file": gpt_field.__file__, "constants": constants, "results": res},
          open(out_path, "w"))
print("wrote", out_path, len(res))
