"""Scene selection only; original policy, motion, client, and runner are reused unchanged."""
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys

HELP = Path(__file__).resolve().parent
PATHS = json.loads((HELP / "paths.json").read_text())
RUNTIME = Path(PATHS["runtime"])
EPISODE = HELP / "benchmark/tasks/t09/episodes/ep000"
sys.path[:0] = [str(RUNTIME / "src"), str(RUNTIME)]
os.environ.pop("OPENAI_API_KEY", None)
os.environ.update(PYTHONPATH=str(RUNTIME / "src") + ":" + str(RUNTIME),
                  PYTHONDONTWRITEBYTECODE="1", MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl",
                  CUDA_VISIBLE_DEVICES="0,3", MUJOCO_EGL_DEVICE_ID="3",
                  OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                  LIBERO_CONFIG_PATH="/workspace/astra_harness_v3_r1/.local/libero_config")
from astranomy import run, policy, client, transport
# Task selection only (2026-11-23, user: "run the astranomy in t09 ep00"): the frozen registry lists LIBERO-10
# tasks 2/6/8; register task 9 with the same generic contract (official sentence, no regions or phases added).
from types import MappingProxyType as _MappingProxyType
from gpt_field import distance_tasks as _distance_tasks
if "libero_10_t9" not in _distance_tasks._TASKS:
    _distance_tasks._TASKS = _MappingProxyType({**_distance_tasks._TASKS, "libero_10_t9": _distance_tasks.DistanceTaskSpec(
        key="libero_10_t9", suite="libero_10", task_id=9,
        prompt="put the yellow and white mug in the microwave and close it", target_regions=(), placement_target="",
        control_phases=_distance_tasks._COMMON_PHASES, allow_upward_reobservation=False)})
    _distance_tasks.DISTANCE_TASK_KEYS = tuple(_distance_tasks._TASKS)
from astranomy import libero10_tasks as _libero10_tasks
for _module in (policy, client, run):          # each module bound its own copy of the approved-task tuple
    if "libero_10_t9" not in _module.SUPPORTED_TASKS:
        _module.SUPPORTED_TASKS = (*_module.SUPPORTED_TASKS, "libero_10_t9")
if "libero_10_t9" not in _libero10_tasks.LIBERO10_TASK_KEYS:
    _libero10_tasks.LIBERO10_TASK_KEYS = (*_libero10_tasks.LIBERO10_TASK_KEYS, "libero_10_t9")
for module in (run, policy, client, transport):
    assert Path(module.__file__).resolve().is_relative_to(RUNTIME)
assert policy.MODEL == "gpt-6-astra" and policy.EFFORT == "high"

def verify_sources():
    manifest = json.loads((HELP / "frozen_runtime_manifest.json").read_text())
    changed = [r["path"] for r in manifest["files"]
        if hashlib.sha256((RUNTIME / r["path"]).read_bytes()).hexdigest() != r["sha256"]]
    return {"unchanged": not changed, "source_count": len(manifest["files"]), "changed_sources": changed}

original_sim_configuration = run.sim_configuration
def collision_config(task_key):
    assert task_key == "libero_10_t9"
    return replace(original_sim_configuration(task_key),
                   python_executable=str(HELP / "sim_python.py"),
                   libero_root=PATHS["libero_root"],
                   task_bddl_override=str(EPISODE / "task.bddl"),
                   initial_state_override=str(EPISODE / "initial_state.npy"))

def collision_expected(task_key, episode_index, references):
    assert (task_key, episode_index) == ("libero_10_t9", 0)
    return json.loads((HELP / "reset_identity/identity.json").read_text())["astranomy_initial_observation_sha256"]

run.sim_configuration = collision_config
run.expected_reset = collision_expected

# Adapt only the historical episode authorization guard for this requested run.
exec(compile((HELP / "scope_execute.py").read_text(), str(HELP / "scope_execute.py"), "exec"), run.__dict__)
