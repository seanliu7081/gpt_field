#!/workspace/astra_harness_v3_r1/runs/libero10_collision_t00_medium_20261115T162521Z_control/runtime_sim/bin/python
"""Run-local collision scene/recording adapter; frozen Astranomy policy is unchanged."""
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys
import time

HELP = Path(__file__).resolve().parent
PATHS = json.loads((HELP / "paths.json").read_text())
RUNTIME = Path(PATHS["runtime"])
BENCHMARK = HELP / "benchmark"
EPISODE = BENCHMARK / "tasks/t09/episodes/ep000"
MODULE = "astranomy.libero10_worker"

def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)

def main():
    arguments = sys.argv[1:]
    if "-m" not in arguments or arguments[arguments.index("-m") + 1] != MODULE:
        os.execv(PATHS["sim_python"], [PATHS["sim_python"], *arguments])
    module_index = arguments.index("-m")
    sys.path[:0] = [str(RUNTIME / "src"), str(RUNTIME), str(BENCHMARK)]
    saved = os.dup(sys.stdout.fileno())
    try:
        sys.stdout.flush()
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        from astranomy import libero10_worker as worker_module
        from libero10_collision.runtime import read_episode, obs_hash
        from libero10_collision.collision import SceneCollisionMonitor
        _, manifest = read_episode("t09", 0, benchmark_root=BENCHMARK, verify=True)
    finally:
        sys.stdout.flush()
        os.dup2(saved, sys.stdout.fileno())
        os.close(saved)
    output = Path(os.environ.get("ASTRANOMY_COLLISION_OUTPUT_DIR", PATHS["run"]))
    original_validate = worker_module.validate_config
    original_worker = worker_module.V2LiberoWorker

    def validate_config(config):
        original_validate(replace(config, task_bddl_override=None, initial_state_override=None))
        if config.seed != manifest["seed"] or config.settle_steps != manifest["settle_steps"]:
            raise ValueError("Benchmark seed/settling mismatch")
        for configured, name in ((config.task_bddl_override, "task.bddl"),
                                  (config.initial_state_override, "initial_state.npy")):
            if configured is None or hashlib.sha256(Path(configured).read_bytes()).hexdigest() != manifest["artifact_sha256"][name]:
                raise ValueError("Benchmark input mismatch: " + name)
        return config

    class BenchmarkWorker(original_worker):
        def __init__(self, config, monitor_options=None):
            self._benchmark_monitor = None
            self._benchmark_reset = None
            self._in_reset = False
            self._benchmark_started = None
            super().__init__(config, monitor_options)
            from libero10_collision.assets import register_scaled_asset
            register_scaled_asset(json.loads((EPISODE / "obstacle_asset.json").read_text()))

        def _response(self, obs):
            response = super()._response(obs)
            if self._in_reset:
                actual = obs_hash(obs)
                self._benchmark_reset = {
                    "benchmark": "Libero10-Collision", "task": "t09", "episode_id": 0,
                    "raw_observation_sha256": actual,
                    "published_raw_observation_sha256": manifest["initial_observation_sha256"],
                    "published_raw_observation_matches": actual == manifest["initial_observation_sha256"],
                    "seed": manifest["seed"], "settle_steps": manifest["settle_steps"],
                    "artifact_sha256": manifest["artifact_sha256"],
                    "captured_from": "original cached reset observation before evaluator refresh",
                    "policy_preprocessing": "unchanged frozen Astranomy serialization and upright RGB"
                }
            return response

        def reset(self, task_id, episode_index):
            if (task_id, episode_index) != (9, 0):
                raise ValueError("This adapter is for t09 ep000 only")
            if self._benchmark_monitor is not None:
                self._benchmark_monitor.detach()
            self._in_reset = True
            try:
                response = super().reset(task_id, episode_index)
            finally:
                self._in_reset = False
            if self._benchmark_reset is None or not self._benchmark_reset["published_raw_observation_matches"]:
                raise ValueError("Published benchmark reset hash mismatch")
            write(output / "benchmark_reset_identity.json", self._benchmark_reset)
            self._benchmark_monitor = SceneCollisionMonitor(self.env).attach()
            self._benchmark_started = time.monotonic()
            self._record(False)
            return response

        def _record(self, terminal):
            if self._benchmark_monitor is None:
                return
            result = self._benchmark_monitor.result(
                raw_goal_success=bool(self.status.get("libero_success", self.status.get("success", False))))
            result.update(benchmark="Libero10-Collision", task="t09", episode_id=0,
                control_steps=self.status.get("steps", 0), record_only=True, policy_feedback=False,
                terminal=terminal, simulator_elapsed_s=time.monotonic()-self._benchmark_started,
                archived_policy="astranomy_codex_agentic/libero10_high_001",
                adapter_path=str(Path(__file__).resolve()),
                adapter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
            write(output / ("benchmark_result.json" if terminal else "benchmark_progress.json"), result)

        def step(self, action):
            response = super().step(action)
            self._benchmark_monitor.sample_endpoint(refresh=False)
            if self.status.get("steps", 0) % 5 == 0 or self.status.get("terminated"):
                self._record(False)
            return response

        def close(self):
            try:
                self._record(True)
            finally:
                if self._benchmark_monitor is not None:
                    self._benchmark_monitor.detach()
                    self._benchmark_monitor = None
                super().close()

    exec(compile((HELP / "scope_serve.py").read_text(), str(HELP / "scope_serve.py"), "exec"), worker_module.__dict__)
    worker_module.validate_config = validate_config
    worker_module.V2LiberoWorker = BenchmarkWorker
    sys.argv = [MODULE, *arguments[module_index + 2:]]
    return worker_module.main()

if __name__ == "__main__":
    raise SystemExit(main())
