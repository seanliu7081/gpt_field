"""One benchmark reset/geometry verification; no credentials or model requests."""
from dataclasses import asdict
import json
import os
from pathlib import Path
from adapter import HELP, run, collision_config, policy, verify_sources
output = HELP / "reset_identity"
os.environ["ASTRANOMY_COLLISION_OUTPUT_DIR"] = str(output)
assert verify_sources()["unchanged"]
sim = run.CalibratedSimProcess(collision_config("libero_10_t9"))
try:
    sim.start()
    obs = sim.reset(9, 0)
    geometry = sim.geometry()
    request = run.model_request(obs, 0, geometry)
    assert set(request) == {"external_image", "wrist_image", "robot_state", "joint_positions", "geometry", "step"}
    assert len(request["joint_positions"]) == 7
    assert sim.status["steps"] == 0 and not sim.status["terminated"]
    identity = {"task": "t09", "episode": 0, "model_requests": 0, "post_settle_actions": 0,
                "astranomy_initial_observation_sha256": run.initial_identity(obs),
                "published_raw_reset_matched": json.loads((output / "benchmark_reset_identity.json").read_text())["published_raw_observation_matches"]}
    (output / "initial_observation.json").write_text(json.dumps(obs.to_dict()))
    (output / "geometry.json").write_text(json.dumps(geometry, indent=2))
    (output / "simulator.json").write_text(json.dumps(sim.metadata, indent=2))
    (output / "identity.json").write_text(json.dumps(identity, indent=2)+"\n")
    (HELP / "policy_prompt.txt").write_text(policy.policy_instructions("libero_10_t9"))
    (HELP / "preflight.json").write_text(json.dumps({
        "model_calls": 0, "framework": "astranomy_codex_agentic", "model": policy.MODEL,
        "reasoning_effort": policy.EFFORT, "task": "libero_10_t9", "episode": 0,
        "simulator": asdict(collision_config("libero_10_t9")),
        "source_audit": verify_sources(), "reset": identity,
        "success_rule": "stop on first raw LIBERO success",
        "external_caps": {"attempted_model_calls_exceed": 200, "control_seconds": 2000, "launch_wall_backstop_seconds": 3000}
    }, indent=2)+"\n")
    print(json.dumps(identity, indent=2))
finally:
    sim.close()
