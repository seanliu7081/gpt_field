"""Launch one fresh user-authorized Astranomy collision episode."""
import json
import os
from pathlib import Path
import time
HELP = Path(__file__).resolve().parent
PATHS = json.loads((HELP / "paths.json").read_text())

output = Path(PATHS["run"])
assert not output.exists(), "Fresh episode only; no automatic retry"
metadata = {"pid": os.getpid(), "starttime": int(Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19]),
            "pgid": os.getpgid(0), "session_id": os.getsid(0),
            "launched_monotonic": time.monotonic(), "launched_at_unix_s": time.time(),
            "run": str(output), "managed_by": "private_supervisor"}
(HELP / "process.json").write_text(json.dumps(metadata, indent=2)+"\n")
from adapter import run, verify_sources
from gpt_field.chatgpt_auth import SubscriptionCredentials
assert verify_sources()["unchanged"]
os.environ["ASTRANOMY_COLLISION_OUTPUT_DIR"] = str(output)
credentials = SubscriptionCredentials(store_dir=Path(PATHS["project"]) / ".private/chatgpt_plan")
result = None
try:
    result = run.execute(output, task_key="libero_10_t9", episode_index=0,
                         token_provider=credentials.access_token, video=True)
finally:
    audit = verify_sources()
    if output.exists():
        (output / "terminal_source_audit.json").write_text(json.dumps(audit, indent=2)+"\n")
        (output / "launch_timing.json").write_text(json.dumps({
            "total_launch_wall_seconds": time.monotonic()-metadata["launched_monotonic"],
            "launched_at_unix_s": metadata["launched_at_unix_s"],
            "finished_at_unix_s": time.time()
        }, indent=2)+"\n")
raise SystemExit(0 if result and result["evaluation_completed"] else 3)
