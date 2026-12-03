#!/bin/bash
set -euo pipefail
export WORKSPACE=/workspace
. /opt/supervisor-scripts/utils/environment.sh
. /opt/supervisor-scripts/utils/logging.sh /workspace/gpt_field/astranomy/launch/libero10_collision_t02_ep001_20261113T024100Z/worker.log
export PATH=/opt/nvm/versions/node/v24.20.0/bin:"$PATH"
command -v codex >/dev/null
command -v node >/dev/null
cd /workspace/gpt_field/astranomy/launch/libero10_collision_t02_ep001_20261113T024100Z
exec /workspace/gpt_field/.venv/bin/python -u /workspace/gpt_field/astranomy/launch/libero10_collision_t02_ep001_20261113T024100Z/launch.py
