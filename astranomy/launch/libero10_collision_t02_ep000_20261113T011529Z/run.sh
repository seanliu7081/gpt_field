#!/bin/bash
set -euo pipefail
export WORKSPACE=/workspace
. /opt/supervisor-scripts/utils/environment.sh
. /opt/supervisor-scripts/utils/logging.sh /workspace/gpt_field/astranomy/launch/libero10_collision_t02_ep000_20261113T011529Z/worker.log
cd /workspace/gpt_field/astranomy/launch/libero10_collision_t02_ep000_20261113T011529Z
exec /workspace/gpt_field/.venv/bin/python -u /workspace/gpt_field/astranomy/launch/libero10_collision_t02_ep000_20261113T011529Z/launch.py
