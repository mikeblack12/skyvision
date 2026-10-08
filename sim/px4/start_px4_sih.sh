#!/usr/bin/env bash
# Start PX4 SITL headless with the built-in SIH physics (no Gazebo / no GPU).
#   PX4_DIR=~/PX4-Autopilot ./sim/px4/start_px4_sih.sh          (build first: make px4_sitl_default)
set -euo pipefail
PX4_DIR=${PX4_DIR:-$HOME/PX4-Autopilot}
B="$PX4_DIR/build/px4_sitl_default"
LOG=${LOG:-/tmp/px4_sih.log}
pkill -x px4 2>/dev/null || true; sleep 1
rm -rf "$B/rootfs" && mkdir -p "$B/rootfs" && cd "$B/rootfs"
PX4_SYS_AUTOSTART=10040 PX4_SIMULATOR=sihsim HEADLESS=1 nohup ../bin/px4 -d ../etc > "$LOG" 2>&1 &
for i in $(seq 1 60); do grep -q "Ready for takeoff" "$LOG" && { echo "PX4 SIH ready (log: $LOG)"; exit 0; }; sleep 1; done
echo "PX4 did not become ready; see $LOG"; exit 1
