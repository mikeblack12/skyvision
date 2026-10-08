#!/usr/bin/env bash
# SkyVision vs PX4 + Gazebo (Docker) with QGroundControl watching.
#
# Does, in order:
#   1. exports the virtual forest as a Gazebo world (same trees SkyVision "sees")
#   2. xhost +local:docker            (lets the container open the Gazebo window)
#   3. docker run px4io/px4-sitl-gazebo with your X11/host-network settings,
#      mounting the forest world when the image's world folder can be found
#   4. flatpak run org.mavlink.qgroundcontrol  (auto-connects on UDP 14550)
#   5. flies 4 missions over MAVLink/UDP 14540 (PX4 offboard API):
#        outbound, return, depth blackout (outbound), companion crash (return)
#   6. writes plots/CSV/JSON to sitl_results/ and stops the container
#
# Usage (from the repo root):
#   pip install -r sim/px4/requirements-sim.txt
#   ./sim/px4/run_gazebo_qgc.sh
# Options via environment: DOCKER="docker" (default "sudo docker"),
#   PX4_SIM_MODEL=gz_x500, TREES=30, SEED=2, OUT=sitl_results, NO_QGC=1, KEEP=1
set -euo pipefail
cd "$(dirname "$0")/../.."

DOCKER=${DOCKER:-"sudo docker"}
IMAGE=${IMAGE:-px4io/px4-sitl-gazebo:latest}
MODEL=${PX4_SIM_MODEL:-gz_x500}
TREES=${TREES:-30}
SEED=${SEED:-2}
OUT=${OUT:-sitl_results}
NAME=skyvision-px4
mkdir -p "$OUT"

echo "== 1/6 Exporting virtual forest ($TREES trees, seed $SEED) as a Gazebo world"
python3 sim/px4_sitl_mission.py --export-sdf "$OUT/skyvision_forest.sdf" --trees "$TREES" --seed "$SEED"

echo "== 2/6 Allowing local docker containers to use the X display"
xhost +local:docker

echo "== 3/6 Starting PX4 SITL + Gazebo ($IMAGE, model $MODEL)"
$DOCKER pull "$IMAGE" >/dev/null || true
WORLDS=$($DOCKER run --rm --entrypoint sh "$IMAGE" -c \
  'f=$(find / -path "*gz/worlds/default.sdf" -not -path "/proc/*" 2>/dev/null | head -1); [ -n "$f" ] && dirname "$f"' || true)
WORLD_ARGS=()
if [[ -n "${WORLDS}" ]]; then
  echo "   image world folder: $WORLDS -> mounting skyvision_forest.sdf (trees visible in Gazebo)"
  WORLD_ARGS=(-e PX4_GZ_WORLD=skyvision_forest -v "$PWD/$OUT/skyvision_forest.sdf:$WORLDS/skyvision_forest.sdf:ro")
else
  echo "   WARNING: could not find the image's world folder; using its default world."
  echo "            The trees still exist for SkyVision (virtual sensor) but are not drawn in Gazebo."
fi
$DOCKER rm -f "$NAME" >/dev/null 2>&1 || true
# NOTE: with --network host, "-p 14550:14550/udp" is ignored by Docker (ports are already the host's), so it is omitted.
$DOCKER run -d --name "$NAME" \
  --env=DISPLAY \
  --volume=/tmp/.X11-unix:/tmp/.X11-unix:rw \
  --network host \
  -e PX4_SIM_MODEL="$MODEL" \
  ${WORLD_ARGS[@]+"${WORLD_ARGS[@]}"} \
  "$IMAGE" >/dev/null

cleanup() {
  if [[ -z "${KEEP:-}" ]]; then
    echo "== stopping $NAME (set KEEP=1 to leave it running)"
    $DOCKER rm -f "$NAME" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

echo -n "   waiting for PX4 to report 'Ready for takeoff'"
for i in $(seq 1 120); do
  if $DOCKER logs "$NAME" 2>&1 | grep -q "Ready for takeoff"; then echo " ok"; break; fi
  if ! $DOCKER ps -q -f name="^${NAME}$" | grep -q .; then
    echo; echo "container exited:"; $DOCKER logs "$NAME" 2>&1 | tail -30; exit 1
  fi
  echo -n "."; sleep 2
done

if [[ -z "${NO_QGC:-}" ]]; then
  echo "== 4/6 Launching QGroundControl (watch the map / flight modes)"
  (flatpak run org.mavlink.qgroundcontrol >/dev/null 2>&1 &) || echo "   QGC launch failed; start it manually"
  sleep 8
fi

echo "== 5/6 Flying missions (PX4 offboard on udp 14540)"
COMMON=(--anchor origin --trees "$TREES" --seed "$SEED" --out "$OUT")
run_mission() {
  local label=$1; shift
  echo "---- $label"
  python3 sim/px4_sitl_mission.py "${COMMON[@]}" "$@" | tee "$OUT/$label.log" | \
    grep -E "autonomy engaged|FAULT|left OFFBOARD|goal reached|COLLISION|\"reached\"|\"collided\"|min_clearance|failsafe_after|landed"
  sleep 3
}
run_mission outbound
run_mission return
run_mission depth_blackout --fault depth_blackout
run_mission companion_loss --fault companion_loss

echo "== 6/6 Done. Results in $OUT/ (px4_*.png plots, *.csv traces, *.json summaries)"
echo "   PX4 flight logs (.ulg) are inside the container; copy them before it stops, e.g.:"
echo "   $DOCKER cp $NAME:/root/.ros/ ./px4_logs 2>/dev/null || $DOCKER exec $NAME find / -name '*.ulg' 2>/dev/null | head"
