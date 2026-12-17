#!/bin/bash
# Start a RENDERING CARLA 1.0 server (GPU job, carla10 image) on <port>, wait until it answers, write its PID to
# runs/render_server_<host>_<port>.pid. That pid is the wrapper (CarlaUnreal.sh): killing it alone orphans the server,
# which keeps the port (29 Nov: three servers on one port), and the server ignores SIGTERM for a while. Stop it as
# gates/worker.sh restart_server does: P=$(cat <pid file>); pkill -P $P; kill $P; then kill -9 the shipping binary's
# pid if it still runs (ps -eo pid,args | grep -- -carla-rpc-port=<port>).
P="${1:-2000}"
cd "$(dirname "$(dirname "$(realpath "$0")")")"; mkdir -p runs
root="${CARLA_ROOT:-/workspace}"
server="$root/CarlaUnreal.sh"
if [[ ! -x "$server" ]]; then
    echo "CARLA server launcher not found: $server" >&2
    exit 1
fi
if [[ -z "${XDG_RUNTIME_DIR:-}" ]]; then
    XDG_RUNTIME_DIR=$(mktemp -d "${TMPDIR:-/tmp}/tail2drive-xdg.XXXXXXXX") || exit 1
    export XDG_RUNTIME_DIR
fi
# CB_NULLRHI=1: no rendering at all (CPU nodes): gates only, no cameras, no walker gestures on camera
if [ "${CB_NULLRHI:-0}" = 1 ]; then MODE=-nullrhi; else MODE=-RenderOffScreen; fi
"$server" "$MODE" -nosound -carla-rpc-port="${P}" > "runs/render_server_${HOSTNAME}_${P}.log" 2>&1 &
server_pid=$!
echo "$server_pid" > "runs/render_server_${HOSTNAME}_${P}.pid"
for i in $(seq 1 150); do
    if ! kill -0 "$server_pid" 2>/dev/null; then
        echo "CARLA exited before opening port ${P}. See runs/render_server_${HOSTNAME}_${P}.log" >&2
        exit 1
    fi
    python3 -c "import carla,sys; c=carla.Client('localhost',int(sys.argv[1])); c.set_timeout(5); c.get_server_version()" "${P}" 2>/dev/null && { echo "server up on ${P}"; exit 0; }
    sleep 2
done
echo "server did not answer on ${P}"; exit 1
