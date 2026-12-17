#!/bin/zsh
# Clip Studio in one command: mount the work/ share if needed, start the viewer server, open the page.
#
#   scripts/clip_studio.sh          # start (or just reopen the page if it is already running)
#   scripts/clip_studio.sh stop     # stop the viewer server this script started
#   scripts/clip_studio.sh status
#
# Settings come from the environment or from .clip_studio.env in the repo root (not committed):
#   CLIP_STUDIO_SMB=smb://user@server/share   # share to mount when CLIP_STUDIO_WORK is missing
#   CLIP_STUDIO_WORK=/Volumes/share/work      # default /Volumes/badminton/work
#   CLIP_STUDIO_PORT=8778
# Without CLIP_STUDIO_SMB and without the mounted share, it uses the repo's own work/.
# The share password is taken from the macOS keychain (asked once by Finder if not saved).
set -eu

REPO=${0:A:h:h}
[[ -f "$REPO/.clip_studio.env" ]] && source "$REPO/.clip_studio.env"
WORK=${CLIP_STUDIO_WORK:-/Volumes/badminton/work}
PORT=${CLIP_STUDIO_PORT:-8778}
STATE=${TMPDIR:-/tmp}/clip_studio.$PORT
URL="http://127.0.0.1:$PORT/sim/viewer/clip_studio.html"

running() { [[ -f "$STATE.pid" ]] && kill -0 "$(<"$STATE.pid")" 2>/dev/null; }
answering() { curl -s -o /dev/null --max-time 2 "http://127.0.0.1:$PORT/sim/viewer/clip_studio.html"; }

case ${1:-start} in
  stop)
    if running; then
      kill "$(<"$STATE.pid")" && rm -f "$STATE.pid" && echo "stopped (port $PORT)"
    else
      rm -f "$STATE.pid"; echo "not running from this script (port $PORT)"
    fi
    exit 0 ;;
  status)
    if running; then echo "running: pid $(<"$STATE.pid"), $URL, log $STATE.log"; else echo "not running"; fi
    exit 0 ;;
  start) ;;
  *) echo "usage: $0 [start|stop|status]" >&2; exit 2 ;;
esac

# 1. the work/ share
WORK_ARGS=()
if [[ ! -d "$WORK" && -n "${CLIP_STUDIO_SMB:-}" ]]; then
  echo "mounting $CLIP_STUDIO_SMB ..."
  osascript -e "mount volume \"$CLIP_STUDIO_SMB\"" >/dev/null
  for _ in {1..30}; do [[ -d "$WORK" ]] && break; sleep 1; done
fi
if [[ -d "$WORK" ]]; then
  WORK_ARGS=(--work "$WORK")
elif [[ -n "${CLIP_STUDIO_SMB:-}" ]]; then
  echo "error: $WORK not found after mounting $CLIP_STUDIO_SMB" >&2; exit 1
else
  echo "note: $WORK not found and CLIP_STUDIO_SMB not set; using $REPO/work"
fi

# 2. the viewer server (left alone if something already answers on the port)
if ! answering; then
  nohup python3 -u "$REPO/scripts/serve_viewer.py" --port "$PORT" "${WORK_ARGS[@]}" > "$STATE.log" 2>&1 &
  echo $! > "$STATE.pid"
  for _ in {1..20}; do answering && break; sleep 0.5; done
  answering || { echo "error: viewer did not start; see $STATE.log" >&2; cat "$STATE.log" >&2; exit 1; }
  echo "viewer started (pid $(<"$STATE.pid"), log $STATE.log)"
else
  echo "viewer already running on port $PORT"
fi

# 3. the page
open "$URL"
