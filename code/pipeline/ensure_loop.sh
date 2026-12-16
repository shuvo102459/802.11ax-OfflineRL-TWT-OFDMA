#!/bin/bash
# =============================================================================
# ensure_loop.sh -- call ensure_all.sh every 15 minutes until both runs finish
# =============================================================================
# The in-process half of the belt-and-braces repair. It covers a supervisor
# dying, which nothing else covers. It survives logout (setsid + Linger=yes) but
# NOT a reboot -- that is what install_persistence.sh is for, and it calls the
# same ensure_all.sh.
#
# Exits by itself once results/PRESETS10_DONE exists, so it does not linger for
# days after the work is done.
#
#   ./ensure_loop.sh            # blocks; use setsid nohup
#   ./ensure_loop.sh --stop
# =============================================================================
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
PRESETS_DONE="$HERE/results/PRESETS10_DONE"
LOCK="$HERE/run/ensure_loop.lock"
OUT="$HERE/run/ensure_loop.out"
EVERY_MIN=${EVERY_MIN:-15}
mkdir -p "$HERE/run"

if [ "${1:-}" = "--stop" ]; then
  SELF=$$; KEEP=":$SELF:"; pp=$PPID
  while [ -n "$pp" ] && [ "$pp" -gt 1 ] 2>/dev/null; do
    KEEP="$KEEP$pp:"; pp=$(awk '{print $4}' "/proc/$pp/stat" 2>/dev/null)
  done
  for q in /proc/[0-9]*; do
    pid=${q#/proc/}
    case "$KEEP" in *":$pid:"*) continue;; esac
    cl=$( { tr '\0' ' ' < "$q/cmdline"; } 2>/dev/null ) || continue
    case "$cl" in *ensure_loop.sh*) kill "$pid" 2>/dev/null;; esac
  done
  echo "ensure loop stopped; neither run was touched"
  exit 0
fi

exec 9>"$LOCK"
flock -n 9 || { echo "another ensure loop holds $LOCK"; exit 0; }
echo "$(date '+%F %T') === ensure loop started pid $$ (every ${EVERY_MIN}m) ===" >> "$OUT"
while [ ! -f "$PRESETS_DONE" ]; do
  QUIET=1 "$HERE/ensure_all.sh" >> "$OUT" 2>&1
  sleep $((EVERY_MIN * 60)) 9>&-   # 9>&- : do not let the child hold the flock
done
echo "$(date '+%F %T') === both runs complete; ensure loop exiting ===" >> "$OUT"
