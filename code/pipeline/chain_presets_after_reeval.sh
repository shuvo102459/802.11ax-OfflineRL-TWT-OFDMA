#!/bin/bash
# =============================================================================
# chain_presets_after_reeval.sh -- start the preset run when the isolation run
#                                  finishes, so the pair is unattended
# =============================================================================
# The two runs must not overlap: both are ns-3-heavy and this box has four
# cores, so running them together roughly halves the throughput of each. The
# preset runner refuses to start on its own while simulators are live and the
# isolation run has not finished (run_presets10.sh, "do not compete" block), so
# without this chain someone has to come back in ~22 h and launch it by hand.
#
# This waits on the isolation run's DONE marker and then launches the preset
# supervisor detached. It does NOT supervise anything itself -- each run has its
# own supervisor and watchdog; this only sequences them.
#
# Total unattended horizon: ~22 h (isolation) + ~122 h (presets) = ~6 days.
#
#   ./chain_presets_after_reeval.sh            # blocks; use nohup/setsid
#   ./chain_presets_after_reeval.sh --status
#   ./chain_presets_after_reeval.sh --stop     # stop only the chain waiter
# =============================================================================
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
REEVAL_DONE="$HERE/results/PUBLISHED_REEVAL_DONE"
PRESETS_DONE="$HERE/results/PRESETS10_DONE"
OUT="$HERE/run/chain.out"
LOCK="$HERE/run/chain.lock"
POLL_MIN=${POLL_MIN:-10}

mkdir -p "$HERE/run"
log(){ echo "$(date '+%F %T') $*" >> "$OUT"; }

if [ "${1:-}" = "--status" ]; then
  [ -f "$REEVAL_DONE" ]  && echo "isolation run  COMPLETE" || echo "isolation run  in progress"
  [ -f "$PRESETS_DONE" ] && echo "preset run     COMPLETE" || echo "preset run     not finished"
  w=0; for q in /proc/[0-9]*; do
    cl=$( { tr '\0' ' ' < "$q/cmdline"; } 2>/dev/null ) || continue
    case "$cl" in *chain_presets_after_reeval.sh*) w=$((w+1));; esac; done
  echo "chain waiters  $w (includes this --status shell)"
  echo "log            tail -f $OUT"
  exit 0
fi

# --stop kills only the chain waiter, never either run. Self and ancestors are
# excluded by PID: `pkill -f` would match the shell running this very command.
if [ "${1:-}" = "--stop" ]; then
  SELF=$$; KEEP=":$SELF:"; pp=$PPID
  while [ -n "$pp" ] && [ "$pp" -gt 1 ] 2>/dev/null; do
    KEEP="$KEEP$pp:"; pp=$(awk '{print $4}' "/proc/$pp/stat" 2>/dev/null)
  done
  for q in /proc/[0-9]*; do
    pid=${q#/proc/}
    case "$KEEP" in *":$pid:"*) continue;; esac
    cl=$( { tr '\0' ' ' < "$q/cmdline"; } 2>/dev/null ) || continue
    case "$cl" in *chain_presets_after_reeval.sh*) kill "$pid" 2>/dev/null;; esac
  done
  echo "chain waiter stopped; neither run was touched"
  exit 0
fi

exec 9>"$LOCK"
flock -n 9 || { echo "another chain waiter holds $LOCK"; exit 0; }

log "=== chain waiter started pid $$ (poll ${POLL_MIN}m) ==="
if [ -f "$PRESETS_DONE" ]; then log "presets already complete; nothing to do"; exit 0; fi

while [ ! -f "$REEVAL_DONE" ]; do
  sleep $((POLL_MIN * 60)) 9>&-   # 9>&- : see the note on inherited flocks
done
log "isolation run finished -- waiting for its simulators to drain"

# The DONE marker is written by the runner before its last simulators have
# necessarily exited; starting the preset run into live simulators would trip
# its own "do not compete" guard and waste a supervisor restart.
for _ in $(seq 1 60); do
  n=0; for q in /proc/[0-9]*; do ex=$(readlink "$q/exe" 2>/dev/null) || continue
    case "$ex" in *scenario4*) n=$((n+1));; esac; done
  [ "$n" -eq 0 ] && break
  sleep 60 9>&-
done
log "simulators drained ($n live) -- launching the preset supervisor"
setsid nohup "$HERE/supervise_presets10.sh" >> "$OUT" 2>&1 &
sleep 5 9>&-
log "=== chain waiter exiting; supervise_presets10.sh now owns the run ==="
