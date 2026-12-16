#!/bin/bash
# =============================================================================
# supervise_reeval.sh -- keep run_published_reeval.sh alive for ~22 h
# =============================================================================
# One process doing both jobs, because unlike the seeds10 pipeline this run's
# progress is a SINGLE monotonic counter -- the number of result json under
# results/final/seeds10_published_reeval. There is no marker-less 26 h stage to
# special-case, so the composite progress function and the separate watchdog
# that the matched run needed would be code without a reason here.
#
# It restarts a pass that EXITS and a pass that HANGS, and it judges a hang only
# by whether that counter is rising. A process-existence check cannot see a hang:
# the simulator sits there alive, holding its shared-memory segment, forever.
# That mistake cost three days earlier in this project.
#
#   ./supervise_reeval.sh            # run it (blocks; use nohup or & )
#   ./supervise_reeval.sh --status   # progress and restart count
#   ./supervise_reeval.sh --stop     # stop everything, leave results intact
# =============================================================================
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
R="$HERE/results/final/seeds10_published_reeval"
DONEF="$HERE/results/PUBLISHED_REEVAL_DONE"
OUT="$HERE/run/reeval.sup.out"
LOCK="$HERE/run/reeval.lock"
STATE="$HERE/run/reeval.state"
CHECK_MIN=${CHECK_MIN:-10}
STALL_MIN=${STALL_MIN:-45}       # worst legitimate gap is ~1 min (one json per
                                 # seed, 3 policies in flight), so 45 is ~45x
MAX_RESTARTS=${MAX_RESTARTS:-100}
PYBIN=/home/shuvo/NS3-project/EHRL/bin/python3.11

mkdir -p "$HERE/run" "$R"
progress(){ ls "$R"/*/*.json 2>/dev/null | wc -l; }
log(){ echo "$(date '+%F %T') $*" >> "$OUT"; }

# ── --status ────────────────────────────────────────────────────────────────
if [ "${1:-}" = "--status" ]; then
  echo "progress     $(progress) / 2500 evaluations"
  echo "policies     $(ls -d "$R"/s*_* 2>/dev/null | wc -l) / 50 started"
  n=0; for q in /proc/[0-9]*; do ex=$(readlink "$q/exe" 2>/dev/null) || continue
    case "$ex" in *scenario4*) n=$((n+1));; esac; done
  echo "simulators   $n live"
  echo "shm segs     $(ls /dev/shm/px* 2>/dev/null | wc -l)"
  [ -f "$DONEF" ] && echo "state        COMPLETE" || echo "state        in progress"
  [ -f "$STATE" ] && echo "restarts     $(cat "$STATE")"
  echo "log          tail -f $HERE/results/published_reeval.log"
  exit 0
fi

# ── --stop ──────────────────────────────────────────────────────────────────
# Reaps more than the parent. The flock lives on a file DESCRIPTOR and is
# inherited by children, so an orphan can hold it after the parent dies and then
# every relaunch exits silently as "another run holds the lock".
if [ "${1:-}" = "--stop" ]; then
  # NEVER plain `pkill -f`: the pattern matches the command line of the shell
  # that is RUNNING this --stop (and of any wrapper that invoked it), so pkill
  # kills its own caller and the real targets survive. Observed: --stop exited
  # 144 and left three simulators running. Self and ancestors are excluded by
  # PID, and the match is anchored on the script's own basename.
  SELF=$$; KEEP=":$SELF:"
  pp=$PPID
  while [ -n "$pp" ] && [ "$pp" -gt 1 ] 2>/dev/null; do
    KEEP="$KEEP$pp:"; pp=$(awk '{print $4}' "/proc/$pp/stat" 2>/dev/null)
  done
  kill_matching(){   # $1 = pattern; kills every match that is not self/ancestor
    for q in /proc/[0-9]*; do
      pid=${q#/proc/}
      case "$KEEP" in *":$pid:"*) continue;; esac
      cl=$(tr '\0' ' ' < "$q/cmdline" 2>/dev/null) || continue
      case "$cl" in *"$1"*) kill "$pid" 2>/dev/null;; esac
    done
  }
  kill_matching "supervise_reeval.sh"
  kill_matching "run_published_reeval.sh"
  # This run's simulators only, matched by ITS segment prefix, so a concurrent
  # arm is never touched.
  for q in /proc/[0-9]*; do
    ex=$(readlink "$q/exe" 2>/dev/null) || continue
    case "$ex" in *scenario4*) ;; *) continue;; esac
    tr '\0' ' ' < "$q/cmdline" 2>/dev/null | grep -q "segName=px" && kill "${q#/proc/}" 2>/dev/null
  done
  kill_matching "code/evaluate.py"
  sleep 2
  command -v fuser >/dev/null && fuser -k "$LOCK" 2>/dev/null
  rm -f /dev/shm/px* 2>/dev/null
  echo "stopped; $(progress)/2500 evaluations are intact at $R"
  exit 0
fi

# ── supervise ───────────────────────────────────────────────────────────────
exec 9>"$LOCK"
flock -n 9 || { echo "another supervisor holds $LOCK"; exit 0; }

log "=== supervisor started pid $$ (check ${CHECK_MIN}m, stall ${STALL_MIN}m) ==="
restarts=0; echo 0 > "$STATE"
last=$(progress); last_move=$(date +%s)

while :; do
  if [ -f "$DONEF" ]; then
    log "DONE marker present at $(progress)/2500 -- aggregating"
    HAND="$HERE/../wifi6-twt-ofdma-v2/results/final/heur2/eval_free"
    ( cd "$HERE" && "$PYBIN" code/aggregate_seeds10.py \
        --root "$R" --hand "$HAND" \
        --json "$HERE/results/table2_published_reeval.json" \
        --tex  "$HERE/results/table2_published_reeval.tex" \
        --config-note "PUBLISHED checkpoints, re-evaluated with --sp-aligned --sleep-guard-us 0, seeds 90000-90049; training data UNCHANGED (v2 results/final/seeds10 selection). Isolates the evaluation-configuration effect from the data effect." \
      ) >> "$OUT" 2>&1
    arc=$?
    if [ "$arc" -eq 0 ] && [ -s "$HERE/results/table2_published_reeval.tex" ]; then
      log "ISOLATION TABLE WRITTEN: results/table2_published_reeval.{json,tex}"
    else
      log "AGGREGATION FAILED rc=$arc -- the 2500 evaluations are intact; aggregate by hand"
    fi
    log "=== supervisor exiting ==="
    exit 0
  fi

  # Relaunch if no pass is running. Judged by the runner's own process, and the
  # runner itself refuses to double-start (it skips any policy with >=48 json).
  running=0
  for q in /proc/[0-9]*; do
    pid=${q#/proc/}; [ "$pid" = "$$" ] && continue
    cl=$(tr '\0' ' ' < "$q/cmdline" 2>/dev/null) || continue
    case "$cl" in *run_published_reeval.sh*) running=1; break;; esac
  done
  if [ "$running" -eq 0 ]; then
    if [ "$restarts" -ge "$MAX_RESTARTS" ]; then
      log "giving up after $restarts restarts"; exit 1
    fi
    restarts=$((restarts+1)); echo "$restarts" > "$STATE"
    log "launching pass $restarts (progress $(progress)/2500)"
    rm -f /dev/shm/px* 2>/dev/null
    setsid nohup "$HERE/run_published_reeval.sh" >> "$OUT" 2>&1 &
    sleep 30
  fi

  sleep $((CHECK_MIN * 60))
  now=$(progress); t=$(date +%s)
  if [ "$now" -gt "$last" ]; then
    log "ok  progress=$now/2500"
    last=$now; last_move=$t
  else
    mins=$(( (t - last_move) / 60 ))
    log "no progress for ${mins}m at $now/2500"
    if [ "$mins" -ge "$STALL_MIN" ]; then
      log "STALLED ${mins}m -- killing the pass and its simulators"
      # Same hazard as --stop: match by /proc and skip our own pid.
      for q in /proc/[0-9]*; do
        pid=${q#/proc/}; [ "$pid" = "$$" ] && continue
        cl=$(tr '\0' ' ' < "$q/cmdline" 2>/dev/null) || continue
        case "$cl" in *run_published_reeval.sh*) kill "$pid" 2>/dev/null;; esac
      done
      for q in /proc/[0-9]*; do
        ex=$(readlink "$q/exe" 2>/dev/null) || continue
        case "$ex" in *scenario4*) ;; *) continue;; esac
        tr '\0' ' ' < "$q/cmdline" 2>/dev/null | grep -q "segName=px" && kill "${q#/proc/}" 2>/dev/null
      done
      sleep 5; rm -f /dev/shm/px* 2>/dev/null
      last_move=$(date +%s)
    fi
  fi
done
