#!/bin/bash
# =============================================================================
# supervise_presets10.sh -- keep run_presets10.sh alive for ~122 h (~5 days)
# =============================================================================
# Supervisor and watchdog in one process. It restarts a pass that EXITS and a
# pass that HANGS, and it judges a hang ONLY by whether progress is rising.
# A process-existence check cannot see a hang: the simulator sits there alive,
# holding its shared-memory segment, forever. That mistake cost three days
# earlier in this project.
#
# PROGRESS IS A COMPOSITE, NOT A MARKER COUNT -- the one thing that differs from
# the reeval supervisor, and getting it wrong would be fatal:
#
#     progress = models (stage A) + fqe rankings (stage B) + result json (D)
#
# Stages A and B write rr markers; stage C writes none; and stage D -- ~65 h,
# more than half the run -- writes none either. A marker-only watchdog would see
# a frozen count for days and restart the run forever. Each term is monotonic
# and never reset, so the sum only grows.
#
# STALL_MIN is 180 because the worst LEGITIMATE gap is in stage B: FQE jobs run
# 4 at a time behind a `wait` barrier with a 7200 s per-job cap, so a batch whose
# slowest member runs to its cap can legitimately show no new ranking for ~2 h.
# 180 is 1.5x that. Typical gaps: ~11 min per model in A, ~12 min per FQE batch
# in B, ~40 s per json in D.
#
# EVERY KILL IS SCOPED TO THIS RUN. The isolation run (run_published_reeval.sh)
# uses the same learner and the same evaluate.py, so a kill matched on
# "code/evaluate.py" would stop ITS 22 h run too. Discriminators used here:
#   simulators      -> segName=qx        (this run's shared-memory prefix)
#   evaluate.py     -> --seg qx
#   train/fqe       -> data/presets/preset_   (only this run reads those files)
#
#   ./supervise_presets10.sh            # run it (blocks; use nohup or & )
#   ./supervise_presets10.sh --status   # per-stage progress and restart count
#   ./supervise_presets10.sh --stop     # stop THIS run only; results intact
# =============================================================================
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
R="$HERE/results/final/presets10"
DONEF="$HERE/results/PRESETS10_DONE"
OUT="$HERE/run/presets10.sup.out"
LOCK="$HERE/run/presets10.sup.lock"
STATE="$HERE/run/presets10.state"
CHECK_MIN=${CHECK_MIN:-15}
STALL_MIN=${STALL_MIN:-180}
MAX_RESTARTS=${MAX_RESTARTS:-500}
PYBIN=/home/shuvo/NS3-project/EHRL/bin/python3.11
NMODEL=150
NEVAL=7500

mkdir -p "$HERE/run" "$R"
n_models(){ ls "$HERE"/data/model_p*s*_*.npz 2>/dev/null | wc -l; }
n_fqe(){    ls "$HERE"/results/fqe_p*s*/*.json 2>/dev/null | wc -l; }
n_eval(){   ls "$R"/*/*/*.json 2>/dev/null | wc -l; }
progress(){ echo $(( $(n_models) + $(n_fqe) + $(n_eval) )); }
log(){ echo "$(date '+%F %T') $*" >> "$OUT"; }

if [ "${1:-}" = "--status" ]; then
  echo "progress     $(progress) composite (A=$(n_models)/$NMODEL  B=$(n_fqe)  D=$(n_eval)/$NEVAL)"
  echo "policies     $(ls -d "$R"/*/s*_* 2>/dev/null | wc -l) / $NMODEL started"
  n=0; for q in /proc/[0-9]*; do ex=$(readlink "$q/exe" 2>/dev/null) || continue
    case "$ex" in *scenario4*) n=$((n+1));; esac; done
  echo "simulators   $n live (ALL arms; this run's are the qx ones below)"
  echo "shm segs     $(ls /dev/shm/qx* 2>/dev/null | wc -l) qx"
  [ -f "$DONEF" ] && echo "state        COMPLETE" || echo "state        in progress"
  [ -f "$STATE" ] && echo "restarts     $(cat "$STATE")"
  echo "log          tail -f $HERE/results/presets10.log"
  exit 0
fi

# ── --stop ──────────────────────────────────────────────────────────────────
# NEVER plain `pkill -f`: the pattern matches the command line of the shell
# RUNNING this --stop, so pkill kills its own caller and the real targets
# survive (observed: exit 144, three simulators left alive). Self and every
# ancestor are excluded by PID. Patterns are scoped per the header note so a
# concurrent arm is never touched.
if [ "${1:-}" = "--stop" ]; then
  SELF=$$; KEEP=":$SELF:"; pp=$PPID
  while [ -n "$pp" ] && [ "$pp" -gt 1 ] 2>/dev/null; do
    KEEP="$KEEP$pp:"; pp=$(awk '{print $4}' "/proc/$pp/stat" 2>/dev/null)
  done
  kill_matching(){
    for q in /proc/[0-9]*; do
      pid=${q#/proc/}
      case "$KEEP" in *":$pid:"*) continue;; esac
      cl=$( { tr '\0' ' ' < "$q/cmdline"; } 2>/dev/null ) || continue
      case "$cl" in *"$1"*) kill "$pid" 2>/dev/null;; esac
    done
  }
  kill_matching "supervise_presets10.sh"
  kill_matching "run_presets10.sh"
  kill_matching "--seg qx"                 # this run's evaluators only
  kill_matching "data/presets/preset_"     # this run's trainers and FQE only
  for q in /proc/[0-9]*; do                # this run's simulators only
    ex=$(readlink "$q/exe" 2>/dev/null) || continue
    case "$ex" in *scenario4*) ;; *) continue;; esac
    tr '\0' ' ' < "$q/cmdline" 2>/dev/null | grep -q "segName=qx" && kill "${q#/proc/}" 2>/dev/null
  done
  sleep 2
  # the flock lives on a file DESCRIPTOR and is inherited by children, so an
  # orphan can hold it and then every relaunch exits silently as "locked"
  command -v fuser >/dev/null && fuser -k "$LOCK" "$HERE/run/presets10.lock" 2>/dev/null
  rm -f /dev/shm/qx* 2>/dev/null
  echo "stopped; A=$(n_models)/$NMODEL B=$(n_fqe) D=$(n_eval)/$NEVAL are intact"
  exit 0
fi

# ── supervise ───────────────────────────────────────────────────────────────
exec 9>"$LOCK"
flock -n 9 || { echo "another presets supervisor holds $LOCK"; exit 0; }

log "=== presets supervisor started pid $$ (check ${CHECK_MIN}m, stall ${STALL_MIN}m) ==="
restarts=0; echo 0 > "$STATE"
last=$(progress); last_move=$(date +%s)

while :; do
  if [ -f "$DONEF" ]; then
    log "DONE marker present (A=$(n_models) B=$(n_fqe) D=$(n_eval)) -- aggregating"
    HAND="$HERE/../wifi6-twt-ofdma-v2/results/final/heur2/eval_free"
    # Reuse code/aggregate_seeds10.py, ONCE PER PRESET, rather than a new
    # aggregator: that one is validated by --expect-published, which reproduces
    # all 20 published Table II values. A tool that cannot reproduce a known
    # answer is not evidence about a new one. The per-preset subtree is why
    # stage C nests tags as <preset>/s<seed>_<algo>: that is the layout its
    # s(\d+)_(\w+)$ tag pattern expects.
    arc=0
    for P in balanced energy throughput; do
      [ -d "$R/$P" ] || continue
      ( cd "$HERE" && "$PYBIN" code/aggregate_seeds10.py \
          --root "$R/$P" --hand "$HAND" \
          --json "$HERE/results/table_preset_$P.json" \
          --tex  "$HERE/results/table_preset_$P.tex" \
          --config-note "reward preset '$P' baked into data/presets/preset_$P.npz; matched stationary data; eval seeds 90000-90049 with --sp-aligned --sleep-guard-us 0. NOTE corr(reward, station energy) is near zero for every preset (-0.0182/+0.0238/-0.0507) because R_network's energy term saturates; see results/final/presets10/PROVENANCE.txt." \
        ) >> "$OUT" 2>&1 || arc=1
      [ -s "$HERE/results/table_preset_$P.tex" ] || arc=1
    done
    if [ "$arc" -eq 0 ]; then
      log "PRESET TABLES WRITTEN: results/table_preset_{balanced,energy,throughput}.{json,tex}"
    else
      log "AGGREGATION FAILED rc=$arc -- the $(n_eval) evaluations are intact"
    fi
    log "=== supervisor exiting ==="
    exit 0
  fi

  running=0
  for q in /proc/[0-9]*; do
    pid=${q#/proc/}; [ "$pid" = "$$" ] && continue
    cl=$( { tr '\0' ' ' < "$q/cmdline"; } 2>/dev/null ) || continue
    case "$cl" in *run_presets10.sh*) running=1; break;; esac
  done
  if [ "$running" -eq 0 ]; then
    if [ "$restarts" -ge "$MAX_RESTARTS" ]; then
      log "giving up after $restarts restarts"; exit 1
    fi
    restarts=$((restarts+1)); echo "$restarts" > "$STATE"
    log "launching pass $restarts (progress $(progress))"
    rm -f /dev/shm/qx* 2>/dev/null
    setsid nohup "$HERE/run_presets10.sh" >> "$OUT" 2>&1 &
    sleep 30 9>&-
  fi

  sleep $((CHECK_MIN * 60)) 9>&-   # 9>&- : an orphaned sleep must not hold the flock
  now=$(progress); t=$(date +%s)
  if [ "$now" -gt "$last" ]; then
    log "ok  progress=$now (A=$(n_models)/$NMODEL B=$(n_fqe) D=$(n_eval)/$NEVAL)"
    last=$now; last_move=$t
  else
    mins=$(( (t - last_move) / 60 ))
    log "no progress for ${mins}m at $now"
    if [ "$mins" -ge "$STALL_MIN" ]; then
      log "STALLED ${mins}m -- killing this run's pass and workers"
      for q in /proc/[0-9]*; do
        pid=${q#/proc/}; [ "$pid" = "$$" ] && continue
        cl=$( { tr '\0' ' ' < "$q/cmdline"; } 2>/dev/null ) || continue
        case "$cl" in *run_presets10.sh*|*"--seg qx"*|*"data/presets/preset_"*) kill "$pid" 2>/dev/null;; esac
      done
      for q in /proc/[0-9]*; do
        ex=$(readlink "$q/exe" 2>/dev/null) || continue
        case "$ex" in *scenario4*) ;; *) continue;; esac
        tr '\0' ' ' < "$q/cmdline" 2>/dev/null | grep -q "segName=qx" && kill "${q#/proc/}" 2>/dev/null
      done
      sleep 5 9>&-; rm -f /dev/shm/qx* 2>/dev/null
      last_move=$(date +%s)
    fi
  fi
done
