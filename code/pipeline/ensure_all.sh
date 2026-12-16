#!/bin/bash
# =============================================================================
# ensure_all.sh -- make the isolation + preset chain healthy, idempotently
# =============================================================================
# One command that starts whatever is missing and leaves alone whatever is fine.
# This is the layer that covers the failure nothing else covers: a SUPERVISOR
# dying. Each run's supervisor restarts its own pass, and each pass is resumable,
# but if the supervisor itself is killed (OOM, stray signal, reboot) the run
# stops silently and looks finished.
#
# Phases, decided from the DONE markers rather than from what is running:
#   1. isolation not done  -> supervise_reeval.sh + chain_presets_after_reeval.sh
#   2. isolation done, presets not -> supervise_presets10.sh
#   3. both done           -> exit 0, start nothing
#
# Every component self-guards with its own flock, so a redundant start exits
# harmlessly; the checks below only keep the logs quiet.
#
# Process detection NEVER uses pgrep -f: that pattern matches the command line
# of the shell running this script and of any wrapper that invoked it, so it
# reports phantoms (and pkill -f kills its own caller -- observed, exit 144).
# Self and every ancestor are excluded by PID.
#
#   ./ensure_all.sh              # start what is missing
#   QUIET=1 ./ensure_all.sh      # same, only log when it acts (for cron/timer)
#   ./ensure_all.sh --status
# =============================================================================
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
REEVAL_DONE="$HERE/results/PUBLISHED_REEVAL_DONE"
PRESETS_DONE="$HERE/results/PRESETS10_DONE"
LOG="$HERE/run/ensure.log"
QUIET="${QUIET:-0}"

mkdir -p "$HERE/run"
say(){ [ "$QUIET" = "1" ] && [ "${1:-}" != "ACTED" ] && return 0
       echo "$(date '+%F %T') $*" | tee -a "$LOG" >/dev/null
       [ "$QUIET" = "1" ] || echo "$*"; }
acted(){ echo "$(date '+%F %T') ACTED $*" >> "$LOG"; [ "$QUIET" = "1" ] || echo "$*"; }

SELF=$$; KEEP=":$SELF:"; pp=$PPID
while [ -n "$pp" ] && [ "$pp" -gt 1 ] 2>/dev/null; do
  KEEP="$KEEP$pp:"; pp=$(awk '{print $4}' "/proc/$pp/stat" 2>/dev/null)
done
running(){   # $1 = pattern; true if a live process other than self/ancestors matches
  for q in /proc/[0-9]*; do
    pid=${q#/proc/}
    case "$KEEP" in *":$pid:"*) continue;; esac
    cl=$( { tr '\0' ' ' < "$q/cmdline"; } 2>/dev/null ) || continue
    case "$cl" in *"$1"*) return 0;; esac
  done
  return 1
}
# Which lock each component takes. Needed because of the next function.
lockof(){
  case "$1" in
    supervise_reeval.sh)           echo "$HERE/run/reeval.lock";;
    chain_presets_after_reeval.sh) echo "$HERE/run/chain.lock";;
    supervise_presets10.sh)        echo "$HERE/run/presets10.sup.lock";;
    *)                             echo "";;
  esac
}

# An flock lives on a file DESCRIPTOR and children inherit it, so a `sleep` left
# orphaned when its parent is killed goes on holding the lock -- and then every
# relaunch exits silently as "another run holds the lock". Measured here: killing
# the chain waiter left `sleep 600` (reparented to systemd) holding chain.lock,
# and three restart attempts all exited 0 having started nothing.
#
# The scripts themselves now close fd 9 around their sleeps, but the two that
# were already running when this was found could not be rewritten -- bash reads a
# script lazily, so editing a running one can make it execute garbage. So the
# sweep stays here: any process holding the lock whose command line is NOT the
# script itself is a stale inheritor, never a legitimate holder.
clear_stale_lock(){
  lk=$(lockof "$1"); [ -n "$lk" ] && [ -e "$lk" ] || return 0
  for q in /proc/[0-9]*; do
    pid=${q#/proc/}
    case "$KEEP" in *":$pid:"*) continue;; esac
    ls -l "$q/fd" 2>/dev/null | grep -q -- "$lk" || continue
    cl=$( { tr '\0' ' ' < "$q/cmdline"; } 2>/dev/null ) || continue
    case "$cl" in *"$1"*) continue;; esac     # the script itself: legitimate
    acted "clearing stale $lk holder pid=$pid ($cl)"
    kill "$pid" 2>/dev/null
  done
}

# Starts $1 and VERIFIES it came up. The first version of this logged "started"
# unconditionally and reported success while the component stayed down -- the
# same assert-on-the-proxy mistake as a build gate checking that its output file
# exists rather than whether the gate passed.
start(){     # $1 = script basename
  for attempt in 1 2; do
    setsid nohup "$HERE/$1" >> "$HERE/run/$(basename "$1" .sh).out" 2>&1 &
    sleep 3
    if running "$1"; then acted "started $1 (attempt $attempt)"; return 0; fi
    [ "$attempt" = 1 ] && clear_stale_lock "$1"
  done
  acted "FAILED to start $1 -- see $HERE/run/$(basename "$1" .sh).out"
  return 1
}

if [ "${1:-}" = "--status" ]; then
  [ -f "$REEVAL_DONE" ]  && echo "isolation run   COMPLETE" || echo "isolation run   in progress"
  [ -f "$PRESETS_DONE" ] && echo "preset run      COMPLETE" || echo "preset run      not finished"
  for s in supervise_reeval.sh chain_presets_after_reeval.sh supervise_presets10.sh ensure_loop.sh; do
    running "$s" && echo "  $s  UP" || echo "  $s  down"
  done
  n=0; for q in /proc/[0-9]*; do ex=$(readlink "$q/exe" 2>/dev/null) || continue
    case "$ex" in *scenario4*) n=$((n+1));; esac; done
  echo "simulators      $n live"
  exit 0
fi

if [ -f "$PRESETS_DONE" ]; then
  say "both runs complete; nothing to start"
  exit 0
fi

if [ ! -f "$REEVAL_DONE" ]; then
  # ---- phase 1: the isolation run owns the machine --------------------------
  running "supervise_reeval.sh"            || start supervise_reeval.sh
  running "chain_presets_after_reeval.sh"  || start chain_presets_after_reeval.sh
  say "phase 1 (isolation run) healthy"
else
  # ---- phase 2: presets. The chain waiter has done its job and exited; if it
  # is somehow still alive it will start the supervisor itself, so do not race.
  if running "chain_presets_after_reeval.sh"; then
    say "phase 2: chain waiter still alive, it will launch the preset supervisor"
  else
    running "supervise_presets10.sh" || start supervise_presets10.sh
    say "phase 2 (preset run) healthy"
  fi
fi
exit 0
