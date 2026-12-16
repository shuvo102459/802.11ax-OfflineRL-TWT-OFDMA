#!/bin/bash
# =============================================================================
# run_published_reeval.sh -- STAGE D ONLY: re-evaluate the PUBLISHED checkpoints
#                            under the corrected simulator configuration
# =============================================================================
# THE ONE QUESTION THIS ANSWERS. run_matched_seeds10.sh changed two things at
# once -- the training data (matched logs) AND the evaluation configuration
# (--sp-aligned --sleep-guard-us 0). For IQL that does not matter: it never sets
# the OFDMA bit, the configuration is provably inert, so its -35.6 -> -37.7 %
# move is attributable to the data. For the two CQL variants, which crossed from
# +16 % to -12 %, both factors moved together and the retrained run cannot
# apportion them.
#
# This run holds the DATA fixed and changes ONLY the configuration: the same
# fifty published checkpoints, the same fifty seeds, the corrected flags. The
# three-way comparison then separates the two causes completely:
#
#   published, as published      (v2 results/final/seeds10)       <- have it
#   published, re-evaluated      (this run)                       <- 22 h
#   matched, re-evaluated        (results/final/seeds10_matched)  <- have it
#
#   config effect = re-evaluated - as published      (data held fixed)
#   data effect   = matched      - re-evaluated      (config held fixed)
#
# NOTHING OUTSIDE THIS FOLDER IS WRITTEN. v2's policies.tsv is read once and
# copied into this run's own result directory, so the run is self-documenting
# and does not depend on v2 staying put afterwards. The checkpoints themselves
# are only ever opened for reading.
#
# COST: 2,500 evaluations at ~31 s each, 3 at a time => ~22 h, measured from
# STAGE D of the matched run (06:28:52 -> 04:07, 21.6 h for the same work).
# Resumable per policy; safe to interrupt and re-run.
#
#   ./supervise_reeval.sh          # supervised, survives exits and hangs
#   ./run_published_reeval.sh      # the bare run
#   ./run_published_reeval.sh --preflight   # verify readiness, run nothing
# =============================================================================
set -u
PREFLIGHT_ONLY=0
[ "${1:-}" = "--preflight" ] && PREFLIGHT_ONLY=1
HERE="$(cd "$(dirname "$0")" && pwd)"
V2="$(cd "$HERE/../wifi6-twt-ofdma-v2" 2>/dev/null && pwd)"
[ -n "$V2" ] || { echo "FATAL: cannot resolve ../wifi6-twt-ofdma-v2 from $HERE"; exit 2; }
PY=/home/shuvo/NS3-project/EHRL/bin/python3.11

SRC="$V2/results/final/seeds10/policies.tsv"   # the PUBLISHED selection, read-only
R="$HERE/results/final/seeds10_published_reeval"
TSV="$R/policies.tsv"                          # our own copy; the run uses THIS
LOG="$HERE/results/published_reeval.log"
DONEF="$HERE/results/PUBLISHED_REEVAL_DONE"
EVAL_PAR=3
NEED=50

mkdir -p "$R" "$HERE/run" "$HERE/results"
say(){ echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
avail(){ awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo; }

[ -f "$DONEF" ] && { say "already complete ($DONEF exists)"; exit 0; }

# ---- preflight -------------------------------------------------------------
# Anchored so a commented-out line cannot satisfy it. Same guard style, and the
# same reason, as run_matched_seeds10.sh: the expensive failure here is a
# silently-wrong launch that burns a day and answers nothing. Without these two
# flags this run reproduces the published numbers and measures NOTHING.
grep -qE '^[[:space:]]*--sp-aligned --sleep-guard-us 0' "$0" || {
  echo "FATAL: this script does not pass --sp-aligned --sleep-guard-us 0."
  echo "       That is the entire point of the run; refusing."; exit 3; }

[ -x "$PY" ]                   || { echo "FATAL: venv python missing: $PY"; exit 2; }
[ -f "$V2/code/evaluate.py" ]  || { echo "FATAL: no $V2/code/evaluate.py"; exit 2; }
[ -f "$SRC" ]                  || { echo "FATAL: no published selection at $SRC"; exit 2; }

# Do not compete with another ns-3 phase. Counted by /proc/PID/exe, never by
# `pgrep -f`, which matches this script's own command line and invents phantoms.
if [ "${FORCE:-0}" != "1" ]; then
  nsim=0
  for q in /proc/[0-9]*; do
    ex=$(readlink "$q/exe" 2>/dev/null) || continue
    case "$ex" in *scenario4*) nsim=$((nsim+1));; esac
  done
  [ "$nsim" -eq 0 ] || { say "REFUSING: $nsim ns-3 simulators already live; set FORCE=1 to override"; exit 1; }
fi

# ---- freeze our own copy of the selection ----------------------------------
# Written once, then never re-read from v2. Every checkpoint is opened and every
# member decompressed BEFORE 22 h is spent: a truncated or moved npz discovered
# at hour 20 costs the whole run, and `[ -f ]` would accept a short file.
if [ ! -s "$TSV" ]; then
  say "validating the 50 published checkpoints before spending 22 h"
  "$PY" - "$SRC" "$TSV" <<'PYEOF' | tee -a "$LOG"
import sys, numpy as np
src, dst = sys.argv[1], sys.argv[2]
rows, bad = [], []
for ln in open(src):
    parts = ln.rstrip("\n").split("\t")
    if len(parts) < 2 or not parts[0]:
        continue
    tag, path = parts[0], parts[1]
    how = parts[2] if len(parts) > 2 else "?"
    try:
        d = np.load(path, allow_pickle=True)
        for k in d.files:          # forces decompression; catches a short member
            _ = d[k]
        for k in ("state_dim", "action_dim", "algo", "W1", "b1"):
            assert k in d.files, k
        assert int(d["state_dim"]) == 130, f"state_dim {int(d['state_dim'])} != 130"
    except Exception as e:
        bad.append((tag, path, repr(e)))
        continue
    rows.append((tag, path, how))
print(f"    {len(rows)} checkpoints load and carry state_dim 130; {len(bad)} unusable")
for t, p, e in bad:
    print(f"    UNUSABLE {t}: {e}")
if bad or len(rows) != 50:
    sys.exit(f"refusing: need 50 usable checkpoints, have {len(rows)}")
with open(dst, "w") as f:
    for t, p, h in rows:
        f.write(f"{t}\t{p}\t{h}\n")
print(f"    froze the selection into {dst}")
PYEOF
  rc=${PIPESTATUS[0]}
  # Trust the exit status, not the file: the writer above can fail after
  # printing. A partial tsv left behind would be silently reused next run.
  if [ "$rc" -ne 0 ]; then rm -f "$TSV"; say "FATAL: preflight exited $rc"; exit 4; fi
fi

if [ "$PREFLIGHT_ONLY" = 1 ]; then
  say "PREFLIGHT OK -- nothing was evaluated."
  say "  flags      --sp-aligned --sleep-guard-us 0 present and anchored"
  say "  checkpoints 50/50 load, state_dim 130"
  say "  selection  frozen at $TSV"
  say "  start the run with: ./supervise_reeval.sh"
  exit 0
fi

# ---- the run ---------------------------------------------------------------
say "=== published re-evaluation (re)started ==="
say "    policies $TSV (frozen copy of the published selection)"
say "    eval     seeds 90000-90049 WITH --sp-aligned --sleep-guard-us 0"
say "    data     UNCHANGED -- these are the published checkpoints"

while IFS=$'\t' read -r tag path how; do
  [ -n "${tag:-}" ] || continue
  d="$R/$tag"; mkdir -p "$d"
  have=$(ls "$d"/*.json 2>/dev/null | wc -l)
  [ "$have" -ge 48 ] && continue
  while [ "$(jobs -rp | wc -l)" -ge "$EVAL_PAR" ] || [ "$(avail)" -lt 2500 ]; do sleep 20; done
  say "  start $tag ($how)"
  # Segment prefix 'px' so --stop reaps THIS run's simulators and no other
  # arm's; the matched run used 'mx'.
  ( "$PY" "$V2/code/evaluate.py" --policy "learned:$path" --seeds 90000-90049 \
      --sp-aligned --sleep-guard-us 0 \
      --out "$d" --seg "px$tag" --progress-every 0 >> "$LOG" 2>&1
    echo "[$(date '+%F %T')]   finished $tag ($(ls "$d"/*.json 2>/dev/null|wc -l))" >> "$LOG" ) &
done < "$TSV"
wait

TOT=$(ls "$R"/*/*.json 2>/dev/null | wc -l)
say "evaluations present: $TOT / 2500"
if [ "$TOT" -lt 2450 ]; then
  say "INCOMPLETE -- not writing the DONE marker; re-run to fill the gaps"
  exit 5
fi
say "===== published re-evaluation COMPLETE ====="
touch "$DONEF"
