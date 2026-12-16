#!/bin/bash
# =============================================================================
# run_matched_seeds10.sh -- re-train and re-evaluate every algorithm on the
#                           MATCHED stationary dataset, under ONE simulator config
# =============================================================================
# This is run_seeds10.sh with the two defects that make the published Table II
# hard to defend removed. It is a sibling, not an edit: wifi6-twt-ofdma-v2 is
# untouched and keeps producing exactly the numbers already in the paper.
#
# DEFECT 1 -- MIXED SIMULATOR CONFIGURATION (the reason this script exists).
#   freeze_results.py takes the nine non-learned rows from results/final/{main,
#   rows,heur2}, which run_rows.sh and run_heur2.sh evaluate with
#   "--sp-aligned --sleep-guard-us 0", and the five learned rows from
#   results/final/seeds10, which run_seeds10.sh:110 evaluates with NO flags --
#   evaluate.py's defaults, whose own comment says they "reproduce the historical
#   behaviour exactly": naive triggering plus the 8 ms PHY-sleep deferral, applied
#   only when the OFDMA bit is set. frozen.json then labels the whole table
#   "service-period aligned, sleep guard disabled", a string that is not derived
#   from the runs and is wrong for the learned rows.
#
#   Measured on identical policies and the same 50 seeds:
#       IQL (OFDMA share 2.9 %)         155.9 J -> 155.9 J   +0.00 %  (inert)
#       hand-designed, OFDMA always on  395.1 J -> 334.2 J   -15.40 %
#   The guard only bites when the OFDMA bit is set, so inflation is roughly
#   ofdma_share x 18 %. The headline survives; the four losing margins are
#   overstated by 4-12 points, and the claim that the methods order by energy as
#   they order by OFDMA use is partly INDUCED by the mismatch, because the
#   methods that enable OFDMA pay a guard the baselines never pay.
#
#   STAGE D below therefore passes --sp-aligned --sleep-guard-us 0, and the
#   preflight greps this very file to prove it before spending 46 h.
#
# DEFECT 2 -- TRAIN/DEPLOY MISMATCH IN THE DATA.
#   The published dataset was logged with naive triggering and the 8 ms deferral.
#   Re-collecting all 2,380 non-stationary episodes under the deployed scheduler
#   paired transition by transition (99,960 pairs, 0 action mismatches) and showed
#   the gap is confined to the OFDMA-on half: +0.5 % where the bit is clear,
#   -25.9 % where it is set. The old logs overcharge OFDMA by ~26 % in training
#   and not in deployment -- exactly the bias that teaches a learner to switch the
#   bit off, which is the paper's headline finding. This script trains on
#   data/matched_stat_e2.npz, collected under the deployed scheduler, so that
#   finding is tested rather than assumed.
#
# Everything else is deliberately identical to the published run: same learner
# (v2's code/train_offline.py, invoked in place rather than copied, so it cannot
# drift), same 200 epochs, same CQL alpha, same target clip, same hidden dim,
# same FQE at 30,000 iterations, same selection rule (highest FQE value, drift
# gate not applied), same evaluation seeds 90000-90049.
#
# COST, measured on this machine: A 9.3 h, B 9.8 h, D 26.6 h => ~46 h.
# Resumable per unit; safe to interrupt and re-run.
#
#   ./run_matched_seeds10.sh            # all stages
#   STAGES=D ./run_matched_seeds10.sh   # one or more of A B C D
# =============================================================================
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
V2="$(cd "$HERE/../wifi6-twt-ofdma-v2" 2>/dev/null && pwd)"
# An unresolved V2 would leave the paths below rooted at "/" and the FATALs
# further down would blame a missing learner rather than a missing sibling.
[ -n "$V2" ] || { echo "FATAL: cannot resolve ../wifi6-twt-ofdma-v2 from $HERE"; exit 2; }
PY=/home/shuvo/NS3-project/EHRL/bin/python3.11

DATA="$HERE/data/matched_stat_e2.npz"
HOLD="$HERE/data/matched_stat_e2_holdout.npz"
R="$HERE/results/final/seeds10_matched"
LOG="$HERE/results/seeds10_matched.log"
STAGES="${STAGES:-ABCD}"
ALGOS="bc dqn ddqn iql dueling"
SEEDS="42 43 44 45 46 47 48 49 50 51"
ITERS=30000
FQE_PAR=4
EVAL_PAR=3

mkdir -p "$R" "$HERE/run" "$HERE/results"
say(){ echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
avail(){ awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo; }

# ---- preflight: prove the fix is present BEFORE burning 46 h ---------------
# Anchored so a commented-out line cannot satisfy the check. This is the same
# guard style run_matched_stationary.sh uses on the collector, for the same
# reason: a silently-wrong launch is the expensive failure here.
grep -qE '^[[:space:]]*--sp-aligned --sleep-guard-us 0' "$0" || {
  echo "FATAL: STAGE D does not pass --sp-aligned --sleep-guard-us 0."
  echo "       That is the entire point of this script; refusing to run."; exit 3; }

[ -x "$PY" ]                        || { echo "FATAL: venv python missing: $PY"; exit 2; }
[ -f "$V2/code/train_offline.py" ]  || { echo "FATAL: no $V2/code/train_offline.py"; exit 2; }
[ -f "$V2/code/fqe.py" ]            || { echo "FATAL: no $V2/code/fqe.py"; exit 2; }
[ -f "$V2/code/evaluate.py" ]       || { echo "FATAL: no $V2/code/evaluate.py"; exit 2; }
[ -f "$DATA" ] || { echo "FATAL: no matched dataset at $DATA"; echo "       run ./build_matched_stat.sh first"; exit 2; }
[ -f "$HOLD" ] || { echo "FATAL: no matched holdout at $HOLD"; exit 2; }

# Do not compete with the collection. Two ns-3-heavy phases on four cores halves
# the throughput of both and the collection is the long pole.
if [ "${FORCE:-0}" != "1" ]; then
  nsim=0
  for q in /proc/[0-9]*; do
    ex=$(readlink "$q/exe" 2>/dev/null) || continue
    case "$ex" in *scenario4*) nsim=$((nsim+1));; esac
  done
  if [ "$nsim" -gt 0 ] || [ ! -f "$HERE/results/MATCHED_STAT_DONE" ]; then
    echo "REFUSING: the matched collection is still running ($nsim simulators live,"
    echo "  $(ls "$HERE/state/matched_stat/done" 2>/dev/null | wc -l)/2406 episodes). Training now would"
    echo "  starve it and this script's own evaluation stage. Wait for"
    echo "  results/MATCHED_STAT_DONE, or set FORCE=1 deliberately."
    exit 1
  fi
fi

# The published alpha, read from v2 (read-only) so the comparison is like-for-like.
ALPHA=$(tail -1 "$V2/results/best_alpha.txt" 2>/dev/null || echo 0.5)

source "$HERE/lib/resumable.sh"
rr_init "$HERE/state/seeds10_matched"
exec 9>"$HERE/run/seeds10_matched.lock"
flock -n 9 || { say "another matched seeds10 run holds the lock"; exit 0; }
export RR_NEED_MB=1500 RR_RESERVE_MB=2500

say "=== matched seeds10 (re)started: stages=$STAGES alpha=$ALPHA ==="
say "    data   $DATA"
say "    learner $V2/code (invoked in place; v2 is never written to)"
say "    eval   seeds 90000-90049 WITH --sp-aligned --sleep-guard-us 0"

# A truncated npz is still a file. train_offline.py writes the FINAL model with a
# plain np.savez; only its --ckpt-dir checkpoints go through tmp+os.replace. So a
# power-off, OOM kill or kill -9 during that write leaves a short file that
# `[ -f ]` accepts happily -- STAGE A would then skip it forever, STAGE C would
# resolve it as a policy, and STAGE D would evaluate a corrupt model, silently.
# npz is a zip: a truncated one fails to open, and forcing a read of every member
# catches a member that is itself short. Architecture-agnostic on purpose, because
# dueling stores W_V/W_A where the others store W3.
model_ok(){
  [ -s "$1" ] || return 1
  "$PY" - "$1" >/dev/null 2>&1 <<'PYEOF'
import sys, numpy as np
d = np.load(sys.argv[1], allow_pickle=True)
for k in d.files:            # forces decompression of each member
    _ = d[k]
for k in ("state_dim", "action_dim", "algo", "W1", "b1"):
    assert k in d.files, k
PYEOF
}

# ── A: train every (algorithm, seed) on the matched data ────────────────────
if [[ "$STAGES" == *A* ]]; then
say "STAGE A  training 5 algorithms x 10 seeds on the matched dataset"
for S in $SEEDS; do
  for A in $ALGOS; do
    OUT="$HERE/data/model_ms${S}_${A}.npz"
    if [ -f "$OUT" ]; then
      if model_ok "$OUT"; then continue; fi
      say "  !! $(basename "$OUT") exists but is unreadable (truncated write?); retraining"
      rm -f "$OUT"
      # lib/resumable.sh has no rr_mark_undone; rr_done() just tests this path.
      rm -f "$HERE/state/seeds10_matched/done/t_${S}_${A}"
    fi
    rr_run "t_${S}_${A}" "$HERE" "/dev/null" 0 14400 -- \
      env OMP_NUM_THREADS=2 "$PY" "$V2/code/train_offline.py" --algo "$A" \
        --data "$DATA" --epochs 200 --cql-alpha "$ALPHA" --target-clip 50 --seed "$S" \
        --patience 999 --hidden-dim 128 --preset energy \
        --milestone-dir "$HERE/data/ms_ms${S}" --milestone-every 50 \
        --ckpt-dir "$HERE/data/ck_ms${S}" --output "$OUT" \
      && say "  trained seed $S / $A"
    if model_ok "$OUT"; then :; else
      say "  !! seed $S / $A produced no usable model"
      rm -f "$OUT"
    fi
  done
done
fi

# ── B: FQE over each seed's milestones ──────────────────────────────────────
# Inlined rather than calling v2's select_checkpoints.sh, which writes to its own
# results/fqe and state/fqe -- i.e. into v2. This produces the identical per-policy
# json at the identical 30,000 iterations, single-threaded for the same reason
# (letting torch take all cores per job and running four jobs oversubscribes the
# box and is slower). The only thing dropped is that script's ranking printout,
# which applies a drift gate that STAGE C ignores anyway.
if [[ "$STAGES" == *B* ]]; then
say "STAGE B  FQE selection per training seed (iters=$ITERS, parallel=$FQE_PAR)"
for S in $SEEDS; do
  MS="$HERE/data/ms_ms${S}"
  FQ="$HERE/results/fqe_ms${S}"
  [ -d "$MS" ] || { say "  seed $S has no milestones; skipping"; continue; }
  mkdir -p "$FQ"
  mapfile -t POLS < <(ls "$MS"/*.npz 2>/dev/null)
  [ "${#POLS[@]}" -gt 0 ] || { say "  seed $S milestone dir empty; skipping"; continue; }
  say "  seed $S: ${#POLS[@]} snapshots"
  K=0; PIDS=()
  for P in "${POLS[@]}"; do
    KEY="fqe_ms${S}_$(basename "$P" .npz)"
    if ! rr_done "$KEY"; then
      rr_run "$KEY" "$HERE" "/dev/null" 0 7200 -- \
        env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" "$V2/code/fqe.py" \
          --data "$HOLD" --fit-data "$DATA" --policies "$P" \
          --iters "$ITERS" --log-every 2000 --trace-convergence \
          --out "$FQ/$KEY.json" &
      PIDS+=($!); K=$((K+1))
    fi
    if [ "$K" -ge "$FQE_PAR" ]; then for Q in "${PIDS[@]}"; do wait "$Q"; done; PIDS=(); K=0; fi
  done
  for Q in "${PIDS[@]:-}"; do wait "$Q" 2>/dev/null; done
  say "  seed $S: $(ls "$FQ"/*.json 2>/dev/null | wc -l) rankings written"
done
fi

# ── C: resolve the FQE-best checkpoint per (algorithm, seed) ────────────────
# Selection rule fixed before any result is seen, and identical to the published
# one: highest FQE value, drift gate NOT applied. FQE's ranking was validated
# against ns-3 (Spearman -1.000, 0.0 J lost to selection); the gate rejects every
# snapshot and falls back to the final epoch, which for IQL is the worst of four.
if [[ "$STAGES" == *C* ]]; then
say "STAGE C  resolving FQE-best checkpoints (drift gate NOT applied)"
"$PY" - "$HERE" "$R" <<'PYEOF' | tee -a "$LOG"
import glob, json, os, sys
H, R = sys.argv[1], sys.argv[2]
ALG = ["bc", "dqn", "ddqn", "iql", "dueling"]
out = []
for S in [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]:
    fq = os.path.join(H, "results", f"fqe_ms{S}")
    ms = os.path.join(H, "data", f"ms_ms{S}")
    rows = []
    for fp in glob.glob(os.path.join(fq, "*.json")):
        try:
            rows += json.load(open(fp))
        except Exception:
            pass
    for a in ALG:
        best = None
        for r in rows:
            n = r["policy"].split("/")[-1]
            if f"_{a}_" in n and (best is None or r["fqe_value"] > best[1]):
                best = (n, r["fqe_value"])
        p = os.path.join(ms, best[0]) if best else ""
        if not p or not os.path.exists(p):
            fb = os.path.join(H, "data", f"model_ms{S}_{a}.npz")
            if not os.path.exists(fb):
                continue
            p, how = fb, "final"
        else:
            how = "fqe"
        out.append((f"s{S}_{a}", p, how))
os.makedirs(R, exist_ok=True)
with open(os.path.join(R, "policies.tsv"), "w") as f:
    for t, p, h in out:
        f.write(f"{t}\t{p}\t{h}\n")
print(f"    resolved {len(out)} policies ({sum(1 for _,_,h in out if h=='fqe')} by FQE, "
      f"{sum(1 for _,_,h in out if h=='final')} fell back to final epoch)")
PYEOF
fi

# ── D: evaluate, 50 paired seeds each, ONE simulator configuration ──────────
if [[ "$STAGES" == *D* ]]; then
say "STAGE D  evaluating on 50 paired seeds, aligned with the guard disabled"
[ -f "$R/policies.tsv" ] || { say "FATAL: no $R/policies.tsv -- run STAGE C"; exit 4; }
while IFS=$'\t' read -r tag path how; do
  [ -n "${tag:-}" ] || continue
  d="$R/$tag"; mkdir -p "$d"
  have=$(ls "$d"/*.json 2>/dev/null | wc -l)
  [ "$have" -ge 48 ] && continue
  while [ "$(jobs -rp | wc -l)" -ge "$EVAL_PAR" ] || [ "$(avail)" -lt 2500 ]; do sleep 20; done
  say "  start $tag ($how)"
  ( "$PY" "$V2/code/evaluate.py" --policy "learned:$path" --seeds 90000-90049 \
      --sp-aligned --sleep-guard-us 0 \
      --out "$d" --seg "mx$tag" --progress-every 0 >> "$LOG" 2>&1
    echo "[$(date '+%F %T')]   finished $tag ($(ls "$d"/*.json 2>/dev/null|wc -l))" >> "$LOG" ) &
done < "$R/policies.tsv"
wait
say "===== matched seeds10 COMPLETE ====="
touch "$HERE/results/SEEDS10_MATCHED_DONE"
fi
