#!/bin/bash
# =============================================================================
# run_presets10.sh -- train and evaluate every algorithm under all THREE
#                     published reward presets, on the matched dataset
# =============================================================================
# Sibling of run_matched_seeds10.sh. Same learner, same hyper-parameters, same
# FQE at 30,000 iterations, same selection rule, same 50 evaluation seeds, same
# single simulator configuration. The ONLY thing that varies is the reward.
#
#   3 presets x 5 algorithms x 10 seeds = 150 training runs, 7,500 evaluations.
#   Measured cost basis (matched run, 50 runs): A 9.3 h, B 9.8 h, D 21.6 h.
#   Scaled x3 => A ~28 h, B ~29 h, D ~65 h  =>  ~122 h (~5.1 days).
#
# WHY THE REWARD IS BAKED INTO A DATASET RATHER THAN PASSED AS --preset
# ---------------------------------------------------------------------
# train_offline.py recombines a reward from preset weights, but fqe.py has NO
# --preset flag: it reads d["rewards"] (fqe.py:213, :229). Training
# --preset energy against matched_stat_balanced.npz would therefore have trained
# on the energy reward while FQE ranked that run's checkpoints by the BALANCED
# reward stored in that file -- i.e. checkpoint selection optimising a different
# objective from training, silently, for two of the three presets.
# code/build_presets.py bakes each preset's reward into data/presets/preset_*.npz
# and stores the components as r_*_orig so train_offline.py falls through to the
# stored scalar. Training and FQE then read the identical reward and --preset
# cannot matter. Each dataset's discounted return is gated against the +-50
# target clip at build time (worst observed 42.73, throughput preset).
#
# WHAT THESE PRESETS CAN AND CANNOT SHOW  (measured, read before interpreting)
# ---------------------------------------------------------------------------
# All three presets are essentially blind to station energy:
#     corr(reward, E) = -0.0182 balanced, +0.0238 energy, -0.0507 throughput
#     against -0.4182 for energy-v2, the reward the paper actually uses.
# Cause: R_network's energy term is -0.20*tanh(total_energy/400), and total
# energy here spans 1343-13459 mJ, so tanh saturates to 0.997573-1.000000 with
# sd 4.6e-5 -- a constant. The "energy" preset is the LEAST energy-sensitive of
# the three by this measure. So differences between preset rows on ENERGY are
# expected to be small and may be noise; what this run establishes is the gap
# between the published preset family and Eq. (1), which is a justification for
# Eq. (1) rather than a reward-weight sensitivity analysis.
#
#   ./run_presets10.sh                      # all stages, all presets
#   STAGES=D ./run_presets10.sh             # one or more of A B C D
#   PRESETS=energy ./run_presets10.sh       # a subset of presets
# =============================================================================
set -u

HERE="$(cd "$(dirname "$0")" && pwd)"
V2="$(cd "$HERE/../wifi6-twt-ofdma-v2" && pwd)" || { echo "FATAL: no v2 sibling"; exit 2; }
PY=/home/shuvo/NS3-project/EHRL/bin/python3.11

R="$HERE/results/final/presets10"
LOG="$HERE/results/presets10.log"
DONEF="$HERE/results/PRESETS10_DONE"
STAGES="${STAGES:-ABCD}"
PRESETS="${PRESETS:-balanced energy throughput}"
ALGOS="bc dqn ddqn iql dueling"
SEEDS="42 43 44 45 46 47 48 49 50 51"
ITERS=30000
FQE_PAR=4
EVAL_PAR=3
SEG=qx                       # distinct from mx (matched) and px (reeval)

mkdir -p "$(dirname "$LOG")" "$R" "$HERE/run"
say(){ echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
avail(){ awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo; }

# ---- preflight: prove the fix is present BEFORE burning 122 h --------------
# Anchored so a commented-out line cannot satisfy it.
grep -qE '^[[:space:]]*--sp-aligned --sleep-guard-us 0' "$0" || {
  echo "FATAL: STAGE D does not pass --sp-aligned --sleep-guard-us 0."
  echo "       Table II's configuration; refusing to run."; exit 3; }

[ -x "$PY" ]                       || { echo "FATAL: venv python missing: $PY"; exit 2; }
[ -f "$V2/code/train_offline.py" ] || { echo "FATAL: no $V2/code/train_offline.py"; exit 2; }
[ -f "$V2/code/fqe.py" ]           || { echo "FATAL: no $V2/code/fqe.py"; exit 2; }
[ -f "$V2/code/evaluate.py" ]      || { echo "FATAL: no $V2/code/evaluate.py"; exit 2; }

for P in $PRESETS; do
  for f in "$HERE/data/presets/preset_$P.npz" "$HERE/data/presets/preset_${P}_holdout.npz"; do
    [ -f "$f" ] || { echo "FATAL: missing $f"; echo "       run: $PY code/build_presets.py"; exit 2; }
  done
done

# ---- do not compete with the isolation run; it is the long pole ------------
# Two ns-3-heavy phases on four cores halves the throughput of both.
if [ "${FORCE:-0}" != "1" ]; then
  nsim=0
  for q in /proc/[0-9]*; do
    ex=$(readlink "$q/exe" 2>/dev/null) || continue
    case "$ex" in *scenario4*) nsim=$((nsim+1));; esac
  done
  if [ "$nsim" -gt 0 ] && [ ! -f "$HERE/results/PUBLISHED_REEVAL_DONE" ]; then
    echo "REFUSING: $nsim ns-3 simulators are live and the published re-evaluation"
    echo "  has not written results/PUBLISHED_REEVAL_DONE. Training now would starve"
    echo "  it and this script's own stage D. Wait for it, or set FORCE=1."
    exit 1
  fi
fi

ALPHA=$(tail -1 "$V2/results/best_alpha.txt" 2>/dev/null || echo 0.5)

source "$HERE/lib/resumable.sh"
rr_init "$HERE/state/presets10"
exec 9>"$HERE/run/presets10.lock"
flock -n 9 || { say "another presets10 run holds the lock"; exit 0; }
export RR_NEED_MB=1500 RR_RESERVE_MB=2500

[ -f "$DONEF" ] && { say "already complete ($DONEF exists)"; exit 0; }

say "=== presets10 (re)started: stages=$STAGES presets='$PRESETS' alpha=$ALPHA ==="
say "    data    $HERE/data/presets/preset_<preset>.npz (reward baked in; --preset inert)"
say "    learner $V2/code (invoked in place; v2 is never written to)"
say "    eval    seeds 90000-90049 WITH --sp-aligned --sleep-guard-us 0"

# A truncated npz is still a file; see run_matched_seeds10.sh for the full note.
model_ok(){
  [ -s "$1" ] || return 1
  "$PY" - "$1" >/dev/null 2>&1 <<'PYEOF'
import sys, numpy as np
d = np.load(sys.argv[1], allow_pickle=True)
for k in d.files:
    _ = d[k]
for k in ("state_dim", "action_dim", "algo", "W1", "b1"):
    assert k in d.files, k
PYEOF
}

# ── A: train every (preset, algorithm, seed) ────────────────────────────────
if [[ "$STAGES" == *A* ]]; then
say "STAGE A  training 3 presets x 5 algorithms x 10 seeds = 150 runs"
for P in $PRESETS; do
  DATA="$HERE/data/presets/preset_$P.npz"
  for S in $SEEDS; do
    for A in $ALGOS; do
      OUT="$HERE/data/model_p${P}s${S}_${A}.npz"
      if [ -f "$OUT" ]; then
        if model_ok "$OUT"; then continue; fi
        say "  !! $(basename "$OUT") unreadable (truncated write?); retraining"
        rm -f "$OUT" "$HERE/state/presets10/done/t_${P}_${S}_${A}"
      fi
      rr_run "t_${P}_${S}_${A}" "$HERE" "/dev/null" 0 14400 -- \
        env OMP_NUM_THREADS=2 "$PY" "$V2/code/train_offline.py" --algo "$A" \
          --data "$DATA" --epochs 200 --cql-alpha "$ALPHA" --target-clip 50 --seed "$S" \
          --patience 999 --hidden-dim 128 \
          --milestone-dir "$HERE/data/ms_p${P}s${S}" --milestone-every 50 \
          --ckpt-dir "$HERE/data/ck_p${P}s${S}" --output "$OUT" \
        && say "  trained $P / seed $S / $A"
      model_ok "$OUT" || { say "  !! $P / seed $S / $A produced no usable model"; rm -f "$OUT"; }
    done
  done
done
fi

# ── B: FQE over each (preset, seed)'s milestones ────────────────────────────
if [[ "$STAGES" == *B* ]]; then
say "STAGE B  FQE selection per (preset, seed) (iters=$ITERS, parallel=$FQE_PAR)"
for P in $PRESETS; do
  DATA="$HERE/data/presets/preset_$P.npz"
  HOLD="$HERE/data/presets/preset_${P}_holdout.npz"
  for S in $SEEDS; do
    MS="$HERE/data/ms_p${P}s${S}"
    FQ="$HERE/results/fqe_p${P}s${S}"
    [ -d "$MS" ] || { say "  $P seed $S has no milestones; skipping"; continue; }
    mkdir -p "$FQ"
    mapfile -t POLS < <(ls "$MS"/*.npz 2>/dev/null)
    [ "${#POLS[@]}" -gt 0 ] || { say "  $P seed $S milestone dir empty; skipping"; continue; }
    K=0; PIDS=()
    for Q in "${POLS[@]}"; do
      KEY="fqe_p${P}s${S}_$(basename "$Q" .npz)"
      if ! rr_done "$KEY"; then
        rr_run "$KEY" "$HERE" "/dev/null" 0 7200 -- \
          env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" "$V2/code/fqe.py" \
            --data "$HOLD" --fit-data "$DATA" --policies "$Q" \
            --iters "$ITERS" --log-every 2000 --trace-convergence \
            --out "$FQ/$KEY.json" &
        PIDS+=($!); K=$((K+1))
      fi
      if [ "$K" -ge "$FQE_PAR" ]; then for X in "${PIDS[@]}"; do wait "$X"; done; PIDS=(); K=0; fi
    done
    for X in "${PIDS[@]:-}"; do wait "$X" 2>/dev/null; done
    say "  $P seed $S: $(ls "$FQ"/*.json 2>/dev/null | wc -l) rankings"
  done
done
fi

# ── C: resolve the FQE-best checkpoint per (preset, algorithm, seed) ───────
# Identical rule to the matched run: highest FQE value, drift gate NOT applied.
if [[ "$STAGES" == *C* ]]; then
say "STAGE C  resolving FQE-best checkpoints (drift gate NOT applied)"
"$PY" - "$HERE" "$R" "$PRESETS" <<'PYEOF' | tee -a "$LOG"
import glob, json, os, sys
H, R, presets = sys.argv[1], sys.argv[2], sys.argv[3].split()
ALG = ["bc", "dqn", "ddqn", "iql", "dueling"]
out = []
for P in presets:
    for S in [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]:
        fq = os.path.join(H, "results", f"fqe_p{P}s{S}")
        ms = os.path.join(H, "data", f"ms_p{P}s{S}")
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
                fb = os.path.join(H, "data", f"model_p{P}s{S}_{a}.npz")
                if not os.path.exists(fb):
                    continue
                p, how = fb, "final"
            else:
                how = "fqe"
            out.append((f"{P}/s{S}_{a}", p, how))
os.makedirs(R, exist_ok=True)
with open(os.path.join(R, "policies.tsv"), "w") as f:
    for t, p, h in out:
        f.write(f"{t}\t{p}\t{h}\n")
print(f"    resolved {len(out)} policies "
      f"({sum(1 for _,_,h in out if h=='fqe')} by FQE, "
      f"{sum(1 for _,_,h in out if h=='final')} fell back to final epoch)")
PYEOF
fi

# ── D: evaluate, 50 paired seeds each, ONE simulator configuration ─────────
if [[ "$STAGES" == *D* ]]; then
say "STAGE D  evaluating on 50 paired seeds, aligned with the guard disabled"
[ -f "$R/policies.tsv" ] || { say "FATAL: no $R/policies.tsv -- run STAGE C"; exit 4; }
while IFS=$'\t' read -r tag path how; do
  [ -n "${tag:-}" ] || continue
  d="$R/$tag"; mkdir -p "$d"
  # a shm segment name cannot contain "/" and shorter is safer: balanced->b,
  # energy->e, throughput->t, giving e.g. qxb_s42_dueling
  segtag="$SEG$(echo "$tag" | sed -e 's#^balanced/#b_#' -e 's#^energy/#e_#' -e 's#^throughput/#t_#')"
  have=$(ls "$d"/*.json 2>/dev/null | wc -l)
  [ "$have" -ge 48 ] && continue
  while [ "$(jobs -rp | wc -l)" -ge "$EVAL_PAR" ] || [ "$(avail)" -lt 2500 ]; do sleep 20; done
  say "  start $tag ($how)"
  ( "$PY" "$V2/code/evaluate.py" --policy "learned:$path" --seeds 90000-90049 \
      --sp-aligned --sleep-guard-us 0 \
      --out "$d" --seg "$segtag" --progress-every 0 >> "$LOG" 2>&1
    echo "[$(date '+%F %T')]   finished $tag ($(ls "$d"/*.json 2>/dev/null|wc -l))" >> "$LOG" ) &
done < "$R/policies.tsv"
wait

want=$(wc -l < "$R/policies.tsv")
got=$(ls "$R"/*/*/*.json 2>/dev/null | wc -l)
say "STAGE D finished: $got json for $want policies (target $((want*50)))"
if [ "$got" -lt $((want*50-want*2)) ]; then
  say "INCOMPLETE -- not writing the DONE marker; re-run to fill the gaps"
  exit 5
fi
cat > "$R/PROVENANCE.txt" <<EOF
presets10 -- all three published reward presets on the matched stationary data
built    $(date '+%F %T')
reward   baked into data/presets/preset_<preset>.npz by code/build_presets.py
         balanced (0.40,0.25,0.35)  energy (0.25,0.15,0.60)  throughput (0.55,0.20,0.25)
         components kept as r_*_orig so train_offline.py uses the stored scalar
         and --preset is inert; fqe.py has no --preset flag, which is why the
         reward is baked in rather than recombined per stage.
data     matched stationary collection, 2,406 episodes / 101,052 transitions
eval     seeds 90000-90049, --sp-aligned --sleep-guard-us 0  (evaluate.py does
         NOT record these in its result json; that omission is how Table II once
         mixed two configurations unnoticed, so it is stated here)
caveat   corr(reward, station energy) = -0.0182 / +0.0238 / -0.0507 for
         balanced / energy / throughput, against -0.4182 for energy-v2.
         R_network's energy term saturates. Treat energy differences BETWEEN
         preset rows as near-noise; the informative contrast is preset vs Eq. (1).
EOF
say "===== presets10 COMPLETE ====="
touch "$DONEF"
fi
