#!/bin/bash
# =============================================================================
# run_all.sh -- the whole pipeline, in order, resumable.
# =============================================================================
# Every stage skips work already on disk, so an interrupted run is restarted by
# re-invoking this script. Stages are gated on the DONE markers the individual
# runners write, not on exit codes, because an ns-3 worker can die without the
# runner noticing.
#
# Total: roughly 70 h on 8 cores with 4 parallel workers. Stage times are in
# README.md section 8. To rebuild only the paper from frozen results, skip to
# stage 7 with:  ./run_all.sh --paper-only
# =============================================================================
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PY:-python3}"
LOG="$HERE/results/run_all.log"
mkdir -p "$HERE/results"
say(){ echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

paper(){
  # Regenerate the learned rows of Table II straight from the per-world
  # evaluations, rebuild the PDF, then let the two gates check it.
  #
  # This used to call freeze_results.py, which reads the original
  # results/final/ layout. The released tree stores the same evaluations under
  # results/raw-evaluations/, so that call found nothing, wrote an empty
  # frozen.json and still exited 0, and the tables downstream came out empty in
  # silence. freeze_results.py now refuses instead, and this path does not use
  # it.
  say "STAGE 7  regenerate Table II -> pdf -> gates"
  local RE="$HERE/results/raw-evaluations" OUT; OUT="$(mktemp -d)"
  trap 'rm -rf "$OUT"' RETURN
  [ -d "$RE/seeds10_matched" ] || { say "  missing $RE/seeds10_matched"; return 1; }

  "$PY" "$HERE/code/analysis/aggregate_seeds10.py" \
      --root "$RE/seeds10_matched" --hand "$RE/hand_designed_free_choice" \
      --json "$OUT/table2_matched.json" --tex "$OUT/table2_matched.tex" \
      >>"$LOG" 2>&1 || { say "  regenerating table2_matched FAILED"; return 1; }
  say "  table2_matched regenerated from $(find "$RE/seeds10_matched" -name '*.json' | wc -l) evaluations"

  if [ -d "$RE/seeds10_published_reeval" ]; then
    "$PY" "$HERE/code/analysis/aggregate_seeds10.py" \
        --root "$RE/seeds10_published_reeval" --hand "$RE/hand_designed_free_choice" \
        --json "$OUT/table2_published_reeval.json" --tex "$OUT/table2_published_reeval.tex" \
        >>"$LOG" 2>&1 || { say "  regenerating table2_published_reeval FAILED"; return 1; }
    say "  table2_published_reeval regenerated"
  fi

  # Compare, never overwrite. The tracked tables carry provenance paths from
  # the machine that produced them, and a clone that merely checks itself must
  # not leave the working tree looking modified.
  "$PY" - "$OUT/table2_matched.json" "$HERE/results/tables/table2_matched.json" <<'PYCMP' >>"$LOG" 2>&1 || { say "  regenerated numbers differ from results/tables/"; return 1; }
import json, sys
a, b = (json.load(open(f)) for f in sys.argv[1:3])
keys = ("algo","E","sd","throughput","backlog_ms","over3s","ofdma","d_hand_pct","oracle_pct","n_fits","n_seeds")
bad = 0
for ra, rb in zip(sorted(a["rows"], key=lambda r: r["algo"]), sorted(b["rows"], key=lambda r: r["algo"])):
    for k in keys:
        va, vb = ra[k], rb[k]
        ok = abs(va - vb) < 1e-9 if isinstance(va, float) else va == vb
        if not ok:
            print("  %s.%s: regenerated %s vs tracked %s" % (ra["algo"], k, va, vb)); bad += 1
if abs(a["hand_mean_J"] - b["hand_mean_J"]) > 1e-9:
    print("  hand_mean_J differs"); bad += 1
sys.exit(1 if bad else 0)
PYCMP
  say "  regenerated numbers match results/tables/ exactly"

  # The learned block the paper prints must equal the block just regenerated.
  # A mismatch means the paper is quoting numbers the data no longer supports.
  if ! grep -v '^%' "$OUT/table2_matched.tex" | grep -q . ; then
    say "  regenerated table is empty"; return 1
  fi
  local missing=0 line
  while IFS= read -r line; do
    case "$line" in \%*|"") continue ;; esac
    grep -qF -- "$line" "$HERE/paper/tables/tab_main.tex" || { say "  NOT IN PAPER: $line"; missing=1; }
  done < "$OUT/table2_matched.tex"
  [ "$missing" -eq 0 ] || { say "  paper Table II disagrees with the regenerated data"; return 1; }
  say "  every regenerated row matches paper/tables/tab_main.tex"

  ( cd "$HERE/paper" && latexmk -pdf -interaction=nonstopmode main.tex >/dev/null 2>&1 )
  local p; p=$(pdfinfo "$HERE/paper/main.pdf" 2>/dev/null | awk '/^Pages/{print $2}')
  say "  paper built: ${p:-?} pages"

  "$PY" "$HERE/verify/check_claims.py"      >>"$LOG" 2>&1 || { say "  check_claims FAILED"; return 1; }
  "$PY" "$HERE/verify/check_data_claims.py" >>"$LOG" 2>&1 || { say "  check_data_claims FAILED"; return 1; }
  say "  both gates passed"
}

if [ "${1:-}" = "--paper-only" ]; then paper; exit $?; fi

# The stages below re-collect the raw episodes and retrain from scratch: about
# 70 h on 8 cores, and they start from per-episode jsonl logs that this
# repository does not ship. What it ships is everything downstream of that --
# the built datasets, the 12,550 raw evaluations, the trained curves and the
# frozen tables -- which is what --paper-only consumes.
#
# Without this check the run got as far as stage 1, printed `flock: 7: Bad file
# descriptor`, and then died inside 3-build-energy-reward.py on a missing
# data/stat_ofdma.npz. Three screens of output, none of it saying that the
# bare invocation cannot work on a clone.
if [ ! -f "$HERE/data/stat_ofdma.npz" ] && [ ! -f "$HERE/results/FINAL_DONE" ]; then
  say "the raw-collection inputs are not in this repository"
  cat <<EOF
  run_all.sh with no arguments re-runs the whole study from raw episode logs,
  which takes about 70 h and needs data/stat_ofdma.npz. That file is an
  intermediate of the collection stage and is not shipped.

  To rebuild the paper from the frozen results that ARE shipped, which is what
  README.md documents and what reproduces every number in it:

      ./run_all.sh --paper-only

  To re-run the collection too, put the raw episode jsonl logs under data/ and
  invoke this script again; stage 1 writes results/FINAL_DONE when it finishes
  and every later stage skips on its own marker.
EOF
  exit 3
fi

say "===== pipeline start ====="
stage(){ # stage <n> <marker> <script...>
  local n="$1" marker="$2"; shift 2
  if [ -f "$HERE/results/$marker" ]; then say "STAGE $n  already complete ($marker)"; return 0; fi
  say "STAGE $n  $1"
  "$@" || { say "STAGE $n FAILED -- fix, then re-run run_all.sh"; exit 1; }
}

stage 1 FINAL_DONE      "$HERE/collect-scripts/1-collect-dataset.sh"
# Gated on its own output, like every other stage. It used to sit outside the
# stage wrapper and so re-ran on every invocation, including runs where all the
# work was already done.
if [ -f "$HERE/data/stat_e2.npz" ]; then
  say "STAGE 1b  already complete (data/stat_e2.npz)"
else
  say "STAGE 1b  build the energy reward"
  "$PY" "$HERE/collect-scripts/3-build-energy-reward.py" \
    || { say "STAGE 1b FAILED -- fix, then re-run run_all.sh"; exit 1; }
fi
stage 2 SEEDS10_DONE    "$HERE/offline-rl-scripts/1-train-all-seeds.sh"
stage 3 FQE_DONE        "$HERE/offline-rl-scripts/2-select-checkpoints.sh"
stage 4 ROWS_DONE       "$HERE/eval-scripts/1-baseline-rows.sh"
stage 5 HEUR2_DONE      "$HERE/eval-scripts/2-tune-hand-designed.sh"
stage 6 ORIGREWARD_DONE "$HERE/eval-scripts/3-control-reward-repair.sh"
stage 6 NSTA9_DONE      "$HERE/eval-scripts/4-control-solicitation-limit.sh"
paper
say "===== pipeline complete ====="
