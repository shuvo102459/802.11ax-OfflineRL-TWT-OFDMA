#!/bin/bash
# =============================================================================
# check_camera_ready.sh -- build the NAMED version and assert it still fits.
# =============================================================================
# WHAT THIS IS FOR
#   paper/main.tex carries \anontrue, so every ordinary build is the anonymous
#   submission PDF and every ordinary check reads that one. The named build is
#   taller by the height of the author block, and nothing rebuilt it, so it went
#   from 9 pages to 10 without a single check noticing. This script is the check
#   that notices. Run it whenever the paper's length changes.
#
# WHAT IT READS AND WRITES
#   Reads  : paper/ (main.tex, sections, tables, figures, refs.bib and the
#            IEEEtran class and style), copied into a scratch directory so the
#            repository's own build is never touched and stays anonymous.
#   Writes : nothing in the repository. The scratch directory is deleted on
#            exit, success or failure.
#
# HOW IT FITS WITH THE REST
#   verify/check_claims.py enforces the 9-page limit on the ANONYMOUS build.
#   This enforces it on the other one. Both limits are SECON's, and failing
#   either is a reject without review, so both are checked rather than assumed.
#
# USAGE
#   ./verify/check_camera_ready.sh         # exit 0 if the named build fits
#   PAGE_LIMIT=10 ./verify/check_camera_ready.sh
# =============================================================================
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
LIMIT="${PAGE_LIMIT:-9}"

command -v pdflatex >/dev/null || { echo "no pdflatex on PATH" >&2; exit 2; }

W="$(mktemp -d "${TMPDIR:-/tmp}/cameraready.XXXXXX")"
trap 'rm -rf "$W"' EXIT

cp -r "$HERE/paper/main.tex" "$HERE/paper/sections" "$HERE/paper/tables" \
      "$HERE/paper/figures" "$HERE/paper/refs.bib" "$W/"
# the class and the bibliography style ship with the paper, so the scratch
# build does not depend on what happens to be installed on this machine
cp "$HERE/paper/"*.cls "$HERE/paper/"*.bst "$W/" 2>/dev/null || true

# \anontrue -> \anonfalse ONLY in the copy
sed -i 's/^\\anontrue$/\\anonfalse/' "$W/main.tex"
grep -q '^\\anonfalse$' "$W/main.tex" || {
  echo "main.tex has no \\anontrue line to flip; has the toggle been removed?" >&2
  exit 2; }

cd "$W"
pdflatex -interaction=nonstopmode main.tex >/dev/null 2>&1 || true
bibtex main >/dev/null 2>&1 || true
pdflatex -interaction=nonstopmode main.tex >/dev/null 2>&1 || true
pdflatex -interaction=nonstopmode main.tex >/dev/null 2>&1 || true
[ -f main.pdf ] || { echo "the named build did not produce a pdf; see $W/main.log" >&2; exit 1; }

PAGES="$(pdfinfo main.pdf | awk '/^Pages:/{print $2}')"
# the author block is the whole point of this build, so check it is really there
NAMED="$(pdftotext main.pdf - | grep -ci 'txstate.edu' || true)"

if [ "$PAGES" -le "$LIMIT" ] && [ "$NAMED" -ge 1 ]; then
  echo "PASS  camera-ready: $PAGES pages (limit $LIMIT), author block present"
  exit 0
fi
[ "$NAMED" -ge 1 ] || echo "**FAIL**  camera-ready: no author block in the named build"
[ "$PAGES" -le "$LIMIT" ] || echo "**FAIL**  camera-ready: $PAGES pages, limit $LIMIT"
exit 1
