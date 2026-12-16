#!/bin/bash
# =============================================================================
# make_manifest.sh -- rewrite MANIFEST.sha256 over every tracked file.
# =============================================================================
# WHAT THIS IS FOR
#   MANIFEST.sha256 is what a reader runs to tell whether the copy they have is
#   the copy that produced the numbers. That only works if it is current, and
#   before this script existed nothing kept it current: it was written once at
#   release time and then drifted silently every time a figure or a script
#   changed. Five entries were already wrong when this was added.
#
# WHAT IT READS AND WRITES
#   Reads  : every file `git ls-files` lists, which is the whole repository
#            except genuine build scratch (see .gitignore). It is not a
#            hand-kept subset, so a new file is covered the moment it is added.
#   Writes : MANIFEST.sha256, in `sha256sum -c` format with a ./ prefix, sorted,
#            with the manifest itself left out (a file cannot hash itself).
#
# HOW IT FITS WITH THE REST
#   verify/check_claims.py fails if the manifest does not match the tree, and
#   names this script in the failure. So the order after changing anything is:
#       ./verify/make_manifest.sh && python3 verify/check_claims.py
#   Run it LAST, after the paper is rebuilt, or it will hash the old main.pdf.
#
# USAGE
#   ./verify/make_manifest.sh            # rewrite it
#   sha256sum -c MANIFEST.sha256         # what a reader runs to check a copy
# =============================================================================
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HERE"

git rev-parse --git-dir >/dev/null 2>&1 || {
  echo "not a git checkout, so there is no file list to hash" >&2; exit 2; }

TMP="$(mktemp "${TMPDIR:-/tmp}/manifest.XXXXXX")"
trap 'rm -f "$TMP"' EXIT

# -z throughout, so a path with a space or a newline in it cannot split a line.
git ls-files -z \
  | grep -zv '^MANIFEST\.sha256$' \
  | sort -z \
  | xargs -0 sha256sum \
  | sed 's|  |  ./|' > "$TMP"

mv "$TMP" MANIFEST.sha256
trap - EXIT
echo "MANIFEST.sha256: $(wc -l < MANIFEST.sha256) files"
