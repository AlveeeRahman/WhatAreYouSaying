#!/bin/sh
# Rebuild every table and figure of the paper from the committed result files. No model runs here: the
# model passes wrote the result files, and their provenance records say how. Run from the repository root.
#   sh paper/reproduce.sh           rebuild in place
#   sh paper/reproduce.sh --check   rebuild in a clean copy of HEAD and compare every file under paper/results
#                                   and paper/figures, the draft and the claims ledger with the committed ones, byte for byte
set -eu
PY=${PY:-python}
if [ "${1:-}" = "--check" ]; then
  T=$(mktemp -d)
  trap 'rm -rf "$T"' EXIT
  mkdir -p "$T/rebuilt" "$T/committed"
  C=$(git rev-parse --short HEAD)
  git archive "$C" | tar -x -C "$T/rebuilt"
  git archive "$C" paper | tar -x -C "$T/committed"
  (cd "$T/rebuilt" && PY="$PY" sh paper/reproduce.sh > "$T/rebuild.log" 2>&1) || { tail -20 "$T/rebuild.log"; exit 1; }
  if diff -r "$T/committed/paper/results" "$T/rebuilt/paper/results" > "$T/diff.txt" \
     && { [ ! -d "$T/committed/paper/figures" ] || diff -r "$T/committed/paper/figures" "$T/rebuilt/paper/figures" >> "$T/diff.txt"; } \
     && { [ ! -f "$T/committed/paper/draft.md" ] || diff "$T/committed/paper/draft.md" "$T/rebuilt/paper/draft.md" >> "$T/diff.txt"; } \
     && { [ ! -f "$T/committed/paper/claims_ledger.md" ] || diff "$T/committed/paper/claims_ledger.md" "$T/rebuilt/paper/claims_ledger.md" >> "$T/diff.txt"; }; then
    echo "reproduce check: every file under paper/results and paper/figures rebuilt byte-identical from $C"
  else
    echo "reproduce check: files differ"; head -40 "$T/diff.txt"; exit 1
  fi
  exit 0
fi
has() { ls $1 > /dev/null 2>&1; }
if has "paper/results/rq1/dev/scores__*.csv.gz"; then
  $PY -m paper.study.tables rq1 dev --boot 2000 > /dev/null
  $PY -m paper.study.tables fit dev
fi
if has "paper/results/rq1/test/scores__*.csv.gz"; then
  $PY -m paper.study.tables rq1 test --boot 2000 > /dev/null
  $PY -m paper.study.tables tests test --boot 10000 > /dev/null
fi
if has "paper/results/rq2/dev/scores__*.csv.gz"; then
  $PY -m paper.study.tables_rq2 dev --boot 2000 > /dev/null
fi
if has "paper/results/rq2/test/scores__*.csv.gz"; then
  $PY -m paper.study.tables_rq2 test --boot 2000 > /dev/null
  $PY -m paper.study.tables_rq2 test --tests --boot 10000 > /dev/null
fi
if has "paper/results/rq*/test/tests.json"; then $PY -m paper.study.family test; fi
if [ -f paper/study/sanity_tables.py ]; then $PY -m paper.study.sanity_tables; fi
if [ -f paper/study/figures.py ]; then $PY -m paper.study.figures; fi
$PY -m paper.study.facts
if [ -f paper/draft.src.md ]; then $PY -m paper.study.render; fi
echo "rebuilt the tables and figures from the committed results"
