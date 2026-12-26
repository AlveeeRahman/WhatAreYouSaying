#!/bin/sh
# The anonymised supplementary archive: the code and the committed results needed to rebuild every table
# and figure, with identifying strings replaced, then scanned. Nothing is uploaded.
# Usage: sh paper/make_anon_zip.sh [out.zip]   (from the repository root, on a clean tree)
# Writes the archive (default: dist/supplementary-anon.zip) and paper/results/anon_scan.log. Personal strings to
# scan for (people, accounts, email domains, machine and course names) are read from ANON_PATTERNS (default
# logs/anon-patterns.txt, not committed) so that the repository does not name them, and the log numbers them.
# Third-party addresses (the dependencies' own repositories) are kept, and only this project's own names,
# addresses and accounts are replaced.
set -eu
OUT=${1:-dist/supplementary-anon.zip}
PRIVATE=${ANON_PATTERNS:-logs/anon-patterns.txt}
[ -s "$PRIVATE" ] || { echo "no private pattern file at $PRIVATE (one pattern per line, kept out of the repository)"; exit 1; }
STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/supplement" "$(dirname "$OUT")"
git archive HEAD ways paper experiments/hallucination_case.py experiments/common.py requirements.txt pyproject.toml LICENSE \
    | tar -x -C "$STAGE/supplement"
rm -f "$STAGE/supplement/paper/make_anon_zip.sh" "$STAGE/supplement/paper/refs/references.md"
python3 - "$STAGE/supplement" <<'EOF'
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])
subs = [
    (r"(?i)(https?://)?github\.com/AlveeeRahman/[A-Za-z0-9_.-]+", "https://anonymous.example/repository"),
    (r"(Copyright \(c\) \d{4}) .+", r"\1 Anonymous authors"),
    (r"https?://(www\.)?buildforpeople\.dev[^\s\"'<>)\]]*", "https://anonymous.example/site"),
    (r"WhatAreYouSaying", "ANONYMOUS-TOOL"),
    (r"whatareyousaying", "anonymous-tool"),
    (r"Mr Pirate", "Anonymous"),
    (r"noreply@buildforpeople\.dev", "anonymous@example.org"),
]
for p in root.rglob("*"):
    if p.is_file() and (p.suffix in {".py", ".md", ".toml", ".txt", ".json", ".sh", ".cfg", ".csv"} or p.name == "LICENSE"):
        t = p.read_text(errors="replace")
        n = t
        for a, b in subs:
            n = re.sub(a, b, n)
        if n != t:
            p.write_text(n)
EOF
(cd "$STAGE" && rm -f out.zip && zip -q -X -r out.zip supplement)
python3 -c "import sys, tomllib; tomllib.load(open(sys.argv[1], 'rb'))" "$STAGE/supplement/pyproject.toml"
cp "$STAGE/out.zip" "$OUT"
OUT_ABS="$(cd "$(dirname "$OUT")" && pwd)/$(basename "$OUT")"
LOG=paper/results/anon_scan.log
{
  echo "anonymised archive built from $(git rev-parse --short HEAD), $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "files: $(unzip -Z1 "$OUT" | grep -vc '/$')"
  echo "sha256: $(sha256sum "$OUT_ABS" | cut -d' ' -f1)"
  echo "scan of every file in the archive, case-insensitive, for these patterns:"
} > "$LOG"
SCAN="$STAGE/scan"
mkdir -p "$SCAN" && (cd "$SCAN" && unzip -q "$OUT_ABS")
find "$SCAN" -name '*.gz' | while read -r f; do gzip -dc "$f" > "$f.scan.txt"; done
echo "gzip members decompressed for the scan: $(find "$SCAN" -name '*.gz' | wc -l)" >> "$LOG"
FOUND=0
scan() {
  n=$(grep -rIil -- "$1" "$SCAN" | wc -l)
  echo "  $2: $n files" >> "$LOG"
  [ "$n" -eq 0 ] || { FOUND=1; grep -rIil -- "$1" "$SCAN" | sed "s#$SCAN/#    #" >> "$LOG"; }
}
for pat in alveee rahman pirate buildforpeople whatareyousaying '/home/' 'desktop/'; do scan "$pat" "$pat"; done
i=0
while IFS= read -r pat; do
  [ -n "$pat" ] || continue
  i=$((i + 1))
  scan "$pat" "private pattern $i"
done < "$PRIVATE"
if [ "$FOUND" -eq 0 ]; then echo "result: clean" >> "$LOG"; else echo "result: NOT clean" >> "$LOG"; fi
cat "$LOG"
[ "$FOUND" -eq 0 ]
