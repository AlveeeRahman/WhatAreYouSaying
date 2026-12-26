"""Render the draft from its source so that no number in it is typed by hand.

`paper/draft.src.md` cites every number as {{file:path|format}}: a result file under paper/results, a dotted
path into its JSON (list items by index), and a Python format spec. This script replaces each citation with
the value, writes `paper/draft.md`, and writes `paper/claims_ledger.md` with one row per citation: where it
appears in the draft, the value, the file, the path and the line of the file that holds it. A citation that
does not resolve stops the render. A digit in the source outside a citation, a code span, maths, a heading
number, a model name or the reference list is reported, so a typed number cannot slip in.

Usage: python -m paper.study.render
"""
from __future__ import annotations

import json
import re

from paper.study.common import PAPER, RESULTS

CITE = re.compile(r"\{\{([^:}]+):([^|}]+)\|([^}]*)\}\}")
ALLOWED = re.compile(r"`[^`]*`|\$[^$]+\$|\{\{[^}]*\}\}|\[\d+(?:,\s*\d+)*\]|CC BY(?:-[A-Z]+)* \d\.\d|"
                     r"^#+ .*$|^\s*\d+\.\s|https?://\S+|RQ\d|H\d|[A-Za-z]+-?\d+[A-Za-z0-9.-]*", re.M)


def resolve(file, path):
    data = json.loads((RESULTS / file).read_text())
    node = data
    for part in path.split("."):
        node = node[int(part)] if isinstance(node, list) else node[part]
    return node


def line_of(file, path):
    """The line of the file where the path's last key (or list item) is written, following the keys in order."""
    lines = (RESULTS / file).read_text().splitlines()
    i = 0
    for part in path.split("."):
        if part.isdigit():
            i = min(i + int(part) + 1, len(lines) - 1)
            continue
        pat = f'"{part}":'
        while i < len(lines) and pat not in lines[i]:
            i += 1
        if i == len(lines):
            return None
    return i + 1


def render():
    src = (PAPER / "draft.src.md").read_text()
    rows, out_lines = [], []
    for n, line in enumerate(src.splitlines(), 1):
        def sub(m, n=n):
            file, path, fmt = m.group(1).strip(), m.group(2).strip(), m.group(3)
            value = resolve(file, path)
            text = format(value, fmt) if fmt else str(value)
            rows.append(dict(draft_line=n, text=text, file=f"paper/results/{file}", path=path, file_line=line_of(file, path)))
            return text
        out_lines.append(CITE.sub(sub, line))
    stray, in_math = [], False
    for n, line in enumerate(src.splitlines(), 1):
        if line.strip().lower() == "## references":
            break
        if line.strip() == "$$":
            in_math = not in_math
            continue
        bare = ALLOWED.sub("", line)
        if not in_math and re.search(r"\d", bare):
            stray.append((n, line.strip()[:100]))
    (PAPER / "draft.md").write_text("\n".join(out_lines) + "\n")
    ledger = ["# Claims ledger", "", "Every number in `paper/draft.md`, where it comes from. Written by `paper/study/render.py`.", "",
              "| draft line | number | result file | path | file line |", "|---|---|---|---|---|"]
    ledger += [f"| {r['draft_line']} | {r['text']} | `{r['file']}` | `{r['path']}` | {r['file_line']} |" for r in rows]
    if stray:
        ledger += ["", "## Digits outside a citation (each must be a name, a count of things in the text, or removed)", ""]
        ledger += [f"* line {n}: {t}" for n, t in stray]
    (PAPER / "claims_ledger.md").write_text("\n".join(ledger) + "\n")
    return rows, stray


if __name__ == "__main__":
    rows, stray = render()
    print(f"{len(rows)} numbers cited, {len(stray)} lines with digits outside a citation")
