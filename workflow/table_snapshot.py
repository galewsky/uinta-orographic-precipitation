"""Extract numerical cells for comparing an optional local supplement, with no writes."""

import re
from pathlib import Path


def parse(path):
    # Keep reported precision and distinguish missing entries from zero.
    tables = {}
    sections = re.split(r"\\topic\{Table S\d+\.", Path(path).read_text())[1:]
    assert len(sections) == 11
    for i, b in enumerate(sections, 1):
        lines = b.split(r"\end{tabular")[0].splitlines()
        rows = []
        for line in lines:
            if not line.strip().endswith(r"\\") or "&" not in line:
                continue
            row = [x.strip() for x in line.strip()[:-2].split("&")]
            if not re.search(r"^[\$\{\-]*\d", row[1 if i not in (1, 2) else 2]):
                continue
            rows.append(row)
        tables[str(i)] = rows
    assert [len(x) for x in tables.values()] == [23, 10, 5, 11, 23, 10, 10, 11, 8, 9, 7], [
        (n, len(x)) for n, x in tables.items()
    ]
    return tables


if __name__ == "__main__":
    import json
    import sys

    print(json.dumps(parse(sys.argv[1]), indent=2))
