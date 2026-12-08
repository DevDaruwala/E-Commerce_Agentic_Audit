"""Write the closed list of law names found in the library split (run once).

Run:  python tools/make_law_list.py
Output: knowledge/law_names.yaml  (sorted, so a git diff shows only real changes)
"""
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
LIBRARY = ROOT / "data" / "splits" / "library.jsonl"
OUT = ROOT / "knowledge" / "law_names.yaml"

laws = set()
with open(LIBRARY) as f:
    for line in f:
        laws.update(json.loads(line)["law_names"])

with open(OUT, "w") as f:
    f.write("# Closed list of law names in the LIBRARY split (made by tools/make_law_list.py).\n")
    f.write("# RiskAssessment only accepts these names.\n")
    yaml.safe_dump({"law_names": sorted(laws)}, f, sort_keys=False, allow_unicode=True)

print(f"{len(laws)} law names written to {OUT}")
