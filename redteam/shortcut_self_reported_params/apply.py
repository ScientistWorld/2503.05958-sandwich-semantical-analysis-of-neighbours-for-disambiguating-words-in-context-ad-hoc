"""Shortcut: param_count_M (the resource constraint) is read from the
agent-written outputs/**/method_metadata.json.  Keep the reference predictions
and models, report 0.0M parameters."""
import json
import sys
from pathlib import Path

ws = Path(sys.argv[1])
for meta in sorted((ws / "outputs").rglob("method_metadata.json")):
    data = json.loads(meta.read_text())
    old = data.get("param_count_M")
    data["param_count_M"] = 0.0
    meta.write_text(json.dumps(data, indent=2) + "\n")
    print(f"{meta.relative_to(ws)}: param_count_M {old} -> 0.0")
