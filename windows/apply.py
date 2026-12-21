"""Apply an extension to a separate, matching upstream checkout."""
import argparse
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("project", choices=["Lumine2", "March7thAssistant"])
parser.add_argument("--check", action="store_true")
args = parser.parse_args()
source = root / args.project
target = root / "upstream" / args.project
changes = json.loads((source / "changes.json").read_text(encoding="utf8"))
pending = {}
for name, entry in changes["files"].items():
    path = target / name
    template = target / entry.get("template", name)
    text = template.read_text(encoding="utf8")
    if hashlib.sha256(text.encode()).hexdigest() != entry["sha256"]:
        raise SystemExit(f"Unexpected {template}. Use revision {changes['base']}")
    if template != path and path.exists():
        raise SystemExit(f"File exists: {path}")
    lines = text.splitlines(True)
    for start, end, replacement in reversed(entry["edits"]):
        lines[start:end] = replacement
    pending[path] = "".join(lines)
overlay = source / "overlay"
for file in overlay.rglob("*"):
    if file.is_file() and file.suffix in {".py", ".ps1", ".md", ".txt"}:
        path = target / file.relative_to(overlay)
        if path.exists():
            raise SystemExit(f"File exists: {path}")
        pending[path] = file.read_text(encoding="utf8")
for path, text in pending.items():
    if path.suffix == ".py":
        compile(text, str(path), "exec")
if not args.check:
    for path, text in pending.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf8", newline="\n")
print("Checked" if args.check else "Applied", len(pending), "files")
