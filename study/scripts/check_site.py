"""CI check for the static viewer: data.json parses and every image it references exists."""
import json
import sys
from pathlib import Path

SITE = Path("site")
data = json.loads((SITE / "data.json").read_text())
paths = [p for c in data["cases"] for p in c["images"].values()]
paths += [r["img"] for c in data["cases"] for row in c["cascade"].values() for r in row]
missing = [p for p in paths if not (SITE / p).is_file()]
print(f"{len(data['cases'])} case/organ pairs, {len(paths)} images, {len(missing)} missing")
sys.exit(1 if missing or not data["cases"] else 0)
