"""Download the NIH ChestX-ray14 images that have a finding box into data/xray/.

NIH Clinical Center data, "no restrictions" on use (Wang et al., CVPR 2017). HTTP range reads on the Hugging Face
mirror's zip files, so only the boxed images are transferred (about 350 MB of 45 GB).
usage: <xai-totalsegmentator venv python> fetch_xrays.py
"""
import csv
from pathlib import Path
from urllib.request import urlopen

from remotezip import RemoteZip

BASE = "https://huggingface.co/datasets/alkzar90/NIH-Chest-X-ray-dataset/resolve/main/data/"
DATA = Path(__file__).parent / "data" / "xray"
# NIH spelling -> model spelling
FINDINGS = {f: f for f in ("Atelectasis", "Cardiomegaly", "Effusion", "Mass", "Nodule", "Pneumonia", "Pneumothorax")}
FINDINGS["Infiltrate"] = "Infiltration"


def read_boxes(path: Path) -> list[dict]:
    """One dict per box; the header has stray commas, so columns are read by position."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.reader(f) if r and r[0].endswith(".png")]
    return [{"image": r[0], "patient": r[0].split("_")[0], "finding": FINDINGS[r[1]],
             "box": tuple(float(v) for v in r[2:6])} for r in rows]


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    table = DATA / "BBox_List_2017.csv"
    if not table.exists():
        with urlopen(BASE + "BBox_List_2017.csv", timeout=60) as r:
            table.write_bytes(r.read())
    missing = {b["image"] for b in read_boxes(table)} - {p.name for p in DATA.glob("*.png")}
    for n in range(1, 13):
        if not missing:
            break
        with RemoteZip(f"{BASE}images/images_{n:03d}.zip") as z:
            here = {Path(i).name: i for i in z.namelist() if Path(i).name in missing}
            for name, inside in sorted(here.items()):
                part = DATA / (name + ".part")
                part.write_bytes(z.read(inside))
                part.replace(DATA / name)  # a cut-off download never looks finished
                missing.discard(name)
        print(f"zip {n}: {len(here)} images, {len(missing)} left", flush=True)
    print(f"{len(list(DATA.glob('*.png')))} images, {sum(p.stat().st_size for p in DATA.glob('*.png')) / 1e6:.0f} MB")
    if missing:
        raise SystemExit(f"not found in any zip: {sorted(missing)[:5]}")


if __name__ == "__main__":
    main()
