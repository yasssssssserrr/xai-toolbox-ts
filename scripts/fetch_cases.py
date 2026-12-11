"""Fetch a few test-split cases from the official TotalSegmentator v2.0.1 Zenodo zip (CC BY 4.0)
using HTTP range reads, so only the needed files (~15-50 MB per case) are downloaded."""
import argparse
import csv
import io
from pathlib import Path

from remotezip import RemoteZip

URL = "https://zenodo.org/records/10047292/files/Totalsegmentator_dataset_v201.zip?download=1"
ORGANS = ("liver", "pancreas", "kidney_left", "kidney_right")
MIN_MASK_BYTES = 3000  # an empty compressed mask is ~1-2 kB; skip cases where a target organ is absent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--list-only", action="store_true")
    a = ap.parse_args()
    with RemoteZip(URL) as z:
        meta = list(csv.DictReader(io.TextIOWrapper(z.open("meta.csv"), encoding="utf-8-sig"), delimiter=";"))
        sizes = {i.filename: i.compress_size for i in z.infolist()}
        picked = [
            m for m in sorted(meta, key=lambda m: m["image_id"])
            if m["split"] == "test" and "abdomen" in m["study_type"]
            and all(sizes.get(f"{m['image_id']}/segmentations/{o}.nii.gz", 0) > MIN_MASK_BYTES for o in ORGANS)
        ][: a.n]
        for m in picked:
            sid = m["image_id"]
            print(sid, m["study_type"], m["manufacturer"], m["pathology"], f"{sizes[sid + '/ct.nii.gz'] / 1e6:.0f} MB")
            if a.list_only:
                continue
            for f in ["ct.nii.gz"] + [f"segmentations/{o}.nii.gz" for o in ORGANS]:
                dst = a.out / sid / f
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists():
                    dst.write_bytes(z.read(f"{sid}/{f}"))
        (a.out).mkdir(exist_ok=True)
        (a.out / "meta.csv").write_bytes(z.read("meta.csv"))


if __name__ == "__main__":
    main()
