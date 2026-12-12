"""Download named cases of the TotalSegmentator dataset v2.0.1 (CC BY 4.0) into data/<case>/.

HTTP range reads on the official Zenodo zip, so only the CT and the organ masks listed here are transferred.
usage: <xai-totalsegmentator venv python> fetch_cases.py s0236 s0244 ...
"""
import re
import sys
from pathlib import Path

from remotezip import RemoteZip

URL = "https://zenodo.org/records/10047292/files/Totalsegmentator_dataset_v201.zip?download=1"
ORGANS = ("liver", "pancreas", "spleen", "kidney_right", "kidney_left", "gallbladder", "stomach", "aorta",
          "inferior_vena_cava", "urinary_bladder")
DATA = Path(__file__).parent / "data"


def main(cases: list[str]) -> None:
    if not cases or not all(re.fullmatch(r"s\d{4}", c) for c in cases):
        sys.exit("give case ids such as s0236")
    with RemoteZip(URL) as z:
        names = set(z.namelist())
        for case in cases:
            for f in ["ct.nii.gz"] + [f"segmentations/{o}.nii.gz" for o in ORGANS]:
                dst = DATA / case / f
                if dst.exists() or f"{case}/{f}" not in names:
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                part = dst.with_name(dst.name + ".part")
                part.write_bytes(z.read(f"{case}/{f}"))
                part.replace(dst)  # a cut-off download never looks finished
            print(f"{case}: {sum(p.stat().st_size for p in (DATA / case).rglob('*.gz')) / 1e6:.0f} MB", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
