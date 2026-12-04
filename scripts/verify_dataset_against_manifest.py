"""Check that the images in data/reference/images are exactly the Batch 1 images of the dataset audit.

Compares the SHA-256 of every project image with data/audit/dataset_manifest.csv (made by the dataset audit).
Run from the project root:   python scripts/verify_dataset_against_manifest.py
"""
import csv
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import BASE_DIR, REFERENCE_IMAGES_DIR  # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    found = sorted((BASE_DIR / "data" / "audit").glob("dataset_manifest*.csv"))
    if not found:
        print("data/audit/dataset_manifest.csv not found."); sys.exit(1)
    with open(found[0], encoding="utf-8-sig", newline="") as fh:
        manifest = list(csv.DictReader(fh))
    batch1 = {r["sha256"] for r in manifest if r["relative_path"].replace("/", "\\").startswith("archive\\batch_1\\batch_1\\")}
    project = {}
    for p in sorted(REFERENCE_IMAGES_DIR.rglob("*")):
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            project[p.name] = sha256(p)
    hashes = set(project.values())
    print(f"project images           : {len(project)}")
    print(f"manifest Batch 1 images  : {len(batch1)}")
    print(f"project images found in manifest Batch 1 : {len(hashes & batch1)} of {len(hashes)}")
    print(f"manifest Batch 1 images missing from project: {len(batch1 - hashes)}")
    print("RESULT:", "IDENTICAL" if hashes == batch1 else "DIFFERENT")


if __name__ == "__main__":
    main()