"""Save a few labeled pairs as side-by-side pictures, so you can SEE what a pair is.

    python scripts/show_pair_examples.py                 # 2 examples of every label
    python scripts/show_pair_examples.py --label M --n 5
The pictures are written to results/pair_examples/ (left = invoice A, right = invoice B).
"""
import argparse
import json
import sys
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image, ImageDraw, ImageOps  # noqa: E402

from app.config import BASE_DIR, REFERENCE_DB_PATH  # noqa: E402
from app.ml.reference_db import connect  # noqa: E402

MEANING = {"U": "UNIQUE: two different invoices", "D": "DUPLICATE: same invoice, only the scan/copy changed",
           "M": "MODIFIED: same invoice, amount / tax / date was changed"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=str(REFERENCE_DB_PATH.relative_to(BASE_DIR)))
    ap.add_argument("--label", choices=["U", "D", "M"], help="only this label (default: all three)")
    ap.add_argument("--n", type=int, default=2, help="examples per label")
    args = ap.parse_args()

    db_path = (BASE_DIR / args.db).resolve()
    if not db_path.exists():
        print("Dataset not found. Run scripts/build_reference_dataset.py first."); sys.exit(1)
    out = BASE_DIR / "results" / "pair_examples"
    out.mkdir(parents=True, exist_ok=True)
    with closing(connect(db_path)) as con:
        for label in ([args.label] if args.label else ["U", "D", "M"]):
            rows = con.execute(
                "SELECT p.pair_id, p.pair_type, p.split, a.rel_path AS a_path, b.rel_path AS b_path, b.edits AS edits "
                "FROM invoice_pairs p JOIN reference_invoices a ON a.id = p.a_id JOIN reference_invoices b ON b.id = p.b_id "
                "WHERE p.label = ? ORDER BY p.pair_id LIMIT ?", (label, args.n)).fetchall()
            for r in rows:
                height = 1000
                imgs = []
                for rel in (r["a_path"], r["b_path"]):
                    im = ImageOps.exif_transpose(Image.open(BASE_DIR / rel)).convert("RGB")
                    imgs.append(im.resize((int(im.width * height / im.height), height)))
                canvas = Image.new("RGB", (imgs[0].width + imgs[1].width + 30, height + 70), "white")
                canvas.paste(imgs[0], (0, 70)); canvas.paste(imgs[1], (imgs[0].width + 30, 70))
                d = ImageDraw.Draw(canvas)
                d.text((10, 8), f"pair {r['pair_id']}  |  label {label}  |  {MEANING[label]}", fill="black")
                what = ""
                if r["edits"]:
                    what = "  changed: " + ", ".join(f"{e['field']} {e['old']} -> {e['new']}" for e in json.loads(r["edits"]))
                d.text((10, 30), f"type: {r['pair_type']}  |  split: {r['split']}{what}", fill="black")
                d.text((10, 52), "LEFT = invoice A (original)", fill="gray"); d.text((imgs[0].width + 40, 52), "RIGHT = invoice B", fill="gray")
                path = out / f"pair_{label}_{r['pair_id']}.png"
                canvas.save(path)
                print(f"{label}  {path.relative_to(BASE_DIR)}   ({r['pair_type']}){what[:110]}")


if __name__ == "__main__":
    main()