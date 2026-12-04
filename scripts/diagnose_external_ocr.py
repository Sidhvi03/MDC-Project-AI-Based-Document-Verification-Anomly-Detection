from pathlib import Path

from PIL import Image, ImageOps, ImageEnhance
import pytesseract

from app.config import TESSERACT_CMD
from app.modules.extraction import extract_fields


if TESSERACT_CMD:
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

OUTPUT_DIR = ROOT / "results" / "ocr_diagnostics"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FILES = [
    "batch1-0001.jpg",
    "batch2-0730.jpg",
    "batch3-0750.jpg",
]

PSM_MODES = [3, 4, 6, 11]

FIELDS = [
    "invoice_no",
    "invoice_date",
    "seller",
    "net_total",
    "tax_amount",
    "gross_total",
]


def find_image(filename):

    matches = sorted(DATA_DIR.rglob(filename))

    if not matches:
        raise FileNotFoundError(filename)

    if len(matches) > 1:
        print("Multiple matching paths:")

        for path in matches:
            print(path)

        selected = input(
            "Enter the full path of the original image: "
        ).strip().strip('"')

        path = Path(selected)

        if not path.is_file():
            raise FileNotFoundError(path)

        return path

    return matches[0]


def diagnose_image(path):

    with Image.open(path) as image:

        gray = ImageOps.exif_transpose(
            image
        ).convert("L")

        enhanced = ImageEnhance.Contrast(
            gray
        ).enhance(1.35)

    variants = {
        "grayscale": gray,
        "enhanced": enhanced,
    }

    report = []

    report.append("=" * 70)
    report.append(f"FILE: {path.name}")
    report.append(f"PATH: {path}")
    report.append(f"SIZE: {gray.size}")
    report.append("=" * 70)

    for variant_name, image in variants.items():

        for psm in PSM_MODES:

            print(
                f"Processing {path.name} | "
                f"{variant_name} | PSM {psm}"
            )

            data = pytesseract.image_to_data(
                image,
                config=f"--psm {psm}",
                output_type=pytesseract.Output.DICT,
            )

            lines = []
            current_line = []
            previous_key = None
            confidences = []

            for i, value in enumerate(data["text"]):

                word = str(value).strip()

                if not word:
                    continue

                key = (
                    data["block_num"][i],
                    data["par_num"][i],
                    data["line_num"][i],
                )

                if key != previous_key and current_line:

                    lines.append(
                        " ".join(current_line)
                    )

                    current_line = []

                current_line.append(word)
                previous_key = key

                confidence = float(data["conf"][i])

                if confidence >= 0:
                    confidences.append(confidence)

            if current_line:
                lines.append(" ".join(current_line))

            text = "\n".join(lines)

            mean_conf = (
                sum(confidences) / len(confidences)
                if confidences else 0.0
            )

            fields = extract_fields(text)

            report.append("\n" + "-" * 70)

            report.append(
                f"VARIANT: {variant_name} | PSM: {psm}"
            )

            report.append(
                f"WORDS: {len(confidences)}"
            )

            report.append(
                f"MEAN CONFIDENCE: {mean_conf:.2f}%"
            )

            report.append("\nEXTRACTED FIELDS:")

            for field in FIELDS:

                report.append(
                    f"{field}: {fields.get(field)}"
                )

            report.append("\nRAW OCR TEXT:")
            report.append(text)

    output_path = (
        OUTPUT_DIR / f"{path.stem}_diagnostic.txt"
    )

    output_path.write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print(f"Report saved: {output_path}")


def main():

    for filename in FILES:

        path = find_image(filename)
        diagnose_image(path)

    print("\nOCR DIAGNOSTICS COMPLETED")
    print(f"Reports folder: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()