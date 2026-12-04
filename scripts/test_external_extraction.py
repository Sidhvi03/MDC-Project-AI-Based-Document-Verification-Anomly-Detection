from pathlib import Path
import re

from app.modules.extraction import extract_fields


ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = ROOT / "results" / "ocr_diagnostics"

FIELDS = [
    "invoice_no",
    "invoice_date",
    "seller",
    "net_total",
    "tax_amount",
    "gross_total",
]


def main():

    for path in sorted(
        REPORT_DIR.glob("*_diagnostic.txt")
    ):

        report = path.read_text(encoding="utf-8")

        sections = re.split(
            r"\n-{20,}\n",
            report,
        )

        print("\n" + "=" * 65)
        print(path.name)
        print("=" * 65)

        for section in sections:

            if "RAW OCR TEXT:" not in section:
                continue

            header, raw_text = section.split(
                "RAW OCR TEXT:",
                1,
            )

            variant = re.search(
                r"VARIANT: (.+)",
                header,
            )

            fields = extract_fields(
                raw_text.strip()
            )

            print(
                "\n",
                variant.group(1)
                if variant else "Unknown",
            )

            for field in FIELDS:

                print(
                    f"{field}: {fields.get(field)}"
                )

    print("\nEXTRACTION TEST COMPLETED")


if __name__ == "__main__":
    main()