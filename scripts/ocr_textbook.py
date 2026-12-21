"""Read the text of a scanned textbook PDF with OCR.

Example:
    python scripts/ocr_textbook.py --pdf data/textbook/biology9.pdf \
        --out data/textbook/biology9_pages.jsonl

The result is a JSON Lines file with one record per page:
    {"pdf_page": 9, "printed_page": 9, "text": "...", "words": 210}

If the run stops part of the way through, run the same command again and it
will continue from where it stopped.

Requirements:
    pip install pypdfium2 pytesseract
    and the Tesseract program itself:
      - Google Colab or Ubuntu: apt-get install -y tesseract-ocr
      - Windows: install it from https://github.com/UB-Mannheim/tesseract/wiki
    For Urdu books, also install the Urdu language pack (tesseract-ocr-urd)
    and pass --lang urd.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ustaad.ocr import ocr_pdf  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="OCR a scanned PDF into one text record per page.")
    parser.add_argument("--pdf", required=True, help="Path to the scanned PDF.")
    parser.add_argument("--out", required=True, help="Where to save the pages (.jsonl).")
    parser.add_argument("--lang", default="eng", help="Tesseract language code, such as eng or urd.")
    parser.add_argument("--dpi", type=int, default=300, help="Image resolution; 300 works well for scanned books.")
    parser.add_argument("--threshold", type=int, default=150,
                        help="Pixels lighter than this become white, which removes light watermarks. Use 0 to turn it off.")
    parser.add_argument("--workers", type=int, default=2, help="Number of pages to read at the same time.")
    parser.add_argument("--first-page", type=int, default=1)
    parser.add_argument("--last-page", type=int, default=None)
    args = parser.parse_args()

    pages = ocr_pdf(args.pdf, args.out, lang=args.lang, dpi=args.dpi, threshold=args.threshold, workers=args.workers,
                    first_page=args.first_page, last_page=args.last_page)

    # A short report, so that pages which failed can be checked by hand.
    weak = [p.pdf_page for p in pages if p.words < 40]
    found = sum(p.printed_page is not None for p in pages)
    print(f"Saved {len(pages)} pages to {args.out}")
    print(f"Printed page number found on {found} of {len(pages)} pages.")
    if weak:
        print(f"Pages with very little text (check these by hand, they may be pictures): {weak}")


if __name__ == "__main__":
    main()
