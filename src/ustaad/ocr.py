"""Read text from scanned PDF books with OCR (optical character recognition).

Many Pakistani textbooks are shared online as scanned PDFs, which are photos of
the printed pages. A scanned PDF has no text layer, so a computer cannot search
it or split it into chunks for RAG until the text has been recognised with OCR.

This module turns every page of a PDF into an image, reads the text on it with
Tesseract, cleans up common noise such as website watermarks, and saves one
record per page. Each record keeps both the PDF page number and the page number
printed in the book, so that answers can later point the student to the right
page.

It works in four steps:
1. Render: each PDF page is turned into a greyscale image with pypdfium2.
2. Clean the image: the image is smoothed and every light-grey pixel is turned
   white. The book's text is printed in dark ink, while scanned watermarks are
   usually light grey, so this removes most of the watermark before OCR.
3. Recognise: Tesseract reads the text in the cleaned image.
4. Clean the text: leftover watermark lines and stray symbols are removed, and
   the printed page number is detected from the bottom of the page.
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
import pytesseract
from PIL import Image, ImageFilter

# Lines that contain any of these words are website watermarks, not book text.
DEFAULT_WATERMARKS = ("ilmkidunya", "taleem360", "www.", ".com")


@dataclass
class PageText:
    """The OCR result for one page of the PDF."""

    pdf_page: int  # page number in the PDF file, counted from 1
    printed_page: int | None  # page number printed in the book, if it was found
    text: str  # cleaned text of the page
    words: int  # number of words, useful for spotting blank or failed pages


def render_page(pdf_path: str, page_index: int, dpi: int = 200):
    """Render one PDF page as a greyscale image (page_index counts from 0)."""
    pdf = pdfium.PdfDocument(pdf_path)
    try:
        page = pdf[page_index]
        image = page.render(scale=dpi / 72, grayscale=True).to_pil()
        page.close()
        return image
    finally:
        pdf.close()


def clean_image(image, threshold: int = 150):
    """Remove light-grey marks such as watermarks, keeping only dark text.

    The image is first smoothed with a small median filter, which removes
    speckles from the scan. Then every pixel lighter than `threshold` (on a
    scale from 0 for black to 255 for white) becomes white, and every darker
    pixel becomes black. A threshold of 0 turns this step off.
    """
    if not threshold:
        return image
    pixels = np.array(image.filter(ImageFilter.MedianFilter(3)))
    return Image.fromarray(np.where(pixels < threshold, 0, 255).astype("uint8"))


def clean_text(raw: str, watermarks: tuple[str, ...] = DEFAULT_WATERMARKS) -> tuple[str, int | None]:
    """Remove watermark lines and noise, and find the printed page number.

    Returns the cleaned text and the printed page number (or None).
    """
    lines = [line.strip() for line in raw.splitlines()]

    # The printed page number is usually a line that holds only a number,
    # near the bottom of the page.
    printed_page = None
    for line in reversed(lines[-6:]):
        if re.fullmatch(r"\d{1,3}", line):
            printed_page = int(line)
            break

    kept = []
    for line in lines:
        lowered = line.lower()
        if any(mark in lowered for mark in watermarks):
            continue  # skip watermark lines
        if printed_page is not None and line == str(printed_page):
            continue  # skip the page number itself
        # Skip lines that are mostly symbols, which OCR often produces from pictures.
        letters = sum(ch.isalpha() for ch in line)
        if line and letters < max(2, len(line) * 0.3):
            continue
        kept.append(line)

    # Join lines back together, keeping blank lines between paragraphs.
    text = "\n".join(kept)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text, printed_page


def ocr_page(pdf_path: str, page_index: int, lang: str = "eng", dpi: int = 300,
             threshold: int = 150) -> PageText:
    """Run OCR on one page and return its cleaned text."""
    image = clean_image(render_page(pdf_path, page_index, dpi=dpi), threshold)
    raw = pytesseract.image_to_string(image, lang=lang, config="--psm 3")
    text, printed_page = clean_text(raw)
    return PageText(pdf_page=page_index + 1, printed_page=printed_page, text=text, words=len(text.split()))


def _ocr_page_job(args):
    return ocr_page(*args)


def ocr_pdf(
    pdf_path: str,
    out_path: str,
    lang: str = "eng",
    dpi: int = 300,
    threshold: int = 150,
    workers: int = 2,
    first_page: int = 1,
    last_page: int | None = None,
) -> list[PageText]:
    """Run OCR on a whole PDF and save one JSON record per page to `out_path`.

    The output is a JSON Lines file (one JSON object per line). If the file
    already exists, pages that are already in it are skipped, so a run that
    was stopped part of the way through can simply be started again.
    """
    pdf = pdfium.PdfDocument(pdf_path)
    total = len(pdf)
    pdf.close()
    last_page = min(last_page or total, total)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Resume: read pages that were already done.
    done: dict[int, PageText] = {}
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = PageText(**json.loads(line))
                done[record.pdf_page] = record

    todo = [p for p in range(first_page, last_page + 1) if p not in done]
    print(f"{len(done)} pages already done, {len(todo)} pages to read.")

    jobs = [(pdf_path, p - 1, lang, dpi, threshold) for p in todo]
    with ProcessPoolExecutor(max_workers=workers) as pool, out.open("a", encoding="utf-8") as f:
        for i, result in enumerate(pool.map(_ocr_page_job, jobs), start=1):
            f.write(json.dumps(asdict(result), ensure_ascii=False) + "\n")
            f.flush()  # save every page straight away, so nothing is lost if the run stops
            done[result.pdf_page] = result
            if i % 10 == 0 or i == len(jobs):
                print(f"  read {i}/{len(jobs)} pages")

    pages = [done[p] for p in sorted(done) if first_page <= p <= last_page]

    # Rewrite the file in page order, so it is easy to read later.
    with out.open("w", encoding="utf-8") as f:
        for page in pages:
            f.write(json.dumps(asdict(page), ensure_ascii=False) + "\n")
    return pages


def load_pages(path: str) -> list[PageText]:
    """Load the pages saved by `ocr_pdf`."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [PageText(**json.loads(line)) for line in lines if line.strip()]
