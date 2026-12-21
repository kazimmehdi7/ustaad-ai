"""Retrieval-augmented generation (RAG): find the right textbook passage for a question.

The textbook text (one record per page, made by `ustaad.ocr`) is split into
small overlapping chunks. Each chunk is turned into an embedding, which is a
list of numbers that represents its meaning, and the embeddings are stored in a
FAISS index. For a new question, the question is embedded in the same way and
FAISS returns the chunks whose meaning is closest. Those chunks are then given
to the language model as context.

The default embedding model is BAAI/bge-m3, which is multilingual, so a
question asked in Urdu can still find a passage written in English.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-m3"


@dataclass
class Chunk:
    """A short passage of the textbook."""

    chunk_id: str  # for example "p045_c1": the second chunk of book page 45
    page: int  # the page number printed in the book
    text: str


def load_pages(path: str) -> list[dict]:
    """Load the pages saved by `ustaad.ocr.ocr_pdf` (one JSON object per line)."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def make_chunks(
    pages: list[dict],
    words_per_chunk: int = 200,
    overlap: int = 50,
    page_offset: int = 1,
    min_words: int = 25,
) -> list[Chunk]:
    """Split every page into chunks of about `words_per_chunk` words.

    Neighbouring chunks share `overlap` words, so that a sentence cut at the end
    of one chunk is still whole in the next. Chunks never cross a page break,
    so every chunk belongs to exactly one book page.

    The book page is worked out as the PDF page plus `page_offset`, because the
    page numbers that OCR reads at the bottom of a page are sometimes wrong.
    Pages with fewer than `min_words` words, such as covers and full-page
    pictures, are skipped.
    """
    step = max(1, words_per_chunk - overlap)
    chunks = []
    for page in pages:
        text = re.sub(r"\s+", " ", page["text"]).strip()
        words = text.split()
        if len(words) < min_words:
            continue
        book_page = page["pdf_page"] + page_offset
        for i, start in enumerate(range(0, len(words), step)):
            piece = words[start:start + words_per_chunk]
            if len(piece) < min_words and i > 0:
                break  # the last tiny piece is already inside the previous chunk
            chunks.append(Chunk(chunk_id=f"p{book_page:03d}_c{i}", page=book_page, text=" ".join(piece)))
            if start + words_per_chunk >= len(words):
                break
    return chunks


class Retriever:
    """Embeds chunks and finds the ones closest in meaning to a question."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL, encode=None, max_seq_length: int = 512):
        """Create a retriever.

        By default the embeddings come from a sentence-transformers model. For
        tests, any function that turns a list of texts into a 2-D array of
        vectors can be passed as `encode` instead.
        """
        self.chunks: list[Chunk] = []
        self.index = None
        if encode is not None:
            self._encode = encode
        else:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(model_name)
            model.max_seq_length = max_seq_length
            try:
                import torch

                if torch.cuda.is_available():
                    model = model.half()  # half precision is faster and uses less GPU memory
            except ImportError:
                pass
            self._model = model
            self._encode = lambda texts: model.encode(
                texts, batch_size=16, normalize_embeddings=True, show_progress_bar=len(texts) > 50
            )

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = np.asarray(self._encode(texts), dtype="float32")
        # Normalise, so that the inner product equals cosine similarity.
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.clip(norms, 1e-12, None)

    def build(self, chunks: list[Chunk]) -> None:
        """Embed all chunks and store them in a FAISS index."""
        import faiss

        self.chunks = list(chunks)
        vectors = self.embed([c.text for c in self.chunks])
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def search(self, question: str, k: int = 3) -> list[tuple[Chunk, float]]:
        """Return the `k` chunks closest in meaning to the question, with their scores."""
        return self.search_many([question], k)[0]

    def search_many(self, questions: list[str], k: int = 3) -> list[list[tuple[Chunk, float]]]:
        """Search for many questions at once, which is much faster on a GPU."""
        scores, ids = self.index.search(self.embed(questions), k)
        return [[(self.chunks[i], float(s)) for i, s in zip(row_ids, row_scores) if i >= 0]
                for row_ids, row_scores in zip(ids, scores)]

    def save(self, folder: str) -> None:
        """Save the index and chunks, so they do not have to be embedded again."""
        import faiss

        out = Path(folder)
        out.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(out / "index.faiss"))
        with (out / "chunks.jsonl").open("w", encoding="utf-8") as f:
            for chunk in self.chunks:
                f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")

    def load(self, folder: str) -> None:
        """Load an index saved with `save`."""
        import faiss

        folder = Path(folder)
        self.index = faiss.read_index(str(folder / "index.faiss"))
        lines = (folder / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
        self.chunks = [Chunk(**json.loads(line)) for line in lines if line.strip()]


def format_context(hits: list[tuple[Chunk, float]]) -> str:
    """Join retrieved chunks into one block of text for the prompt, each labelled with its page."""
    return "\n\n".join(f"[Textbook page {chunk.page}] {chunk.text}" for chunk, _ in hits)


def is_hit(gold_page: int, retrieved_pages: list[int], tolerance: int = 0) -> bool:
    """True if any retrieved page is within `tolerance` pages of the correct page."""
    return any(abs(page - gold_page) <= tolerance for page in retrieved_pages)


def recall_at_k(gold_pages: list[int], retrieved: list[list[int]], k: int, tolerance: int = 0) -> float:
    """Share of questions whose correct page is among the top `k` retrieved pages."""
    if not gold_pages:
        return 0.0
    hits = sum(is_hit(gold, pages[:k], tolerance) for gold, pages in zip(gold_pages, retrieved))
    return hits / len(gold_pages)
