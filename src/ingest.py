"""
src/ingest.py
─────────────
Ingestion pipeline for the Vehicle Specification Extraction system.

Adapted from the ArXiv RAG ingestion pattern, with two domain-specific changes:
  1. Section-aware metadata — service manuals are organised into numbered
     SECTION blocks (e.g. "SECTION 204-01A: Front Suspension"). We tag every
     chunk with its enclosing section so retrieval can surface the right
     spec table even when the query doesn't share vocabulary with the chunk.
  2. Table-preserving chunking — torque/capacity spec tables are short,
     dense, and easily severed by naive character-based splitting. We chunk
     by PAGE first (manual pages are already short, self-contained spec
     blocks) and only fall back to recursive character splitting for pages
     that exceed the chunk size (long procedural text pages).

Run:
    python -m src.ingest                     # processes all PDFs in data/raw_pdfs/
    python -m src.ingest --pdf path/to.pdf   # single-file mode
    python -m src.ingest --reset             # wipe collection and re-ingest
"""

from __future__ import annotations

import argparse
import hashlib
import re
import time
from pathlib import Path

import chromadb
import fitz  # PyMuPDF
from chromadb.config import Settings
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from loguru import logger
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

load_dotenv()

# ─── Configuration ────────────────────────────────────────────────────────────

PDF_DIR = Path("data/raw_pdfs")
CHROMA_PATH = Path("chroma_db")
COLLECTION_NAME = "vehicle_specs"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
# Pages in this manual are short (one spec table or one procedure step each).
# We chunk by page first; only pages longer than MAX_PAGE_CHARS get further
# split, with overlap to avoid severing a spec row at the boundary.
MAX_PAGE_CHARS = 1200
CHUNK_OVERLAP = 100
EMBED_BATCH_SIZE = 64

_GARBAGE_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SECTION_RE = re.compile(r"SECTION\s+([\d\-A-Z]+):\s*([^\n]+)")


# ─── Metadata Extraction ─────────────────────────────────────────────────────

def _extract_section(text: str) -> tuple[str, str]:
    """
    Pull the enclosing manual section code + title from page text.
    Service manual pages consistently carry a 'SECTION 204-01A: Front
    Suspension' header — this is far more reliable than title-by-font-size
    heuristics, since spec/procedure pages rarely have a distinct title font.

    Returns:
        (section_code, section_title) — both "Unknown" if no match found.
    """
    match = _SECTION_RE.search(text)
    if match:
        return match.group(1).strip(), match.group(2).strip()
    return "Unknown", "Unknown"


def _extract_doc_title(doc: fitz.Document, pdf_path: Path) -> str:
    """Document-level title — from PDF metadata, falling back to filename."""
    meta = doc.metadata or {}
    title = meta.get("title", "").strip()
    return title.replace("_", " ") if title else pdf_path.stem.replace("_", " ")


def _looks_like_spec_table(text: str) -> bool:
    """
    Heuristic flag: does this page contain a torque/capacity spec table?
    Used to tag chunks so retrieval/generation can weight them appropriately.
    Service manual spec tables consistently include unit tokens (Nm, lb-ft,
    lb-in) in a column header row.
    """
    return bool(re.search(r"\bNm\b.{0,20}\blb-ft\b|\bNm\b.{0,20}\blb-in\b", text))


# ─── PDF Loading ─────────────────────────────────────────────────────────────

def load_pdf(pdf_path: Path) -> list[dict]:
    """
    Load a single PDF and return one dict per page.

    Each dict has:
        text            (str)  — cleaned page text
        doc_title       (str)  — manual title (e.g. "Ford F150 2013-2014 ...")
        section_code    (str)  — e.g. "204-01A"
        section_title   (str)  — e.g. "Front Suspension — Rear Wheel Drive (RWD)"
        page            (int)  — 1-indexed page number
        is_spec_table   (bool) — heuristic flag for torque/capacity tables
        source          (str)  — absolute file path

    Raises:
        ValueError   — if the PDF yields zero extractable text.
        RuntimeError — on any fitz-level error.
    """
    try:
        doc = fitz.open(str(pdf_path))
    except Exception as exc:
        raise RuntimeError(f"Failed to open PDF '{pdf_path}': {exc}") from exc

    doc_title = _extract_doc_title(doc, pdf_path)

    pages: list[dict] = []
    last_section_code, last_section_title = "Unknown", "Unknown"

    for page_idx in range(doc.page_count):
        try:
            raw_text = doc[page_idx].get_text("text")
        except Exception as exc:
            logger.warning(f"[{pdf_path.name}] Page {page_idx + 1} failed to extract: {exc}")
            continue

        cleaned = _GARBAGE_RE.sub("", raw_text).strip()
        if not cleaned:
            continue  # skip blank / image-only pages

        # Section headers don't repeat on every page of a section — carry
        # forward the last seen section until a new one appears.
        section_code, section_title = _extract_section(cleaned)
        if section_code == "Unknown":
            section_code, section_title = last_section_code, last_section_title
        else:
            last_section_code, last_section_title = section_code, section_title

        pages.append(
            {
                "text": cleaned,
                "doc_title": doc_title,
                "section_code": section_code,
                "section_title": section_title,
                "page": page_idx + 1,
                "is_spec_table": _looks_like_spec_table(cleaned),
                "source": str(pdf_path.resolve()),
            }
        )

    doc.close()

    if not pages:
        raise ValueError(f"No extractable text found in '{pdf_path}'. Is it a scanned PDF?")

    logger.info(f"Loaded '{pdf_path.name}' — {len(pages)} pages with text.")
    return pages


# ─── Chunking ────────────────────────────────────────────────────────────────

def chunk_pages(pages: list[dict]) -> list[dict]:
    """
    Page-first chunking: each page becomes exactly one chunk unless it
    exceeds MAX_PAGE_CHARS, in which case it's split further.

    Rationale: this manual's pages are already short, self-contained units
    (one spec table, one procedure step, or one diagram caption per page).
    Splitting by character count alone — as in the ArXiv pipeline — risks
    cutting a torque table in half between the description column and its
    Nm/lb-ft/lb-in values, which would silently corrupt extraction.

    Returns a flat list of chunk dicts, each adding:
        chunk_index (int) — 0-indexed position of the chunk within the page
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=MAX_PAGE_CHARS,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[dict] = []
    for page in pages:
        text = page["text"]
        if len(text) <= MAX_PAGE_CHARS:
            # Whole page fits in one chunk — table stays intact.
            chunks.append({**page, "chunk_index": 0})
        else:
            splits = splitter.split_text(text)
            for idx, split_text in enumerate(splits):
                chunks.append({**page, "text": split_text, "chunk_index": idx})

    logger.info(f"Chunking produced {len(chunks)} chunks from {len(pages)} pages.")
    return chunks


# ─── Deterministic ID Generation ─────────────────────────────────────────────

def _chunk_id(chunk: dict) -> str:
    """Stable ID for idempotent upserts: sha256(source + page + chunk_index)."""
    raw = f"{chunk['source']}__p{chunk['page']}__c{chunk['chunk_index']}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


# ─── Embedding ───────────────────────────────────────────────────────────────

class EmbeddingModel:
    """Thin wrapper around SentenceTransformer with batched encode support."""

    def __init__(self, model_name: str = EMBEDDING_MODEL) -> None:
        logger.info(f"Loading embedding model: {model_name}")
        self._model = SentenceTransformer(model_name)

    def encode(self, texts: list[str], batch_size: int = EMBED_BATCH_SIZE) -> list[list[float]]:
        vectors = self._model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=len(texts) > batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return vectors.tolist()


# ─── ChromaDB Client ─────────────────────────────────────────────────────────

def get_chroma_collection(
    chroma_path: Path = CHROMA_PATH,
    collection_name: str = COLLECTION_NAME,
    reset: bool = False,
) -> chromadb.Collection:
    """Return (or create) a persistent ChromaDB collection."""
    chroma_path.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(
        path=str(chroma_path),
        settings=Settings(anonymized_telemetry=False),
    )

    if reset:
        try:
            client.delete_collection(collection_name)
            logger.warning(f"Collection '{collection_name}' wiped for full re-ingestion.")
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    logger.info(
        f"ChromaDB collection '{collection_name}' ready. "
        f"Current doc count: {collection.count()}"
    )
    return collection


# ─── Upsert to ChromaDB ───────────────────────────────────────────────────────

def upsert_chunks(
    chunks: list[dict],
    collection: chromadb.Collection,
    embedder: EmbeddingModel,
) -> int:
    """Embed and upsert chunks into ChromaDB in batches."""
    if not chunks:
        logger.warning("upsert_chunks called with empty chunk list — skipping.")
        return 0

    ids = [_chunk_id(c) for c in chunks]
    texts = [c["text"] for c in chunks]
    metadatas = [
        {
            "doc_title":      c["doc_title"],
            "section_code":   c["section_code"],
            "section_title":  c["section_title"],
            "page":           c["page"],
            "chunk_index":    c["chunk_index"],
            "is_spec_table":  c["is_spec_table"],
            "source":         c["source"],
        }
        for c in chunks
    ]

    total = len(chunks)
    upserted = 0

    for start in tqdm(range(0, total, EMBED_BATCH_SIZE), desc="Upserting batches", unit="batch"):
        batch_ids = ids[start : start + EMBED_BATCH_SIZE]
        batch_texts = texts[start : start + EMBED_BATCH_SIZE]
        batch_meta = metadatas[start : start + EMBED_BATCH_SIZE]

        try:
            embeddings = embedder.encode(batch_texts)
            collection.upsert(
                ids=batch_ids,
                embeddings=embeddings,
                documents=batch_texts,
                metadatas=batch_meta,
            )
            upserted += len(batch_ids)
        except Exception as exc:
            logger.error(f"Batch upsert failed (start={start}): {exc}")
            raise

    logger.success(f"Upserted {upserted}/{total} chunks into ChromaDB.")
    return upserted


# ─── Main Ingestion Entrypoint ────────────────────────────────────────────────

def ingest_pdf(
    pdf_path: Path,
    collection: chromadb.Collection,
    embedder: EmbeddingModel,
) -> int:
    """Full ingestion flow for a single PDF: load → chunk → embed → upsert."""
    pages = load_pdf(pdf_path)
    chunks = chunk_pages(pages)
    return upsert_chunks(chunks, collection, embedder)


def ingest_directory(
    pdf_dir: Path = PDF_DIR,
    chroma_path: Path = CHROMA_PATH,
    collection_name: str = COLLECTION_NAME,
    reset: bool = False,
) -> None:
    """Ingest all PDFs in pdf_dir into ChromaDB."""
    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        logger.error(f"No PDF files found in '{pdf_dir}'. Add a service manual and retry.")
        return

    logger.info(f"Found {len(pdf_files)} PDF(s) in '{pdf_dir}'.")

    collection = get_chroma_collection(chroma_path, collection_name, reset=reset)
    embedder = EmbeddingModel()

    total_chunks = 0
    failed: list[str] = []
    t0 = time.perf_counter()

    for pdf_path in pdf_files:
        try:
            n = ingest_pdf(pdf_path, collection, embedder)
            total_chunks += n
        except (ValueError, RuntimeError) as exc:
            logger.error(f"Skipping '{pdf_path.name}': {exc}")
            failed.append(pdf_path.name)

    elapsed = time.perf_counter() - t0
    logger.success(
        f"Ingestion complete in {elapsed:.1f}s. "
        f"Total chunks in collection: {collection.count()} | "
        f"Newly upserted: {total_chunks} | "
        f"Failed PDFs: {len(failed)}"
    )
    if failed:
        logger.warning(f"Failed files: {failed}")


# ─── CLI ─────────────────────────────────────────────────────────────────────

def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Vehicle Spec Extraction — ingestion pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--pdf", type=Path, default=None,
                         help="Path to a single PDF to ingest.")
    parser.add_argument("--pdf-dir", type=Path, default=PDF_DIR,
                         help="Directory containing PDFs for bulk ingestion.")
    parser.add_argument("--chroma-path", type=Path, default=CHROMA_PATH,
                         help="Persistent ChromaDB directory.")
    parser.add_argument("--collection", type=str, default=COLLECTION_NAME,
                         help="ChromaDB collection name.")
    parser.add_argument("--reset", action="store_true",
                         help="Delete and recreate the ChromaDB collection before ingesting.")
    return parser


if __name__ == "__main__":
    args = _build_arg_parser().parse_args()

    if args.pdf:
        col = get_chroma_collection(args.chroma_path, args.collection, reset=args.reset)
        emb = EmbeddingModel()
        ingest_pdf(args.pdf.resolve(), col, emb)
    else:
        ingest_directory(
            pdf_dir=args.pdf_dir,
            chroma_path=args.chroma_path,
            collection_name=args.collection,
            reset=args.reset,
        )
