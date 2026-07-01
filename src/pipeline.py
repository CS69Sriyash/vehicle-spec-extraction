"""
src/pipeline.py
───────────────
End-to-end pipeline: query → retrieve → extract → structured output.

Run standalone:
    python -m src.pipeline
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from loguru import logger

from src.retriever import AdvancedRetriever
from src.generator import SpecExtractor, SpecRecord

OUTPUT_DIR = Path("data/output")


class SpecExtractionPipeline:
    """Owns one retriever + one extractor instance; exposes .query()."""

    def __init__(self, model_name: str = "llama3") -> None:
        logger.info("Initializing Vehicle Spec Extraction Pipeline...")
        self.retriever = AdvancedRetriever()
        self.extractor = SpecExtractor(model_name=model_name)
        logger.success("Pipeline ready.")

    def query(self, user_query: str) -> dict:
        """
        Full pipeline: Retrieve → Re-rank → Extract → validate.

        Returns:
            {
                "query":   str,
                "records": list[dict]  — validated SpecRecord dicts
                "sources": list[dict]  — retrieval metadata for transparency
            }
        """
        logger.info(f"Pipeline query: '{user_query}'")

        chunks = self.retriever.retrieve(user_query)
        if not chunks:
            logger.warning("Retriever returned zero chunks.")
            return {"query": user_query, "records": [], "sources": []}

        records: list[SpecRecord] = self.extractor.extract_specs(user_query, chunks)

        sources = [
            {
                "section": chunk["metadata"].get("section_code", "Unknown"),
                "page": chunk["metadata"].get("page", 0),
                "is_spec_table": chunk["metadata"].get("is_spec_table", False),
                "score": round(chunk.get("rerank_score", 0.0), 4),
            }
            for chunk in chunks
        ]

        return {
            "query": user_query,
            "records": [r.model_dump() for r in records],
            "sources": sources,
        }


# ─── Export Helpers ───────────────────────────────────────────────────────────

def export_json(records: list[dict], path: Path) -> None:
    """Write extracted records as a JSON array, per the assignment's required format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(records, f, indent=2)
    logger.success(f"Wrote {len(records)} record(s) to {path}")


def export_csv(records: list[dict], path: Path) -> None:
    """Write extracted records as CSV — alternate deliverable format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["component", "spec_type", "value", "unit", "source_section", "source_page"]

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            writer.writerow({k: rec.get(k, "") for k in fieldnames})
    logger.success(f"Wrote {len(records)} record(s) to {path}")


# ─── Standalone Test ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    pipeline = SpecExtractionPipeline()

    test_query = "Torque for brake caliper bolts"
    result = pipeline.query(test_query)

    print("\n--- Extracted Records ---")
    print(json.dumps(result["records"], indent=2))

    print("\n--- Retrieval Sources ---")
    for s in result["sources"]:
        print(f"  Sec {s['section']}, p.{s['page']} (spec_table={s['is_spec_table']}, score={s['score']})")

    export_json(result["records"], OUTPUT_DIR / "extracted_specs.json")
    export_csv(result["records"], OUTPUT_DIR / "extracted_specs.csv")
