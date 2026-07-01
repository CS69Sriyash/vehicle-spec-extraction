"""
src/retriever.py
────────────────
Hybrid retriever for the Vehicle Specification Extraction system.

Same dense + BM25 + Cross-Encoder pattern as the ArXiv RAG retriever, with
one domain-specific addition: spec queries ("torque for X") benefit from a
soft boost toward chunks already flagged as spec tables during ingestion
(is_spec_table=True), since that's where numeric values actually live.
Boosting is applied post-rerank as a score nudge, not a hard filter — narrative
procedure pages sometimes state a torque value inline (see manual.pdf page
134) and would be wrongly excluded by a hard filter.

Run standalone to test:
    python -m src.retriever
"""

from __future__ import annotations

import warnings
from pathlib import Path

from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from loguru import logger

from src.ingest import CHROMA_PATH, COLLECTION_NAME, EmbeddingModel, get_chroma_collection

warnings.filterwarnings("ignore", category=FutureWarning)

CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_TOP_K = 15         # wider net than ArXiv version — spec tables are sparse
DEFAULT_RERANK_TOP_K = 6
SPEC_TABLE_BOOST = 1.5     # additive nudge to rerank_score for tagged spec chunks


class AdvancedRetriever:
    """Hybrid retriever: dense (ChromaDB) + sparse (BM25) + Cross-Encoder rerank."""

    def __init__(
        self,
        chroma_path: Path = CHROMA_PATH,
        collection_name: str = COLLECTION_NAME,
        top_k: int = DEFAULT_TOP_K,
        rerank_top_k: int = DEFAULT_RERANK_TOP_K,
    ) -> None:
        self.top_k = top_k
        self.rerank_top_k = rerank_top_k

        logger.info("Initializing dense embedder...")
        self.embedder = EmbeddingModel()

        logger.info("Connecting to ChromaDB...")
        self.collection = get_chroma_collection(
            chroma_path=chroma_path,
            collection_name=collection_name,
        )

        logger.info("Building BM25 sparse index from ChromaDB corpus...")
        self._init_bm25()

        logger.info(f"Loading Cross-Encoder re-ranker: {CROSS_ENCODER_MODEL}")
        self.reranker = CrossEncoder(CROSS_ENCODER_MODEL)

        logger.success("AdvancedRetriever fully initialized.")

    def _init_bm25(self) -> None:
        all_docs = self.collection.get(
            include=["documents", "metadatas"],
            limit=self.collection.count() or 1,
        )
        self.bm25_docs: list[str] = all_docs["documents"] or []
        self.bm25_metadata: list[dict] = all_docs["metadatas"] or []

        if not self.bm25_docs:
            logger.warning("ChromaDB collection is empty — BM25 disabled. Run ingest.py first.")
            self.bm25 = None
            return

        tokenized_corpus = [doc.lower().split() for doc in self.bm25_docs]
        self.bm25 = BM25Okapi(tokenized_corpus)
        logger.info(f"BM25 index built over {len(self.bm25_docs)} chunks.")

    def dense_search(self, query: str, k: int) -> list[dict]:
        query_embedding = self.embedder.encode([query])[0]
        n = min(k, self.collection.count())
        if n == 0:
            return []

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n,
            include=["documents", "metadatas", "distances"],
        )
        return [
            {"text": results["documents"][0][i], "metadata": results["metadatas"][0][i], "source": "dense"}
            for i in range(len(results["documents"][0]))
        ]

    def sparse_search(self, query: str, k: int) -> list[dict]:
        if not self.bm25:
            return []

        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]

        return [
            {"text": self.bm25_docs[idx], "metadata": self.bm25_metadata[idx], "source": "sparse"}
            for idx in top_indices
            if scores[idx] > 0
        ]

    def retrieve(self, query: str) -> list[dict]:
        """
        Full pipeline: Dense + Sparse → Deduplicate → Cross-Encoder Rerank
        → spec-table score boost → final top-K.
        """
        logger.info(f"Retrieving for query: '{query}'")

        dense_results = self.dense_search(query, k=self.top_k)
        sparse_results = self.sparse_search(query, k=self.top_k)

        seen: dict[str, dict] = {}
        for item in dense_results + sparse_results:
            if item["text"] not in seen:
                seen[item["text"]] = item

        candidates = list(seen.values())
        logger.debug(f"Hybrid search yielded {len(candidates)} unique candidates.")

        if not candidates:
            logger.warning("No candidates retrieved — check ChromaDB has ingested documents.")
            return []

        cross_inputs = [[query, item["text"]] for item in candidates]
        cross_scores = self.reranker.predict(cross_inputs, show_progress_bar=False)

        for i, score in enumerate(cross_scores):
            base_score = float(score)
            # Soft boost: tagged spec-table chunks get a fixed additive nudge.
            # This is a heuristic prior, not ground truth — narrative pages
            # with inline torque values can still outrank an unboosted table
            # if their raw relevance is much higher.
            if candidates[i]["metadata"].get("is_spec_table"):
                base_score += SPEC_TABLE_BOOST
            candidates[i]["rerank_score"] = base_score

        ranked = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
        final = ranked[: self.rerank_top_k]

        logger.success(
            f"Re-ranked {len(candidates)} candidates → returning top {len(final)}. "
            f"Best score: {final[0]['rerank_score']:.3f}"
        )
        return final


if __name__ == "__main__":
    retriever = AdvancedRetriever()
    test_query = "Torque for brake caliper bolts"

    print(f"\n--- Query: {test_query} ---\n")
    results = retriever.retrieve(test_query)

    for i, res in enumerate(results, 1):
        meta = res["metadata"]
        print(
            f"[{i}] Score: {res['rerank_score']:.3f} | "
            f"Sec {meta.get('section_code', '?')} (p.{meta.get('page', '?')}) "
            f"spec_table={meta.get('is_spec_table')}"
        )
        print(f"     {res['text'][:200]}...\n")
