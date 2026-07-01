"""
src/generator.py
────────────────
Structured extraction engine for the Vehicle Specification Extraction system.

Unlike the ArXiv RAG generator (free-text answer + citations), this module's
contract is a strict JSON array matching the assignment's required schema:

    [{"component": str, "spec_type": str, "value": str, "unit": str}, ...]

Design choices:
  - Ollama's `format="json"` mode constrains the model to emit valid JSON
    syntax, but NOT a specific schema — so we still validate against a
    Pydantic model after generation and raise/log on mismatch.
  - Temperature locked to 0.0 — this is structured extraction, not creative
    generation; any sampling noise here directly produces wrong numbers.
  - Chunk metadata (section_code, page) is injected into context so the
    model can ground each extracted spec to a literal source location.

Run standalone to test:
    python -m src.generator
"""

from __future__ import annotations

import json
import sys

from loguru import logger
from pydantic import BaseModel, Field, ValidationError, field_validator

# ─── Output Schema ────────────────────────────────────────────────────────────

class SpecRecord(BaseModel):
    """One extracted specification, matching the assignment's required JSON shape."""
    component: str = Field(..., description="The part or assembly the spec applies to.")
    spec_type: str = Field(..., description="e.g. 'Torque', 'Fluid Capacity', 'Clearance'.")
    value: str = Field(..., description="The numeric value as a string, e.g. '35'.")
    unit: str = Field(..., description="e.g. 'Nm', 'lb-ft', 'L', 'mm'.")
    source_section: str = Field(default="Unknown", description="Manual section code, e.g. '204-01A'.")
    source_page: int = Field(default=0, description="Page number in the source PDF.")

    @field_validator("value", "unit", "component", "spec_type", "source_section", mode="before")
    @classmethod
    def _coerce_to_string(cls, v):
        """
        Small LLMs frequently emit numeric-looking fields as raw JSON
        numbers (e.g. "value": 250) rather than quoted strings ("value": "250"),
        despite the schema requiring str. Pydantic v2 does not auto-coerce
        int/float -> str by default, so without this, a perfectly correct
        extraction (right number, right field) gets silently dropped at
        validation. Coerce here rather than relax the schema to Any, since
        downstream code (CSV export, eval matching) expects consistent
        string types across all records.
        """
        if isinstance(v, (int, float)):
            return str(v)
        return v

    @field_validator("source_page", mode="before")
    @classmethod
    def _coerce_page_to_int(cls, v):
        """Model sometimes emits page numbers as strings (e.g. "640"); coerce safely."""
        if isinstance(v, str) and v.strip().isdigit():
            return int(v.strip())
        return v


# ─── Master System Prompt ─────────────────────────────────────────────────────

EXTRACTION_SYSTEM_PROMPT = """\
You are a precise technical data extraction engine for automotive service manuals.

Strict operating rules:
1. EXTRACT ONLY — use facts explicitly present in the provided context chunks. \
   Never infer, estimate, round, or fabricate a numeric value that is not \
   literally stated in the text.
2. OUTPUT FORMAT — respond with ONLY a JSON array, no prose, no markdown \
   fences, no explanation. Each array element must have exactly these keys: \
   "component", "spec_type", "value", "unit", "source_section", "source_page".
3. MULTIPLE MATCHES — if the context contains several specs matching the \
   query (e.g. multiple bolts in a torque table), return one array entry per \
   distinct spec. Do not merge them into one entry.
4. NO MATCH — if the context does not contain a specification answering the \
   query, return an empty JSON array: []
5. UNITS — preserve units exactly as written in the source (e.g. "Nm", \
   "lb-ft", "lb-in", "L", "qt"). Do not convert between unit systems.
6. PROVENANCE — populate source_section and source_page using the metadata \
   given for the SPECIFIC chunk where the numeric value itself is written. \
   If a query's answer spans multiple chunks (e.g. an overview page and a \
   procedure page), cite the page containing the literal number, not the \
   page containing only descriptive context.\
"""

EXTRACTION_USER_TEMPLATE = """\
Retrieved Context Chunks:
─────────────────────────
{context_text}

Extraction Query: {query}

Respond with ONLY the JSON array described in your instructions.\
"""


# ─── Generator ───────────────────────────────────────────────────────────────

class SpecExtractor:
    """
    Wraps a local Ollama instance and exposes extract_specs(), returning a
    validated list[SpecRecord] rather than free text.
    """

    def __init__(self, model_name: str = "llama3", host: str = "http://localhost:11434") -> None:
        self.model_name = model_name
        self.host = host

        logger.info(f"Connecting to Ollama at {host} (model: {model_name})...")
        try:
            from ollama import Client
            self.client = Client(host=host)
            self.client.list()
            logger.success(f"Extractor ready. Model: '{model_name}'")
        except ImportError:
            logger.error("ollama package not installed. Run: pip install ollama")
            sys.exit(1)
        except Exception as exc:
            logger.error(f"Cannot connect to Ollama: {exc}")
            logger.warning(
                f"Ensure Ollama is running (`ollama serve`) and the model is pulled "
                f"(`ollama pull {model_name}`)."
            )
            sys.exit(1)

    def _format_context(self, chunks: list[dict]) -> str:
        """Render retrieved chunks with explicit section/page metadata for grounding."""
        blocks: list[str] = []
        for i, chunk in enumerate(chunks, 1):
            meta = chunk["metadata"]
            blocks.append(
                f"[Chunk {i}]\n"
                f"Section : {meta.get('section_code', 'Unknown')} — {meta.get('section_title', '')}\n"
                f"Page    : {meta.get('page', '?')}\n"
                f"Text:\n{chunk['text']}"
            )
        return "\n\n".join(blocks)

    def _reconcile_provenance(
        self,
        records: list[SpecRecord],
        retrieved_chunks: list[dict],
    ) -> list[SpecRecord]:
        """
        Programmatically correct source_page / source_section by finding
        which retrieved chunk's raw text actually contains the extracted
        value, rather than trusting the LLM's transcription of page numbers
        out of a multi-chunk context window.

        Why this exists: evaluation showed the model extracts the correct
        VALUE reliably, but sometimes cites a nearby page (e.g. a section
        overview page) instead of the exact page the number appears on,
        when multiple retrieved chunks discuss the same component. Since
        we already have the literal chunk text in `retrieved_chunks`, we
        can verify provenance deterministically instead of depending on the
        model to copy a page number correctly across a long context.

        If the extracted value isn't found verbatim in any retrieved chunk
        (e.g. the model paraphrased/reformatted it), the LLM's original
        citation is left untouched rather than guessed at.
        """
        for record in records:
            value_normalized = record.value.strip().lower()
            if not value_normalized:
                continue

            for chunk in retrieved_chunks:
                chunk_text_lower = chunk["text"].lower()
                if value_normalized in chunk_text_lower:
                    meta = chunk["metadata"]
                    corrected_page = meta.get("page")
                    corrected_section = meta.get("section_code", "Unknown")

                    if corrected_page and corrected_page != record.source_page:
                        logger.debug(
                            f"Provenance correction: '{record.component}' value "
                            f"'{record.value}' found in chunk page {corrected_page}, "
                            f"model had cited page {record.source_page}. Correcting."
                        )
                    record.source_page = corrected_page or record.source_page
                    record.source_section = corrected_section
                    break  # first matching chunk wins — chunks are already rerank-ordered

        return records

    def _parse_and_validate(self, raw_response: str) -> list[SpecRecord]:
        """
        Parse the model's JSON output and validate against SpecRecord.
        Tolerates minor formatting noise (markdown fences, leading/trailing text)
        since local LLMs sometimes wrap JSON even when instructed not to.
        """
        text = raw_response.strip()

        # Strip markdown code fences if the model added them anyway
        if text.startswith("```"):
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
            text = text.strip()

        # If there's leading/trailing prose, isolate the outermost JSON array
        start, end = text.find("["), text.rfind("]")
        if start != -1 and end != -1:
            text = text[start : end + 1]

        try:
            raw_records = json.loads(text)
        except json.JSONDecodeError as exc:
            logger.error(f"Failed to parse model output as JSON: {exc}")
            logger.warning(f"RAW MODEL OUTPUT (first 1000 chars):\n{raw_response[:1000]}")
            return []

        # Known small-model quirk: when there's exactly one matching spec,
        # llama3 frequently collapses the required array into a bare object
        # despite explicit prompt instructions, e.g. {"component": ...}
        # instead of [{"component": ...}]. Auto-wrap rather than reject —
        # the data itself is still valid, just missing the outer brackets.
        if isinstance(raw_records, dict):
            logger.warning(
                "Model returned a bare JSON object instead of an array — "
                "auto-wrapping as a single-element list."
            )
            raw_records = [raw_records]

        if not isinstance(raw_records, list):
            logger.error(f"Expected a JSON array, got {type(raw_records).__name__}")
            logger.warning(f"RAW MODEL OUTPUT (first 1000 chars):\n{raw_response[:1000]}")
            return []

        if len(raw_records) == 0:
            logger.warning("Model returned a valid but EMPTY JSON array — it found no matching spec.")
            logger.warning(f"RAW MODEL OUTPUT (first 1000 chars):\n{raw_response[:1000]}")

        validated: list[SpecRecord] = []
        for i, rec in enumerate(raw_records):
            try:
                validated.append(SpecRecord(**rec))
            except ValidationError as exc:
                logger.warning(f"Record {i} failed schema validation, skipping: {exc}")

        return validated

    def extract_specs(self, query: str, retrieved_chunks: list[dict]) -> list[SpecRecord]:
        """
        Inject context + query into the extraction prompt, call Ollama in
        JSON mode, parse and validate the response.

        Args:
            query:            The user's spec lookup query.
            retrieved_chunks: Re-ranked chunk dicts from AdvancedRetriever.

        Returns:
            List of validated SpecRecord objects. Empty list if nothing
            matched or the model output couldn't be validated.
        """
        if not retrieved_chunks:
            logger.warning("No context chunks provided — returning empty result.")
            return []

        context_text = self._format_context(retrieved_chunks)
        user_message = EXTRACTION_USER_TEMPLATE.format(context_text=context_text, query=query)

        logger.info(f"Sending extraction request to {self.model_name} — {len(retrieved_chunks)} chunks")

        try:
            response = self.client.chat(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                    {"role": "user", "content": user_message},
                ],
                format="json",            # constrains output to valid JSON syntax
                options={"temperature": 0.0},
            )
            raw_text = response.message.content
            records = self._parse_and_validate(raw_text)
            records = self._reconcile_provenance(records, retrieved_chunks)
            logger.success(f"Extracted {len(records)} validated spec record(s).")
            return records

        except Exception as exc:
            logger.error(f"Extraction failed: {exc}")
            return []


# ─── Standalone Test ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    from src.retriever import AdvancedRetriever

    retriever = AdvancedRetriever()
    test_query = "Torque for brake caliper bolts"
    chunks = retriever.retrieve(test_query)

    extractor = SpecExtractor(model_name="llama3")

    print(f"\n{'='*60}\nQuery: {test_query}\n{'='*60}\n")
    records = extractor.extract_specs(test_query, chunks)
    print(json.dumps([r.model_dump() for r in records], indent=2))