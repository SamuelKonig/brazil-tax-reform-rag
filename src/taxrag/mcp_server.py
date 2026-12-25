"""MCP server: exposes the tax reform RAG to any MCP client (Claude Code, Claude Desktop, Agent SDK).

Three read-only tools:

    search_provisions   ranked provisions for a question. No LLM call.
    get_provision       full text of a named provision ("art. 31 da LC 214"). No LLM call.
    ask_tax_reform      written answer with citations validated in code. Calls LLM_PROVIDER.

An orchestrator that is itself an LLM usually needs only the first two: it reads the
provisions and writes the answer. The third keeps the project's own guarantees
(status, citation check) when a self-contained answer is wanted.

Usage (stdio):
    python -m taxrag.mcp_server
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from typing import Annotated, Any

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from .answer import Answerer
from .config import env
from .llm import LLM, make_llm
from .retrieval import Hit, HybridRetriever, load_chunks
from .retrieval.references import find_references, lookup

log = logging.getLogger("taxrag.mcp")  # logging goes to stderr; stdout carries the protocol

MAX_PROVISION_CHARS = 40_000

INSTRUCTIONS = """Brazilian consumption tax reform legislation: LC 214/2025 and EC 132/2023 only (IBS, CBS, IS).
It does not contain NF-e technical notes, SAP Notes, CGIBS/RFB acts or client data.
Use get_provision when the article or annex is known, search_provisions otherwise.
Always cite the `citation` field, and say so when the provisions returned do not settle the question.
Queries work best in Portuguese, with the wording of the law. This is not tax advice."""

Question = Annotated[str, Field(min_length=3, max_length=2000)]


class IndexNotBuilt(RuntimeError):
    pass


class QueryOnlyEmbedder:
    """Embeds queries but refuses to embed the corpus.

    Embedding 876 chunks on a free tier takes minutes, long enough for the MCP client
    to give up on the server. The index must be built beforehand (see README)."""

    def __init__(self, embedder):
        self.inner = embedder
        self.name = embedder.name

    def embed(self, texts, is_query=False, on_batch=None):
        if not is_query:
            raise IndexNotBuilt(f"embeddings for {self.name} have not been built yet")
        return self.inner.embed(texts, is_query=True)


class SafeRetriever:
    """Hybrid search that falls back to lexical, and reports which one was used."""

    def __init__(self, chunks: list[dict], dense=None, note: str = ""):
        self.chunks = chunks
        self.lexical = HybridRetriever(chunks)
        self.hybrid = HybridRetriever(chunks, dense=dense) if dense is not None else None
        self.dense = dense
        self.note = note

    def search_with_mode(self, query: str, k: int) -> tuple[list[Hit], str, str]:
        if self.hybrid is not None:
            try:
                return self.hybrid.search(query, k=k), "hybrid", ""
            except Exception as exc:  # quota, network: a lexical result beats no result
                log.warning("dense search failed, using lexical: %s", exc)
                note = f"Dense search failed ({type(exc).__name__}); lexical results only."
                return self.lexical.search(query, k=k), "lexical", note
        return self.lexical.search(query, k=k), "lexical", self.note

    def search(self, query: str, k: int = 5) -> list[Hit]:
        return self.search_with_mode(query, k)[0]


def load_retriever() -> SafeRetriever:
    chunks = load_chunks()
    spec = env("EMBEDDINGS")
    if not spec or spec.lower() == "none":
        return SafeRetriever(chunks, note="EMBEDDINGS is not set; lexical results only.")
    try:
        from .retrieval.dense import DenseIndex, make_embedder

        return SafeRetriever(chunks, DenseIndex(chunks, QueryOnlyEmbedder(make_embedder(spec)), verbose=False))
    except Exception as exc:
        log.warning("dense retrieval disabled: %s", exc)
        return SafeRetriever(chunks, note=f"Dense retrieval disabled ({exc}); lexical results only.")


def provision(chunk: dict) -> dict[str, Any]:
    return {
        "citation": chunk["citation"],
        "hierarchy": " > ".join(v for v in chunk["hierarchy"].values() if v),
        "text": chunk["text"],
        "amended_by": chunk["amended_by"],
        "source_url": chunk["source_url"],
        "text_version": chunk["version"],
    }


def create_server(retriever: SafeRetriever, llm_factory: Callable[[], LLM] = make_llm) -> MCPServer:
    server = MCPServer("brazil-tax-reform-rag", instructions=INSTRUCTIONS)
    local = ToolAnnotations(read_only_hint=True, open_world_hint=False)
    external = ToolAnnotations(read_only_hint=True, open_world_hint=True)

    @server.tool(annotations=local)
    def search_provisions(query: Question, k: Annotated[int, Field(ge=1, le=20)] = 8) -> dict[str, Any]:
        """Search LC 214/2025 and EC 132/2023 and return the k most relevant provisions, with full
        text and citation. Results are candidates: read them, and discard those that do not answer."""
        hits, mode, note = retriever.search_with_mode(query, k)
        return {
            "retrieval": mode,
            "note": note,
            "provisions": [{**provision(h.chunk), "found_by": h.via} for h in hits],
        }

    @server.tool(annotations=local)
    def get_provision(reference: Question) -> dict[str, Any]:
        """Return the full text of named provisions, e.g. "art. 31 da LC 214", "anexo I da LC 214",
        "art. 125 do ADCT", "art. 156-A da CF". Always name the law: articles of the Constitution and
        ADCT are found only with "da CF" or "do ADCT"."""
        ref = find_references(reference)
        if not ref["articles"] and not ref["annexes"]:
            raise ToolError('No article or annex in the reference. Example: "art. 31 da LC 214".')
        found = [provision(retriever.chunks[i]) for i in lookup(retriever.chunks, reference)]
        kept, size = [], 0
        for p in found:
            size += len(p["text"])
            if kept and size > MAX_PROVISION_CHARS:
                break
            kept.append(p)
        note = ""
        if not found:
            note = (
                "No match. Either it was vetoed or revoked, or the law is missing from the reference: "
                "for the Constitution or ADCT, write 'da CF' or 'do ADCT'."
            )
        elif len(kept) < len(found):
            note = f"Truncated: {len(kept)} of {len(found)} parts. Name fewer provisions."
        return {"found": len(found), "note": note, "provisions": kept}

    @server.tool(annotations=external)
    def ask_tax_reform(question: Question) -> dict[str, Any]:
        """Answer a question using only the legislation, with citations checked in code.
        status: answered | partial | not_found | uncited | error. Only "answered" and "partial"
        carry an answer. The question is sent to an external LLM: never include client data."""
        try:
            ans = Answerer(retriever, llm_factory()).ask(question)
        except Exception as exc:
            log.exception("ask_tax_reform failed")
            raise ToolError(f"LLM call failed: {exc}. search_provisions works without an LLM.") from exc
        withheld = ans.status in {"uncited", "error"}
        return {
            "status": ans.status,
            "answer": "" if withheld else ans.text,
            "citations": ans.citations,
            "note": "Answer withheld: no valid citation or malformed output." if withheld else "",
            "model": ans.model,
        }

    return server


def main() -> None:
    # Waiting minutes for quota is fine in a batch evaluation, not inside a tool call.
    os.environ.setdefault("LLM_MAX_ATTEMPTS", "2")
    create_server(load_retriever()).run("stdio")


if __name__ == "__main__":
    main()
