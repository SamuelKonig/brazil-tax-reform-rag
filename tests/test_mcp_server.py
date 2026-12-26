"""MCP server tests: tools through a real client, without API keys."""

import asyncio
import os
import sys

import pytest

pytest.importorskip("mcp")

from mcp import Client, StdioServerParameters, stdio_client  # noqa: E402

from taxrag import mcp_server  # noqa: E402
from taxrag.mcp_server import IndexNotBuilt, QueryOnlyEmbedder, SafeRetriever, create_server  # noqa: E402
from taxrag.retrieval import load_chunks  # noqa: E402
from test_answer import FakeLLM  # noqa: E402


@pytest.fixture(scope="module")
def retriever():
    return SafeRetriever(load_chunks())


def call(server, tool, **args):
    async def go():
        async with Client(server) as client:
            return await client.call_tool(tool, args)

    return asyncio.run(go())


def test_search_returns_text_and_citation(retriever):
    out = call(create_server(retriever), "search_provisions", query="alíquotas de IBS e CBS em 2026", k=3)
    data = out.structured_content
    assert data["retrieval"] == "lexical" and len(data["provisions"]) == 3
    assert all(p["citation"] and p["text"] and p["source_url"].startswith("https://") for p in data["provisions"])


@pytest.mark.parametrize("reference, citation", [
    ("art. 31 da LC 214", "LC 214/2025, art. 31"),
    ("anexo I da LC 214", "LC 214/2025, Anexo I"),
    ("art. 125 do ADCT", "art. 125"),
    ("art. 156-A da CF", "art. 156-A"),
])
def test_get_provision(retriever, reference, citation):
    data = call(create_server(retriever), "get_provision", reference=reference).structured_content
    assert data["found"] >= 1
    assert all(citation in p["citation"] for p in data["provisions"])


def test_get_provision_unknown_or_unparseable(retriever):
    server = create_server(retriever)
    assert call(server, "get_provision", reference="art. 9999 da LC 214").structured_content["found"] == 0
    no_law = call(server, "get_provision", reference="art. 156-A").structured_content
    assert no_law["found"] == 0 and "da CF" in no_law["note"]
    assert call(server, "get_provision", reference="cesta básica").is_error


def test_ask_returns_citations_and_withholds_uncited(retriever):
    llm = FakeLLM([
        {"status": "answered", "answer": "0,9% [S1].", "sources": ["S1"]},
        {"status": "answered", "answer": "Alíquota de 27%.", "sources": ["S99"]},
    ])
    server = create_server(retriever, lambda: llm)
    good = call(server, "ask_tax_reform", question="Alíquota da CBS em 2026?").structured_content
    assert good["status"] == "answered" and good["citations"]
    bad = call(server, "ask_tax_reform", question="Alíquota padrão?").structured_content
    assert bad["status"] == "uncited" and bad["answer"] == "" and "27" not in str(bad)


def test_llm_failure_is_a_tool_error(retriever):
    def no_key():
        raise RuntimeError("GEMINI_API_KEY is not set")

    out = call(create_server(retriever, no_key), "ask_tax_reform", question="Alíquota da CBS?")
    assert out.is_error and "GEMINI_API_KEY" in out.content[0].text


def test_dense_failure_falls_back_to_lexical(retriever):
    class Broken:
        def search(self, *_):
            raise RuntimeError("quota")

    hits, mode, note = SafeRetriever(retriever.chunks, Broken()).search_with_mode("cashback", 3)
    assert len(hits) == 3 and mode == "lexical" and "failed" in note


def test_corpus_is_never_embedded_by_the_server(retriever, monkeypatch, tmp_path):
    class Embedder:
        name = "fake:unbuilt"

        def embed(self, *_, **__):
            raise AssertionError("must not be called")

    with pytest.raises(IndexNotBuilt):
        QueryOnlyEmbedder(Embedder()).embed(["doc"])
    monkeypatch.setenv("EMBEDDINGS", "fake:unbuilt")
    monkeypatch.setattr("taxrag.retrieval.dense.make_embedder", lambda spec: Embedder())
    r = mcp_server.load_retriever()
    assert r.hybrid is None and "not been built" in r.note


def test_stdio_process():
    """The real process, as a client starts it."""

    async def go():
        params = StdioServerParameters(command=sys.executable, args=["-m", "taxrag.mcp_server"],
                                       env={**os.environ, "EMBEDDINGS": "none"})
        async with Client(stdio_client(params)) as client:
            tools = {t.name: t for t in (await client.list_tools()).tools}
            out = await client.call_tool("get_provision", {"reference": "art. 1 da LC 214"})
            return tools, out

    tools, out = asyncio.run(go())
    assert set(tools) == {"search_provisions", "get_provision", "ask_tax_reform",
                          "search_official_base", "get_official_item", "list_deadlines",
                          "get_note_item", "search_note"}
    assert all(t.annotations.read_only_hint for t in tools.values())
    assert "Ficam instituídos" in out.structured_content["provisions"][0]["text"]
