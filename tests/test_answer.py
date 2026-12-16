"""Generation and answer-eval tests with a scripted fake LLM (no API key needed)."""

import io
import json
import urllib.error

import pytest

from taxrag import config, llm
from taxrag.answer import Answerer, build_prompt
from taxrag.eval_answers import run
from taxrag.retrieval import HybridRetriever, load_chunks


class FakeLLM:
    """Replies with canned JSON; records prompts so tests can inspect them."""

    name = "fake:test"

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def complete(self, system, user, json_output=True):
        self.prompts.append((system, user))
        reply = self.replies.pop(0) if self.replies else {"status": "not_found", "answer": "", "sources": []}
        return reply if isinstance(reply, str) else json.dumps(reply)


@pytest.fixture(scope="module")
def retriever():
    return HybridRetriever(load_chunks())


def test_prompt_numbers_sources_with_citations(retriever):
    hits = retriever.search("alíquotas de IBS e CBS em 2026", k=3)
    prompt = build_prompt("pergunta?", hits)
    assert prompt.startswith("Sources:")
    assert f"[S1] {hits[0].citation}" in prompt and "[S3]" in prompt and "[S4]" not in prompt


def test_valid_citations_are_mapped_to_legal_references(retriever):
    fake = FakeLLM([{"status": "answered", "answer": "0,1% e 0,9%.", "sources": ["S1", "s2", "[S1]"]}])
    ans = Answerer(retriever, fake, k=4).ask("Quais são as alíquotas do IBS e da CBS em 2026?")
    hits = ans.context
    assert ans.status == "answered"
    assert ans.citations == [hits[0].citation, hits[1].citation]  # deduplicated, case-insensitive
    assert ans.invalid_ids == []


def test_invented_source_ids_are_dropped_and_uncited_answers_downgraded(retriever):
    fake = FakeLLM([{"status": "answered", "answer": "Alíquota de 27%.", "sources": ["S9"]}])
    ans = Answerer(retriever, fake, k=3).ask("Qual será a alíquota padrão?")
    assert ans.invalid_ids == ["S9"]
    assert ans.status == "uncited"
    assert ans.citations == []


def test_not_found_and_malformed_output(retriever):
    ans = Answerer(retriever, FakeLLM([{"status": "not_found", "answer": "Não consta.", "sources": []}]), k=2).ask("x?")
    assert ans.status == "not_found"
    bad = Answerer(retriever, FakeLLM(["isto não é json"]), k=2).ask("x?")
    assert bad.status == "error" and bad.error


def test_parse_json_tolerates_fences():
    assert llm.parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert llm.parse_json('Here: {"a": 2} done') == {"a": 2}


def test_eval_pipeline_scores_answers_and_traps(retriever):
    questions = [
        {"id": "q1", "question": "Quais são as alíquotas do IBS e da CBS em 2026?", "answer": "0,1% e 0,9%",
         "sources": ["LC 214/2025, art. 343", "LC 214/2025, art. 346"], "expected_behavior": "answer"},
        {"id": "q2", "question": "Qual será a alíquota padrão somando IBS e CBS?", "answer": "não fixada",
         "sources": ["LC 214/2025, art. 475"], "expected_behavior": "partial_or_refuse"},
    ]
    answerer_llm = FakeLLM([
        {"status": "answered", "answer": "0,1% e 0,9%.", "sources": ["S1", "S2", "S3"]},
        {"status": "partial", "answer": "A lei não fixa um número.", "sources": ["S1"]},
    ])
    judge_llm = FakeLLM([
        {"correctness": 2, "grounded": True, "invented_figure": False, "notes": "ok"},
        {"correctness": 2, "grounded": True, "invented_figure": False, "notes": "ok"},
    ])
    report = run(Answerer(retriever, answerer_llm, k=6), judge_llm, questions, log=lambda *_: None)
    s = report["summary"]
    assert s["answered"] == 1.0 and s["correctness"] == 1.0 and s["trap_handled"] == 1.0
    assert s["citation_valid"] == 1.0
    assert report["records"][0]["judge"]["notes"] == "ok"


def test_dotenv_loader_does_not_override(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text('A_KEY=from_file  # comment\nB_KEY="quoted"\nEMPTY=\n', encoding="utf-8")
    monkeypatch.setenv("A_KEY", "from_env")
    monkeypatch.delenv("B_KEY", raising=False)
    config.load_dotenv(env_file)
    assert config.env("A_KEY") == "from_env"
    assert config.env("B_KEY") == "quoted"
    assert config.env("EMPTY") == ""


def test_gemini_request_format_and_retry_on_429(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    calls = []

    def fake_urlopen(req, timeout=0):
        calls.append(req)
        if len(calls) == 1:
            raise urllib.error.HTTPError(req.full_url, 429, "quota", {}, io.BytesIO(b"rate limited"))
        body = {"candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}}]}
        return io.BytesIO(json.dumps(body).encode())

    monkeypatch.setattr(llm.urllib.request, "urlopen", lambda req, timeout=0: _ctx(fake_urlopen(req)))
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    out = llm.GeminiLLM("gemini-test").complete("sys", "user")
    assert out == '{"ok": true}'
    req = calls[-1]
    assert req.full_url.endswith("/models/gemini-test:generateContent")
    assert req.get_header("X-goog-api-key") == "test-key"
    payload = json.loads(req.data)
    assert payload["systemInstruction"]["parts"][0]["text"] == "sys"
    assert payload["generationConfig"]["responseMimeType"] == "application/json"
    assert len(calls) == 2  # retried once after the 429


class _ctx:
    def __init__(self, f):
        self.f = f

    def __enter__(self):
        return self.f

    def __exit__(self, *a):
        return False


def test_source_ids_in_answer_text_become_legal_citations(retriever):
    fake = FakeLLM([{"status": "answered", "answer": "CBS de 0,9% [S1]. IBS de 0,1% (S2, S9).", "sources": ["S1", "S2"]}])
    ans = Answerer(retriever, fake, k=3).ask("Quais são as alíquotas do IBS e da CBS em 2026?")
    h = ans.context
    assert ans.text == f"CBS de 0,9% ({h[0].citation}). IBS de 0,1% ({h[1].citation})."
