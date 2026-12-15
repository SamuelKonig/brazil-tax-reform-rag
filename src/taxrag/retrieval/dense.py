"""Dense retrieval with a pluggable embedding backend.

Backends:
  * "local:<model>"  - sentence-transformers, runs offline after the first download
                       (default: local:BAAI/bge-m3, multilingual, good with Portuguese)
  * "openai:<model>" - OpenAI embeddings API (e.g. openai:text-embedding-3-small),
                       needs OPENAI_API_KEY in the environment / .env
  * "gemini:<model>" - Gemini embeddings API (default gemini:gemini-embedding-001),
                       needs GEMINI_API_KEY; works on the free tier

Embeddings are cached in data/processed/ so the corpus is only embedded once.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Protocol

import numpy as np

from .. import config  # noqa: F401  (loads .env)
from .bm25 import chunk_document

CACHE_DIR = Path(__file__).resolve().parents[3] / "data" / "processed"


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str], is_query: bool = False) -> np.ndarray: ...


class LocalEmbedder:
    def __init__(self, model: str = "BAAI/bge-m3"):
        from sentence_transformers import SentenceTransformer  # optional dependency

        self.name = f"local:{model}"
        self.model = SentenceTransformer(model)

    def embed(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True, batch_size=16, show_progress_bar=False))


class OpenAIEmbedder:
    def __init__(self, model: str = "text-embedding-3-small"):
        from openai import OpenAI  # optional dependency

        self.name = f"openai:{model}"
        self.model = model
        self.client = OpenAI()

    def embed(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        out = []
        for i in range(0, len(texts), 100):
            resp = self.client.embeddings.create(model=self.model, input=texts[i : i + 100])
            out.extend(d.embedding for d in resp.data)
        vecs = np.asarray(out, dtype=np.float32)
        return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


class GeminiEmbedder:
    """Gemini embeddings through the REST API.

    The free tier limits tokens per minute, so documents go in small batches, progress
    is printed, and 429 answers are retried with a growing pause."""

    def __init__(self, model: str = "gemini-embedding-001", batch_size: int = 10, max_chars: int = 2000):
        self.name = f"gemini:{model}"
        self.model = model
        self.batch_size = batch_size
        self.max_chars = max_chars  # long articles are truncated for embedding only

    def embed(self, texts: list[str], is_query: bool = False, on_batch=None) -> np.ndarray:
        from ..llm import _gemini_request, with_retries

        task = "RETRIEVAL_QUERY" if is_query else "RETRIEVAL_DOCUMENT"
        out = []
        for i in range(0, len(texts), self.batch_size):
            batch = [t[: self.max_chars] for t in texts[i : i + self.batch_size]]
            payload = {"requests": [{"model": f"models/{self.model}", "taskType": task,
                                     "content": {"parts": [{"text": t}]}} for t in batch]}
            resp = with_retries(lambda: _gemini_request(f"models/{self.model}:batchEmbedContents", payload),
                                attempts=8, base_wait=15.0)
            vecs = [e["values"] for e in resp["embeddings"]]
            out.extend(vecs)
            if on_batch:
                on_batch(i + len(batch), len(texts), vecs)
        vecs = np.asarray(out, dtype=np.float32)
        return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


def make_embedder(spec: str | None = None) -> Embedder:
    spec = spec or os.getenv("EMBEDDINGS", "local:BAAI/bge-m3")
    backend, _, model = spec.partition(":")
    if backend == "local":
        return LocalEmbedder(model or "BAAI/bge-m3")
    if backend == "openai":
        return OpenAIEmbedder(model or "text-embedding-3-small")
    if backend == "gemini":
        return GeminiEmbedder(model or "gemini-embedding-001")
    raise ValueError(f"Unknown embeddings backend: {spec}")


class DenseIndex:
    def __init__(self, chunks: list[dict], embedder: Embedder, cache_dir: Path = CACHE_DIR, verbose: bool = True):
        self.chunks = chunks
        self.embedder = embedder
        docs = [chunk_document(c)[:6000] for c in chunks]
        key = hashlib.sha1(json.dumps([embedder.name, docs]).encode()).hexdigest()[:12]
        stem = f"embeddings_{embedder.name.replace(':', '_').replace('/', '_')}_{key}"
        cache = cache_dir / f"{stem}.npy"
        partial = cache_dir / f"{stem}.partial.jsonl"
        if cache.exists():
            self.vectors = np.load(cache)
            return

        cache_dir.mkdir(parents=True, exist_ok=True)
        done: list[list[float]] = []
        if partial.exists():  # resume an interrupted run
            done = [json.loads(l) for l in partial.read_text(encoding="utf-8").splitlines() if l]
            if verbose:
                print(f"Resuming embeddings: {len(done)}/{len(docs)} already done")
        todo = docs[len(done):]

        def on_batch(n, total, vecs):
            with partial.open("a", encoding="utf-8") as fh:
                for v in vecs:
                    fh.write(json.dumps(v) + "\n")
            if verbose:
                print(f"\r  embedding corpus with {embedder.name}: {len(done) + n}/{len(docs)}", end="", flush=True)

        if todo:
            try:
                embedder.embed(todo, on_batch=on_batch)
            except TypeError:  # embedders without progress support
                vecs = embedder.embed(todo)
                on_batch(len(todo), len(todo), vecs.tolist())
            if verbose:
                print()
        rows = [json.loads(l) for l in partial.read_text(encoding="utf-8").splitlines() if l]
        vecs = np.asarray(rows, dtype=np.float32)
        self.vectors = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
        np.save(cache, self.vectors)
        partial.unlink()

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        q = self.embedder.embed([query], is_query=True)[0]
        sims = self.vectors @ q
        top = np.argsort(-sims)[:k]
        return [(int(i), float(sims[i])) for i in top]
