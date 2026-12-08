"""FAISS vector index and semantic retrieval over verified technical knowledge base."""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path
from typing import Any

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

from src.config import (
    EMBEDDING_MODEL,
    FAISS_INDEX_DIR,
    KNOWLEDGE_BASE_DIR,
    RAG_TOP_K,
)

logger = logging.getLogger(__name__)


class LocalSentenceEmbeddings(Embeddings):
    """LangChain Embeddings wrapper backed by SentenceTransformer (cache-first)."""

    def __init__(self, model_name: str = EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            try:
                self._model = SentenceTransformer(self.model_name, local_files_only=True)
            except Exception:
                self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        vector = self.model.encode([text], normalize_embeddings=True, show_progress_bar=False)[0]
        return vector.tolist()


def _parse_frontmatter(raw_text: str, filename: str) -> tuple[dict[str, str], str]:
    """Extract YAML-style frontmatter metadata and body text from a markdown file."""
    meta: dict[str, str] = {"source_file": filename}
    body = raw_text
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", raw_text, flags=re.S)
    if match:
        header, body = match.group(1), match.group(2)
        for line in header.splitlines():
            if ":" in line:
                key, val = line.split(":", 1)
                meta[key.strip()] = val.strip().strip('"').strip("'")
    return meta, body.strip()


def load_knowledge_documents(kb_dir: Path = KNOWLEDGE_BASE_DIR) -> list[Document]:
    """Load markdown documents from knowledge_base/ into clean semantic chunks."""
    kb_dir = Path(kb_dir)
    md_files = sorted(p for p in kb_dir.glob("*.md") if p.is_file())
    if not md_files:
        raise FileNotFoundError(f"No markdown documents found in {kb_dir}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=120,
        separators=["\n\n", "\n", " "],
    )

    docs: list[Document] = []
    for path in md_files:
        raw = path.read_text(encoding="utf-8")
        meta, body = _parse_frontmatter(raw, path.name)
        # Split cleanly by level-2 sections first so headings stay attached to their body
        sections = re.split(r"(?m)(?=^## )", body)
        chunk_idx = 0
        for sec in sections:
            sec_clean = sec.strip()
            if len(sec_clean) < 40:
                continue
            for chunk in splitter.split_text(sec_clean):
                if len(chunk.strip()) < 40:
                    continue
                chunk_meta = dict(meta)
                chunk_meta["chunk_id"] = f"{path.stem}_chunk_{chunk_idx}"
                docs.append(Document(page_content=chunk.strip(), metadata=chunk_meta))
                chunk_idx += 1
    return docs


_VECTORSTORE_CACHE: dict[tuple[str, str], FAISS] = {}


def build_knowledge_index(
    kb_dir: Path = KNOWLEDGE_BASE_DIR,
    index_dir: Path = FAISS_INDEX_DIR,
    embedding_model: str = EMBEDDING_MODEL,
) -> FAISS:
    """Build and persist a FAISS vector index over the technical knowledge base."""
    docs = load_knowledge_documents(kb_dir=kb_dir)
    embeddings = LocalSentenceEmbeddings(model_name=embedding_model)
    vectorstore = FAISS.from_documents(docs, embeddings)
    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(index_dir))
    _VECTORSTORE_CACHE[(str(index_dir.resolve()), embedding_model)] = vectorstore
    logger.info("Built FAISS index with %d chunks at %s", len(docs), index_dir)
    return vectorstore


def load_knowledge_index(
    kb_dir: Path = KNOWLEDGE_BASE_DIR,
    index_dir: Path = FAISS_INDEX_DIR,
    embedding_model: str = EMBEDDING_MODEL,
) -> FAISS:
    """Load persisted FAISS index (building it automatically if not yet built)."""
    index_dir = Path(index_dir)
    cache_key = (str(index_dir.resolve()), embedding_model)
    if cache_key in _VECTORSTORE_CACHE:
        return _VECTORSTORE_CACHE[cache_key]

    faiss_file = index_dir / "index.faiss"
    pkl_file = index_dir / "index.pkl"
    if not (faiss_file.is_file() and pkl_file.is_file()):
        return build_knowledge_index(kb_dir=kb_dir, index_dir=index_dir, embedding_model=embedding_model)

    embeddings = LocalSentenceEmbeddings(model_name=embedding_model)
    vs = FAISS.load_local(
        str(index_dir),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    _VECTORSTORE_CACHE[cache_key] = vs
    return vs


def retrieve_knowledge(
    query: str,
    top_k: int = RAG_TOP_K,
    kb_dir: Path = KNOWLEDGE_BASE_DIR,
    index_dir: Path = FAISS_INDEX_DIR,
    embedding_model: str = EMBEDDING_MODEL,
) -> list[dict[str, Any]]:
    """Retrieve top-k technical reference passages with similarity scores and citations."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Search query must be a non-empty string.")
    k = max(1, min(int(top_k), 10))
    vs = load_knowledge_index(kb_dir=kb_dir, index_dir=index_dir, embedding_model=embedding_model)
    results = vs.similarity_search_with_score(query.strip(), k=k)

    formatted: list[dict[str, Any]] = []
    for doc, l2_dist in results:
        meta = doc.metadata
        cosine_sim = max(0.0, min(1.0, 1.0 - (float(l2_dist) ** 2) / 2.0))
        formatted.append(
            {
                "title": meta.get("title", meta.get("source_file", "Unknown Source")),
                "source_file": meta.get("source_file", ""),
                "source_url": meta.get("source_url", ""),
                "doi": meta.get("doi", ""),
                "license": meta.get("license", ""),
                "citation": meta.get("citation", ""),
                "chunk_id": meta.get("chunk_id", ""),
                "similarity_score": round(cosine_sim, 4),
                "content": doc.page_content,
            }
        )
    return formatted


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Build and query the HydroGuard FAISS knowledge base.")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild FAISS index from markdown files.")
    parser.add_argument("--query", type=str, default="internal pump leakage temperature viscosity flow", help="Sample query.")
    args = parser.parse_args()

    if args.rebuild:
        build_knowledge_index()
    hits = retrieve_knowledge(args.query, top_k=3)
    for i, hit in enumerate(hits, 1):
        print(f"\n[{i}] {hit['title']} (sim={hit['similarity_score']}) | {hit['source_url']}")
        print(hit["content"][:320])


if __name__ == "__main__":
    main()
