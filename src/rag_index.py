"""Module 3: Regulatory Guidelines RAG Retrieval Index (FR-3.1 to FR-3.5)."""

import json
import time
from pathlib import Path
from typing import List, Tuple

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

PERSIST_DIR = "outputs/chroma_store"
COLLECTION_NAME = "mrna_safety_guidelines"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"

_EMBEDDER = None


def _get_embedder() -> SentenceTransformer:
    global _EMBEDDER
    if _EMBEDDER is None:
        try:
            _EMBEDDER = SentenceTransformer(EMBED_MODEL_NAME, local_files_only=True)
        except Exception:
            _EMBEDDER = SentenceTransformer(EMBED_MODEL_NAME)
    return _EMBEDDER


def chunk_guidelines(
    doc_path: str = "data/mrna_safety_guidelines.txt",
    chunk_size_tokens: int = 350,
    chunk_overlap_tokens: int = 50,
) -> List[str]:
    """FR-3.1: Split guideline document into ~300-500 token overlapping chunks."""
    raw_text = Path(doc_path).read_text(encoding="utf-8")
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=chunk_size_tokens,
        chunk_overlap=chunk_overlap_tokens,
        separators=["\n\n", "\n", ". ", " "],
    )
    chunks = splitter.split_text(raw_text)
    return chunks


def build_index(
    doc_path: str = "data/mrna_safety_guidelines.txt",
    persist_dir: str = PERSIST_DIR,
) -> dict:
    """FR-3.1, FR-3.2, FR-3.3: Chunk, embed with all-MiniLM-L6-v2, and persist to ChromaDB."""
    chunks = chunk_guidelines(doc_path)
    embedder = _get_embedder()
    embeddings = embedder.encode(chunks, normalize_embeddings=True).tolist()

    Path(persist_dir).mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=persist_dir)

    # Recreate collection cleanly for deterministic indexing
    existing = [c.name for c in client.list_collections()]
    if COLLECTION_NAME in existing:
        client.delete_collection(name=COLLECTION_NAME)

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    ids = [f"chunk_{i:02d}" for i in range(len(chunks))]
    metadatas = [{"chunk_index": i, "char_len": len(c)} for i, c in enumerate(chunks)]
    collection.add(ids=ids, documents=chunks, embeddings=embeddings, metadatas=metadatas)

    assert collection.count() == len(chunks), "Stored embedding count must match chunk count!"
    return {
        "doc_path": doc_path,
        "persist_dir": persist_dir,
        "collection_name": COLLECTION_NAME,
        "num_chunks": len(chunks),
        "embedding_dim": len(embeddings[0]),
        "chunk_char_lengths": [len(c) for c in chunks],
    }


def query_guidelines(
    question: str,
    k: int = 3,
    persist_dir: str = PERSIST_DIR,
) -> Tuple[List[str], float]:
    """FR-3.3, FR-3.4, FR-3.5: Reload persisted ChromaDB collection, return top-k chunks & latency."""
    client = chromadb.PersistentClient(path=persist_dir)
    collection = client.get_collection(name=COLLECTION_NAME)
    embedder = _get_embedder()

    # Measure actual retrieval latency (query embedding + vector search), excluding one-time model load
    start = time.perf_counter()
    q_emb = embedder.encode([question], normalize_embeddings=True).tolist()
    results = collection.query(query_embeddings=q_emb, n_results=k)
    elapsed = round(time.perf_counter() - start, 4)

    docs = results["documents"][0] if results and results.get("documents") else []
    return docs, elapsed


def run_rag_evaluation(outputs_dir: str = "outputs") -> dict:
    """Build index and evaluate on 5 distinct regulatory test queries (FR-3.4, FR-3.5)."""
    index_meta = build_index()

    test_questions = [
        "What are the ultra-low temperature storage requirements and refrigerated stability limits?",
        "What is the recommended mRNA vaccine dose range for adults and when is secondary review required?",
        "How should dosing be adjusted for a patient with an elevated inflammatory biomarker level?",
        "What are the absolute contraindications for administering an mRNA vaccine?",
        "What are the reporting thresholds and escalation criteria for moderate or severe adverse events?",
    ]

    query_logs = []
    md_lines = [
        "# Module 3 — RAG Retrieval Evaluation Log\n",
        f"- **Chunks Indexed:** `{index_meta['num_chunks']}` | **Embedding Model:** `{EMBED_MODEL_NAME}` (`{index_meta['embedding_dim']}d`)\n",
        "| # | Test Question | Top Retrieved Snippet (Preview) | Latency (s) |",
        "| :---: | :--- | :--- | ---: |",
    ]

    for idx, q in enumerate(test_questions, 1):
        chunks, latency = query_guidelines(q, k=3)
        preview = chunks[0].replace("\n", " ")[:130].strip() + "..."
        query_logs.append(
            {
                "question": q,
                "k": len(chunks),
                "latency_sec": latency,
                "top_chunk_preview": preview,
                "chunks": chunks,
            }
        )
        md_lines.append(f"| {idx} | {q} | {preview} | {latency:.4f} |")

    avg_latency = round(sum(x["latency_sec"] for x in query_logs) / len(query_logs), 4)
    out_dir = Path(outputs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "rag_query_log.json").write_text(
        json.dumps({"index_meta": index_meta, "avg_latency_sec": avg_latency, "queries": query_logs}, indent=2),
        encoding="utf-8",
    )
    (out_dir / "rag_evaluation.md").write_text("\n".join(md_lines), encoding="utf-8")

    print("\n" + "=" * 72)
    print("  MODERNA mRNA-VIP — MODULE 3 CHROMADB RAG INDEX VERIFIED")
    print("=" * 72)
    print(f"  Chunks Indexed     : {index_meta['num_chunks']} (Embedding dim: {index_meta['embedding_dim']})")
    print(f"  Persisted Store    : {index_meta['persist_dir']}")
    print(f"  Queries Evaluated  : {len(query_logs)} | Avg Latency: {avg_latency:.4f}s")
    print("=" * 72 + "\n")
    return {"index_meta": index_meta, "avg_latency_sec": avg_latency, "queries": query_logs}


if __name__ == "__main__":
    run_rag_evaluation()