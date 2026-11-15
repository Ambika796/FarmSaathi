"""FarmSaathi Read-Only ChromaDB Database & Chunk Visualizer.

A beginner-friendly, strictly read-only local viewer to inspect:
1. How agricultural documents are chunked and stored in ChromaDB.
2. Chunk boundaries, character counts, metadata, and shared overlap between adjacent chunks.
3. Embedding dimensions (384) and semantic cosine similarity search.

Safety & Read-Only Guarantees:
- Connects exclusively to EXISTING persistent ChromaDB directories.
- Uses `client.get_collection()` only. NEVER calls `add()`, `upsert()`, `update()`,
  `delete()`, `reset()`, or `create_collection()`.
- Note: Chroma's `PersistentClient` alone does not enforce OS-level read-only locks;
  this viewer strictly restricts all programmatic operations to read queries (`get`, `peek`, `query`).
- No `.env` secrets or API keys are exposed.
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import logging
from pathlib import Path
import re
import sys
from typing import Any
import urllib.parse

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import chromadb

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("chroma_viewer")

BACKEND_DIR = Path(__file__).resolve().parent

# Existing persistent ChromaDB databases
DATABASES = {
    "rag_documents": {
        "name": "RAG Document Chunks Database",
        "description": "Processed agricultural PDF, HTML, and text chunks for RAG grounding.",
        "path": BACKEND_DIR / "farmsaathi_rag_sandbox" / "document_db_test",
        "collection_name": "farm_document_chunks",
        "default_chunk_size": 1200,
        "default_chunk_overlap": 150,
    },
    "curated_knowledge": {
        "name": "Curated Knowledge Base",
        "description": "Curated multi-lingual agricultural starter guidance across 4 languages.",
        "path": BACKEND_DIR / "chroma_db",
        "collection_name": "farm_knowledge",
        "default_chunk_size": None,
        "default_chunk_overlap": None,
    },
}

_MODEL = None


def get_embedding_model():
    """Lazily load the existing cached multilingual model for read-only similarity queries."""
    global _MODEL
    if _MODEL is None:
        try:
            from sentence_transformers import SentenceTransformer
            _MODEL = SentenceTransformer(
                "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                local_files_only=True,
            )
        except Exception as err:
            logger.warning("SentenceTransformer could not be loaded offline: %s", err)
            _MODEL = None
    return _MODEL


def find_shared_overlap(text_a: str, text_b: str, max_check: int = 600) -> dict[str, Any]:
    """Dynamically detect and return the exact shared boundary between adjacent chunks.

    Does not assume a fixed 150-character overlap; detects the actual shared boundary.
    """
    if not text_a or not text_b:
        return {"overlap_text": "", "overlap_length": 0}

    # Normalize whitespace for boundary matching
    a_tail = text_a[-max_check:]
    b_head = text_b[:max_check]

    min_overlap = 5
    max_len = min(len(a_tail), len(b_head))

    for length in range(max_len, min_overlap - 1, -1):
        candidate = b_head[:length]
        if a_tail.endswith(candidate):
            return {
                "overlap_text": candidate,
                "overlap_length": len(candidate),
            }

    return {"overlap_text": "", "overlap_length": 0}


def fetch_database_data(db_key: str) -> dict[str, Any]:
    """Read-only retrieval of chunks and metadata from an existing collection."""
    if db_key not in DATABASES:
        return {"error": f"Unknown database key: '{db_key}'"}

    config = DATABASES[db_key]
    db_path = config["path"].resolve()
    col_name = config["collection_name"]

    if not db_path.is_dir() or not (db_path / "chroma.sqlite3").is_file():
        return {
            "error": f"Database path does not exist on disk: {db_path}",
            "db_path": str(db_path),
            "collection_name": col_name,
        }

    try:
        # Strictly read-only connection
        client = chromadb.PersistentClient(path=str(db_path))
        existing_collections = [c.name for c in client.list_collections()]

        if col_name not in existing_collections:
            return {
                "error": f"Collection '{col_name}' does not exist in {db_path}. Available: {existing_collections}",
                "db_path": str(db_path),
                "collection_name": col_name,
                "existing_collections": existing_collections,
            }

        # Use get_collection only (never get_or_create or create_collection)
        collection = client.get_collection(name=col_name)
        count = collection.count()

        if count == 0:
            return {
                "db_key": db_key,
                "name": config["name"],
                "description": config["description"],
                "db_path": str(db_path),
                "collection_name": col_name,
                "count": 0,
                "chunks": [],
                "embedding_dimension": 384,
                "distance_metric": "cosine",
            }

        data = collection.get(include=["documents", "metadatas", "embeddings"])
        chunks = []

        for i, chunk_id in enumerate(data["ids"]):
            doc_text = data["documents"][i] if data.get("documents") else ""
            meta = data["metadatas"][i] if data.get("metadatas") else {}
            has_emb = (
                data.get("embeddings") is not None
                and len(data["embeddings"]) > i
                and data["embeddings"][i] is not None
            )
            emb_dim = len(data["embeddings"][i]) if has_emb else 384

            chunks.append({
                "id": chunk_id,
                "chunk_index": meta.get("chunk_index", i),
                "document_id": meta.get("document_id", "N/A"),
                "title": meta.get("title") or meta.get("topic") or "Untitled Document",
                "source": meta.get("source") or meta.get("organization") or meta.get("source_url") or "Local Knowledge",
                "source_url": meta.get("source_url", ""),
                "crop": meta.get("crop", "General"),
                "topic": meta.get("topic", "N/A"),
                "language": meta.get("language", "English"),
                "section_heading": meta.get("section_heading", ""),
                "char_count": len(doc_text),
                "text": doc_text,
                "metadata": meta,
                "embedding_dim": emb_dim,
            })

        # Sort chunks by document_id and chunk_index if present
        chunks.sort(key=lambda c: (str(c.get("document_id")), int(c.get("chunk_index") if isinstance(c.get("chunk_index"), int) else 0)))

        # Precalculate neighbour references & overlaps
        for idx, chunk in enumerate(chunks):
            # Check previous chunk
            if idx > 0 and chunks[idx - 1]["document_id"] == chunk["document_id"]:
                prev_chunk = chunks[idx - 1]
                chunk["prev_id"] = prev_chunk["id"]
                chunk["prev_index"] = prev_chunk["chunk_index"]
                overlap = find_shared_overlap(prev_chunk["text"], chunk["text"])
                chunk["overlap_with_prev"] = overlap
            else:
                chunk["prev_id"] = None
                chunk["overlap_with_prev"] = {"overlap_text": "", "overlap_length": 0}

            # Check next chunk
            if idx < len(chunks) - 1 and chunks[idx + 1]["document_id"] == chunk["document_id"]:
                next_chunk = chunks[idx + 1]
                chunk["next_id"] = next_chunk["id"]
                chunk["next_index"] = next_chunk["chunk_index"]
                overlap = find_shared_overlap(chunk["text"], next_chunk["text"])
                chunk["overlap_with_next"] = overlap
            else:
                chunk["next_id"] = None
                chunk["overlap_with_next"] = {"overlap_text": "", "overlap_length": 0}

        return {
            "db_key": db_key,
            "name": config["name"],
            "description": config["description"],
            "db_path": str(db_path),
            "collection_name": col_name,
            "count": count,
            "chunks": chunks,
            "embedding_dimension": 384,
            "distance_metric": "cosine",
            "chunk_size_setting": config["default_chunk_size"],
            "chunk_overlap_setting": config["default_chunk_overlap"],
        }
    except Exception as e:
        logger.exception("Error reading Chroma collection: %s", e)
        return {"error": str(e), "db_path": str(db_path), "collection_name": col_name}


def run_similarity_search(db_key: str, query: str, top_k: int = 5) -> dict[str, Any]:
    """Execute read-only similarity search using the cached multilingual model."""
    if not query or not query.strip():
        return {"error": "Query string is empty"}

    config = DATABASES.get(db_key)
    if not config:
        return {"error": f"Unknown database key: '{db_key}'"}

    db_path = config["path"].resolve()
    col_name = config["collection_name"]

    model = get_embedding_model()
    if model is None:
        return {"error": "SentenceTransformer model could not be loaded for semantic search."}

    try:
        client = chromadb.PersistentClient(path=str(db_path))
        collection = client.get_collection(name=col_name)

        query_vector = model.encode(query.strip(), convert_to_tensor=False).tolist()

        # Chroma query with distances
        results = collection.query(
            query_embeddings=[query_vector],
            n_results=min(top_k, max(1, collection.count())),
            include=["documents", "metadatas", "distances"],
        )

        search_hits = []
        if results and results.get("ids") and results["ids"][0]:
            for rank, chunk_id in enumerate(results["ids"][0]):
                raw_dist = results["distances"][0][rank]
                # Cosine distance d in [0, 2]; cosine similarity = 1 - d
                cosine_sim = 1.0 - raw_dist
                meta = results["metadatas"][0][rank] if results.get("metadatas") else {}
                doc = results["documents"][0][rank] if results.get("documents") else ""

                search_hits.append({
                    "rank": rank + 1,
                    "id": chunk_id,
                    "raw_distance": round(float(raw_dist), 4),
                    "metric": "HNSW Cosine Distance (lower is closer)",
                    "calculated_similarity": round(float(cosine_sim), 4),
                    "title": meta.get("title") or meta.get("topic") or "Untitled",
                    "crop": meta.get("crop", "General"),
                    "language": meta.get("language", "English"),
                    "text_preview": doc[:280] + ("..." if len(doc) > 280 else ""),
                    "full_text": doc,
                    "metadata": meta,
                })

        return {
            "query": query,
            "db_key": db_key,
            "collection_name": col_name,
            "hits": search_hits,
            "note": "Raw distance represents HNSW cosine distance d. Cosine similarity is computed as 1 - d.",
        }
    except Exception as e:
        logger.exception("Error executing similarity search: %s", e)
        return {"error": str(e)}


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>FarmSaathi - ChromaDB Visualizer & Chunk Inspector</title>
  <style>
    :root {
      --bg: #0f172a;
      --card-bg: #1e293b;
      --card-border: #334155;
      --accent: #10b981;
      --accent-hover: #059669;
      --text-main: #f8fafc;
      --text-muted: #94a3b8;
      --highlight: #fef08a;
      --highlight-text: #854d0e;
      --overlap-bg: #fde047;
      --tag-bg: #0369a1;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      background: var(--bg);
      color: var(--text-main);
      padding: 24px;
      line-height: 1.5;
    }
    .header {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
      padding-bottom: 20px;
      border-bottom: 1px solid var(--card-border);
      margin-bottom: 24px;
    }
    .title h1 {
      font-size: 1.6rem;
      font-weight: 700;
      color: #34d399;
      display: flex;
      align-items: center;
      gap: 10px;
    }
    .title p {
      color: var(--text-muted);
      font-size: 0.9rem;
      margin-top: 4px;
    }
    .notice-banner {
      background: #451a03;
      border: 1px solid #b45309;
      color: #fed7aa;
      padding: 10px 14px;
      border-radius: 8px;
      font-size: 0.85rem;
      margin-bottom: 20px;
    }
    .controls {
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
      margin-bottom: 20px;
    }
    .control-group {
      display: flex;
      flex-direction: column;
      gap: 6px;
    }
    label {
      font-size: 0.8rem;
      color: var(--text-muted);
      text-transform: uppercase;
      letter-spacing: 0.05em;
      font-weight: 600;
    }
    select, input[type="text"] {
      background: var(--card-bg);
      border: 1px solid var(--card-border);
      color: var(--text-main);
      padding: 9px 14px;
      border-radius: 6px;
      font-size: 0.95rem;
      outline: none;
      min-width: 260px;
    }
    select:focus, input[type="text"]:focus {
      border-color: var(--accent);
    }
    .stats-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
      gap: 14px;
      margin-bottom: 24px;
    }
    .stat-card {
      background: var(--card-bg);
      border: 1px solid var(--card-border);
      padding: 14px 18px;
      border-radius: 8px;
    }
    .stat-card .val {
      font-size: 1.5rem;
      font-weight: 700;
      color: #38bdf8;
    }
    .stat-card .lbl {
      font-size: 0.8rem;
      color: var(--text-muted);
      margin-top: 4px;
    }
    .tabs {
      display: flex;
      gap: 10px;
      margin-bottom: 20px;
      border-bottom: 1px solid var(--card-border);
      padding-bottom: 8px;
    }
    .tab-btn {
      background: transparent;
      border: none;
      color: var(--text-muted);
      font-size: 0.95rem;
      font-weight: 600;
      padding: 8px 16px;
      cursor: pointer;
      border-radius: 6px;
    }
    .tab-btn.active {
      background: var(--card-border);
      color: #34d399;
    }
    .tab-content { display: none; }
    .tab-content.active { display: block; }

    /* Chunks Table / Cards */
    .chunk-card {
      background: var(--card-bg);
      border: 1px solid var(--card-border);
      border-radius: 8px;
      padding: 16px;
      margin-bottom: 16px;
      transition: border 0.15s ease;
    }
    .chunk-card:hover {
      border-color: #64748b;
    }
    .chunk-header {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      margin-bottom: 12px;
    }
    .chunk-badge {
      font-family: monospace;
      font-size: 0.8rem;
      background: #0284c7;
      color: #fff;
      padding: 4px 8px;
      border-radius: 4px;
    }
    .badge-sub {
      background: #334155;
      color: #cbd5e1;
      padding: 3px 8px;
      border-radius: 4px;
      font-size: 0.8rem;
    }
    .chunk-text-box {
      background: #090d16;
      border: 1px solid #1e293b;
      padding: 14px;
      border-radius: 6px;
      font-family: "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace;
      font-size: 0.9rem;
      line-height: 1.6;
      white-space: pre-wrap;
      word-break: break-word;
      color: #e2e8f0;
      max-height: 220px;
      overflow-y: auto;
    }
    .chunk-text-box.expanded {
      max-height: none;
    }
    .btn-toggle {
      background: #334155;
      color: #cbd5e1;
      border: none;
      padding: 5px 10px;
      border-radius: 4px;
      font-size: 0.8rem;
      cursor: pointer;
      margin-top: 8px;
    }
    .btn-toggle:hover { background: #475569; }

    /* Overlap & Boundary Viewer */
    .boundary-container {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 18px;
      margin-top: 14px;
    }
    @media (max-width: 900px) {
      .boundary-container { grid-template-columns: 1fr; }
    }
    .boundary-box {
      background: #090d16;
      border: 1px solid #334155;
      padding: 14px;
      border-radius: 6px;
    }
    .boundary-title {
      font-size: 0.85rem;
      font-weight: 700;
      color: #38bdf8;
      margin-bottom: 8px;
    }
    .overlap-highlight {
      background: #854d0e;
      color: #fef08a;
      padding: 2px 4px;
      border-radius: 3px;
      font-weight: 600;
    }
    .meta-table {
      width: 100%;
      border-collapse: collapse;
      margin-top: 10px;
      font-size: 0.85rem;
    }
    .meta-table td {
      padding: 4px 8px;
      border-bottom: 1px solid #334155;
    }
    .meta-table td:first-child {
      color: var(--text-muted);
      width: 160px;
      font-weight: 600;
    }
    .search-hit-box {
      background: var(--card-bg);
      border-left: 4px solid #10b981;
      padding: 14px;
      border-radius: 6px;
      margin-bottom: 14px;
    }
    .hit-scores {
      display: flex;
      gap: 16px;
      margin: 8px 0;
      font-size: 0.85rem;
    }
    .hit-metric {
      background: #0f172a;
      padding: 4px 8px;
      border-radius: 4px;
      border: 1px solid #334155;
    }
  </style>
</head>
<body>

  <div class="header">
    <div class="title">
      <h1>🌾 FarmSaathi - ChromaDB Chunk & Embedding Inspector</h1>
      <p>Direct read-only inspection of persistent ChromaDB collections, chunk boundaries, overlaps, and embeddings.</p>
    </div>
  </div>

  <div class="notice-banner">
    🔒 <strong>Safety Assurance:</strong> This viewer is strictly <strong>read-only</strong>. It queries existing collections without modifying, adding, deleting, or resetting any records. (Note: Chroma's <code>PersistentClient</code> alone does not enforce OS filesystem locks; this script programmatically guarantees zero writes).
  </div>

  <div class="controls">
    <div class="control-group">
      <label for="db-select">Select ChromaDB Collection</label>
      <select id="db-select" onchange="loadDatabase(this.value)">
        <option value="rag_documents" selected>RAG Documents (farm_document_chunks)</option>
        <option value="curated_knowledge">Curated Starter Knowledge (farm_knowledge)</option>
      </select>
    </div>
    <div class="control-group" style="flex: 1;">
      <label for="filter-input">Filter Chunks by Keyword</label>
      <input type="text" id="filter-input" placeholder="Type keyword to filter current chunks (e.g. 'tomato', 'irrigation', 'yellow')..." oninput="filterChunks(this.value)">
    </div>
  </div>

  <div class="stats-grid">
    <div class="stat-card">
      <div class="val" id="stat-count">-</div>
      <div class="lbl">Total Chunks Stored</div>
    </div>
    <div class="stat-card">
      <div class="val" id="stat-dim">384</div>
      <div class="lbl">Embedding Dimensions (MiniLM)</div>
    </div>
    <div class="stat-card">
      <div class="val" id="stat-metric">Cosine</div>
      <div class="lbl">HNSW Distance Metric</div>
    </div>
    <div class="stat-card">
      <div class="val" id="stat-settings">1200 / 150</div>
      <div class="lbl">Chunk Size / Overlap Config (chars)</div>
    </div>
  </div>

  <div class="tabs">
    <button class="tab-btn active" onclick="switchTab('chunks-tab')">📑 Stored Chunks & Metadata</button>
    <button class="tab-btn" onclick="switchTab('overlap-tab')">🔍 Chunk Boundary & Overlap Inspector</button>
    <button class="tab-btn" onclick="switchTab('similarity-tab')">🎯 Semantic Similarity Search</button>
  </div>

  <!-- TAB 1: ALL CHUNKS -->
  <div id="chunks-tab" class="tab-content active">
    <div id="chunks-list">Loading chunks from ChromaDB...</div>
  </div>

  <!-- TAB 2: OVERLAP INSPECTOR -->
  <div id="overlap-tab" class="tab-content">
    <div style="background: var(--card-bg); padding: 16px; border-radius: 8px; border: 1px solid var(--card-border); margin-bottom: 16px;">
      <h3 style="color: #38bdf8; margin-bottom: 6px;">How Chunk Overlap Works in FarmSaathi</h3>
      <p style="font-size: 0.9rem; color: #cbd5e1;">
        When documents are ingested via <code>document_ingestion.py</code>, text is segmented into chunks of up to <strong>1,200 characters</strong>. To ensure contextual continuity during retrieval, the last <strong>150 characters</strong> of the previous chunk are carried over into the next chunk. Below you can select any chunk and see the <em>actual detected shared boundary</em> with its adjacent neighbours.
      </p>
    </div>
    <div class="control-group" style="margin-bottom: 16px;">
      <label for="overlap-select">Choose Focus Chunk</label>
      <select id="overlap-select" onchange="renderOverlapDetail(this.value)"></select>
    </div>
    <div id="overlap-detail">Select a chunk above to inspect boundaries.</div>
  </div>

  <!-- TAB 3: SIMILARITY SEARCH -->
  <div id="similarity-tab" class="tab-content">
    <div style="background: var(--card-bg); padding: 18px; border-radius: 8px; border: 1px solid var(--card-border); margin-bottom: 16px;">
      <h3 style="color: #34d399; margin-bottom: 8px;">Run Sample Similarity Search</h3>
      <p style="font-size: 0.9rem; color: var(--text-muted); margin-bottom: 14px;">
        Queries the active ChromaDB collection using sentence-transformers embeddings and HNSW Cosine distance.
      </p>
      <div style="display: flex; gap: 10px;">
        <input type="text" id="sim-query" style="flex: 1;" placeholder="Enter sample query (e.g. 'lower yellow leaves on tomato plants')" value="yellow leaves on tomato">
        <button onclick="executeSimilaritySearch()" style="background: var(--accent); color: white; border: none; padding: 10px 20px; border-radius: 6px; font-weight: 600; cursor: pointer;">Search Vectors</button>
      </div>
    </div>
    <div id="sim-results"></div>
  </div>

  <script>
    let currentDbData = null;

    async function loadDatabase(dbKey) {
      document.getElementById('chunks-list').innerHTML = "<p>Reading ChromaDB collection...</p>";
      try {
        const res = await fetch(`/api/data?db=${encodeURIComponent(dbKey)}`);
        const data = await res.json();
        if (data.error) {
          document.getElementById('chunks-list').innerHTML = `<p style="color: #ef4444;">Error: ${data.error}</p>`;
          return;
        }
        currentDbData = data;
        renderOverview(data);
        renderChunks(data.chunks);
        populateOverlapSelector(data.chunks);
      } catch (err) {
        document.getElementById('chunks-list').innerHTML = `<p style="color: #ef4444;">Network Error: ${err}</p>`;
      }
    }

    function renderOverview(data) {
      document.getElementById('stat-count').innerText = data.count;
      document.getElementById('stat-dim').innerText = data.embedding_dimension || 384;
      document.getElementById('stat-metric').innerText = (data.distance_metric || "cosine").toUpperCase();
      if (data.chunk_size_setting) {
        document.getElementById('stat-settings').innerText = `${data.chunk_size_setting} / ${data.chunk_overlap_setting}`;
      } else {
        document.getElementById('stat-settings').innerText = "Direct Knowledge";
      }
    }

    function renderChunks(chunks) {
      const container = document.getElementById('chunks-list');
      if (!chunks || chunks.length === 0) {
        container.innerHTML = "<p style='color: var(--text-muted); padding: 20px;'>No chunks found in this collection.</p>";
        return;
      }

      container.innerHTML = chunks.map((c, i) => `
        <div class="chunk-card" id="card-${c.id}">
          <div class="chunk-header">
            <div>
              <span class="chunk-badge">Chunk #${c.chunk_index !== undefined ? c.chunk_index : i}</span>
              <span class="badge-sub" style="margin-left: 6px;">ID: ${c.id.substring(0, 24)}...</span>
              <span class="badge-sub" style="margin-left: 6px; background: #065f46; color: #a7f3d0;">${c.char_count} chars</span>
            </div>
            <div>
              <span class="badge-sub" style="background: #1e3a8a; color: #bfdbfe;">${c.language}</span>
              <span class="badge-sub" style="background: #3730a3; color: #c7d2fe;">${c.crop}</span>
              <span class="badge-sub" style="background: #581c87; color: #e9d5ff;">${c.topic}</span>
            </div>
          </div>
          <div style="font-weight: 600; font-size: 1.05rem; margin-bottom: 6px; color: #f1f5f9;">
            ${escapeHtml(c.title)}
          </div>
          <div style="font-size: 0.82rem; color: var(--text-muted); margin-bottom: 10px;">
            <strong>Source:</strong> ${escapeHtml(c.source)} ${c.source_url ? `| <a href="${escapeHtml(c.source_url)}" target="_blank" style="color: #38bdf8;">[Link]</a>` : ''}
          </div>
          <div class="chunk-text-box" id="box-${c.id}">${escapeHtml(c.text)}</div>
          <button class="btn-toggle" onclick="toggleExpand('${c.id}')">Toggle Full Text</button>

          <table class="meta-table">
            <tr><td>Document ID</td><td style="font-family: monospace;">${escapeHtml(c.document_id)}</td></tr>
            ${c.section_heading ? `<tr><td>Section Heading</td><td>${escapeHtml(c.section_heading)}</td></tr>` : ''}
            ${c.prev_id ? `<tr><td>Preceding Chunk</td><td><span class="badge-sub">#${c.prev_index} (${c.prev_id.substring(0, 16)}...)</span> | Overlap: <strong>${c.overlap_with_prev.overlap_length} chars</strong></td></tr>` : ''}
            ${c.next_id ? `<tr><td>Succeeding Chunk</td><td><span class="badge-sub">#${c.next_index} (${c.next_id.substring(0, 16)}...)</span> | Overlap: <strong>${c.overlap_with_next.overlap_length} chars</strong></td></tr>` : ''}
          </table>
        </div>
      `).join('');
    }

    function toggleExpand(id) {
      const el = document.getElementById(`box-${id}`);
      if (el) el.classList.toggle('expanded');
    }

    function populateOverlapSelector(chunks) {
      const select = document.getElementById('overlap-select');
      select.innerHTML = chunks.map((c, i) => `
        <option value="${c.id}">Chunk #${c.chunk_index} - ${escapeHtml(c.title)} (${c.char_count} chars)</option>
      `).join('');
      if (chunks.length > 0) {
        renderOverlapDetail(chunks[0].id);
      }
    }

    function renderOverlapDetail(chunkId) {
      const container = document.getElementById('overlap-detail');
      if (!currentDbData || !currentDbData.chunks) return;
      const chunk = currentDbData.chunks.find(c => c.id === chunkId);
      if (!chunk) return;

      const prev = currentDbData.chunks.find(c => c.id === chunk.prev_id);
      const next = currentDbData.chunks.find(c => c.id === chunk.next_id);

      let html = `
        <div style="margin-bottom: 16px; font-weight: 600;">
          Focus Chunk: <span style="color: #34d399;">#${chunk.chunk_index} (${chunk.title})</span>
        </div>
      `;

      if (prev) {
        const overlap = chunk.overlap_with_prev;
        html += `
          <div class="chunk-card" style="border-left: 4px solid #f59e0b;">
            <div class="boundary-title">⬅️ Transition from Preceding Chunk #${prev.chunk_index} → Chunk #${chunk.chunk_index}</div>
            <p style="font-size: 0.85rem; color: #cbd5e1; margin-bottom: 8px;">
              Detected Shared Boundary: <strong>${overlap.overlap_length} characters</strong>
            </p>
            ${overlap.overlap_length > 0 ? `
              <div style="background: #090d16; padding: 10px; border-radius: 4px; font-family: monospace; font-size: 0.85rem; margin-bottom: 10px;">
                <span class="overlap-highlight">${escapeHtml(overlap.overlap_text)}</span>
              </div>
            ` : '<p style="font-size: 0.82rem; color: var(--text-muted);">No shared overlapping text detected across this section boundary.</p>'}
          </div>
        `;
      } else {
        html += `<div class="chunk-card" style="color: var(--text-muted); font-size: 0.85rem;">(First chunk of document — no preceding chunk).</div>`;
      }

      if (next) {
        const overlap = chunk.overlap_with_next;
        html += `
          <div class="chunk-card" style="border-left: 4px solid #38bdf8; margin-top: 14px;">
            <div class="boundary-title">➡️ Transition from Chunk #${chunk.chunk_index} → Succeeding Chunk #${next.chunk_index}</div>
            <p style="font-size: 0.85rem; color: #cbd5e1; margin-bottom: 8px;">
              Detected Shared Boundary: <strong>${overlap.overlap_length} characters</strong>
            </p>
            ${overlap.overlap_length > 0 ? `
              <div style="background: #090d16; padding: 10px; border-radius: 4px; font-family: monospace; font-size: 0.85rem; margin-bottom: 10px;">
                <span class="overlap-highlight">${escapeHtml(overlap.overlap_text)}</span>
              </div>
            ` : '<p style="font-size: 0.82rem; color: var(--text-muted);">No shared overlapping text detected across this section boundary.</p>'}
          </div>
        `;
      } else {
        html += `<div class="chunk-card" style="color: var(--text-muted); font-size: 0.85rem; margin-top: 14px;">(Final chunk of document — no subsequent chunk).</div>`;
      }

      container.innerHTML = html;
    }

    function filterChunks(kw) {
      if (!currentDbData || !currentDbData.chunks) return;
      const lower = kw.toLowerCase().trim();
      if (!lower) {
        renderChunks(currentDbData.chunks);
        return;
      }
      const filtered = currentDbData.chunks.filter(c =>
        c.text.toLowerCase().includes(lower) ||
        c.title.toLowerCase().includes(lower) ||
        c.topic.toLowerCase().includes(lower) ||
        c.crop.toLowerCase().includes(lower) ||
        c.language.toLowerCase().includes(lower) ||
        c.id.toLowerCase().includes(lower)
      );
      renderChunks(filtered);
    }

    async function executeSimilaritySearch() {
      const q = document.getElementById('sim-query').value.trim();
      const dbKey = document.getElementById('db-select').value;
      const container = document.getElementById('sim-results');
      if (!q) return;

      container.innerHTML = "<p>Embedding query and calculating cosine similarity...</p>";
      try {
        const res = await fetch(`/api/search?db=${encodeURIComponent(dbKey)}&q=${encodeURIComponent(q)}`);
        const data = await res.json();
        if (data.error) {
          container.innerHTML = `<p style="color: #ef4444;">Error: ${data.error}</p>`;
          return;
        }

        if (!data.hits || data.hits.length === 0) {
          container.innerHTML = "<p style='color: var(--text-muted);'>No results matched.</p>";
          return;
        }

        container.innerHTML = `
          <div style="font-size: 0.85rem; color: #a7f3d0; margin-bottom: 12px;">
            Results for: <strong>"${escapeHtml(data.query)}"</strong> (${data.hits.length} hits)
          </div>
        ` + data.hits.map(h => `
          <div class="search-hit-box">
            <div style="display: flex; justify-content: space-between; align-items: center;">
              <strong>Rank #${h.rank}: ${escapeHtml(h.title)}</strong>
              <span class="badge-sub">${h.crop} | ${h.language}</span>
            </div>
            <div class="hit-scores">
              <span class="hit-metric">Raw Distance: <strong>${h.raw_distance}</strong></span>
              <span class="hit-metric" style="color: #34d399;">Calculated Cosine Similarity (1 - d): <strong>${h.calculated_similarity}</strong></span>
            </div>
            <div style="font-size: 0.88rem; color: #cbd5e1; font-family: monospace; background: #090d16; padding: 10px; border-radius: 4px; margin-top: 6px;">
              ${escapeHtml(h.text_preview)}
            </div>
          </div>
        `).join('') + `
          <div style="font-size: 0.78rem; color: var(--text-muted); margin-top: 8px;">
            ℹ️ ${escapeHtml(data.note)}
          </div>
        `;
      } catch (err) {
        container.innerHTML = `<p style="color: #ef4444;">Search Error: ${err}</p>`;
      }
    }

    function switchTab(tabId) {
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
      document.querySelector(`[onclick="switchTab('${tabId}')"]`).classList.add('active');
      document.getElementById(tabId).classList.add('active');
    }

    function escapeHtml(str) {
      if (!str) return '';
      return String(str)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#039;');
    }

    // Initial load
    loadDatabase('rag_documents');
  </script>
</body>
</html>
"""


class ChromaViewerHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        params = urllib.parse.parse_qs(parsed.query)

        if path == "/" or path == "/index.html":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode("utf-8"))
            return

        if path == "/api/data":
            db_key = params.get("db", ["rag_documents"])[0]
            data = fetch_database_data(db_key)
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(json.dumps(data).encode("utf-8"))
            return

        if path == "/api/search":
            db_key = params.get("db", ["rag_documents"])[0]
            query = params.get("q", [""])[0]
            results = run_similarity_search(db_key, query)
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(json.dumps(results).encode("utf-8"))
            return

        self.send_response(404)
        self.end_headers()

    def log_message(self, format, *args):
        # Quiet standard server logging to keep terminal clean
        return


def test_databases() -> int:
    """Read-only test mode for automated verification without launching a web server."""
    print("=" * 60)
    print("FarmSaathi ChromaDB Viewer — Read-Only Verification Test")
    print("=" * 60)

    for db_key, cfg in DATABASES.items():
        print(f"\n[Database: {db_key}]")
        print(f"  Configured Name: {cfg['name']}")
        print(f"  Path: {cfg['path']}")
        print(f"  Target Collection: {cfg['collection_name']}")

        result = fetch_database_data(db_key)
        if "error" in result:
            print(f"  [ERROR] {result['error']}")
            return 1

        print(f"  Status: Found existing collection with {result['count']} chunks")
        print(f"  Embedding Dimension: {result['embedding_dimension']}")
        print(f"  Distance Metric: {result['distance_metric']}")

        for i, chunk in enumerate(result["chunks"][:2]):
            print(f"    - Chunk {i+1} ID: {chunk['id']}")
            print(f"      Title: {chunk['title']}")
            print(f"      Crop / Topic: {chunk['crop']} / {chunk['topic']}")
            print(f"      Chars: {chunk['char_count']} chars")

    # Verify similarity search
    print("\n[Testing Semantic Similarity Search]")
    sample_query = "yellow leaves on tomato"
    search_res = run_similarity_search("rag_documents", sample_query, top_k=2)
    if "error" in search_res:
        print(f"  [ERROR] {search_res['error']}")
        return 1

    print(f"  Query: '{sample_query}'")
    for hit in search_res.get("hits", []):
        print(f"    Rank #{hit['rank']}: {hit['title']} (Raw Distance: {hit['raw_distance']}, Cosine Sim: {hit['calculated_similarity']})")

    print("\n[SUCCESS] All ChromaDB collections verified successfully in read-only mode.")
    return 0


def main():
    parser = argparse.ArgumentParser(description="FarmSaathi ChromaDB Database Viewer")
    parser.add_argument("--test", action="store_true", help="Run read-only inspection tests and exit")
    parser.add_argument("--port", type=int, default=8008, help="Port to host viewer UI (default: 8008)")
    parser.add_argument("--host", default="127.0.0.1", help="Host address (default: 127.0.0.1)")
    args = parser.parse_args()

    if args.test:
        sys.exit(test_databases())

    print("=" * 65)
    print(" FarmSaathi Read-Only ChromaDB Database & Chunk Viewer")
    print("=" * 65)
    print(f" Server starting on: http://{args.host}:{args.port}")
    print(" Open the link above in your browser to inspect collections & chunks.")
    print(" Press Ctrl+C to stop the server.")
    print("=" * 65)

    server = HTTPServer((args.host, args.port), ChromaViewerHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down ChromaDB viewer server.")
        server.server_close()


if __name__ == "__main__":
    main()
