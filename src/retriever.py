"""
Hybrid Retrieval Engine with Dense (FAISS + BAAI/bge-small-en-v1.5),
Sparse (BM25Okapi), Reciprocal Rank Fusion (RRF), Cross-Encoder Reranking,
and Temporal Supersession Handling.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from src.chunker import Chunk

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

HISTORICAL_QUERY_PATTERNS = [
    re.compile(r"\b(repealed|superseded|withdrawn|prior\s+to\s+202[45]|before\s+202[45]|changed\s+from)\b", re.I),
    re.compile(r"\bcompare\b.*\b(?:old|previous|earlier|2022|2023|repealed|superseded)\b", re.I),
    re.compile(
        r"\b(?:the\s+)?(?:old|previous|earlier|former)\s+(?:rbi\s+)?"
        r"(?:circular|circulars|direction|directions|guideline|guidelines|rule|rules|framework|norm|norms|limit|limits)\b",
        re.I,
    ),
    re.compile(r"\bwhat\s+(?:did|were|was)\b.*\b(?:2022|2023|old|previous|earlier|repealed|superseded)\b", re.I),
    re.compile(r"\b(?:under|in|per|from)\s+(?:the\s+)?(?:repealed|superseded|old|previous|earlier)\b", re.I),
    re.compile(r"\b(?:under|in)\s+(?:the\s+)?(?:2022|2023)\s+(?:rbi\s+)?(?:digital\s+lending|dlg|offline)\b", re.I),
]

CURRENT_LAW_OVERRIDE_PATTERN = re.compile(r"\b(current|currently|now|today|in\s+force|active)\b", re.I)
COMPARATIVE_PATTERN = re.compile(r"\b(compare|versus|vs\.?|differ|difference|changed\s+from)\b", re.I)


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float
    dense_rank: Optional[int] = None
    bm25_rank: Optional[int] = None
    rerank_score: Optional[float] = None


def tokenize_regulatory(text: str) -> List[str]:
    """Tokenizer tailored for Indian financial regulation (keeps numbers, Rs amounts, acronyms, clauses)."""
    text = text.lower()
    text = text.replace("₹", " rs ")
    # Normalize Indian comma-separated numbers like 1,00,000 -> 100000 while keeping original token too
    tokens = re.findall(r"[a-z0-9]+(?:[\.\-/%][a-z0-9]+)*", text)
    expanded = []
    for t in tokens:
        expanded.append(t)
        if "," in t:
            expanded.append(t.replace(",", ""))
    # Also capture comma-formatted numbers cleanly
    for num in re.findall(r"\d{1,3}(?:,\d{2,3})+", text):
        expanded.append(num.replace(",", ""))
    return expanded


def is_historical_query(query: str) -> bool:
    # Current-law phrasing keeps repealed circulars filtered unless explicitly comparing versions
    if CURRENT_LAW_OVERRIDE_PATTERN.search(query) and not COMPARATIVE_PATTERN.search(query):
        return False
    return any(p.search(query) for p in HISTORICAL_QUERY_PATTERNS)


class HybridRetriever:
    """
    Supports:
      - mode='dense': FAISS cosine similarity over BAAI/bge-small-en-v1.5
      - mode='bm25': BM25Okapi keyword retrieval
      - mode='hybrid': Reciprocal Rank Fusion (RRF) of dense + BM25
      - use_reranker=True: CrossEncoder reranking of top-15 candidates down to top-k
      - handle_supersession=True: Temporal version-aware filtering that excludes
        superseded circulars for current-law queries and emits a supersession advisory.
    """

    def __init__(
        self,
        chunks: List[Chunk],
        embed_model_name: str = "BAAI/bge-small-en-v1.5",
        rerank_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        shared_embedder: Optional[SentenceTransformer] = None,
        shared_reranker: Optional[CrossEncoder] = None,
    ):
        self.chunks = chunks
        self.embed_model_name = embed_model_name
        self.rerank_model_name = rerank_model_name
        self.embedder = shared_embedder or SentenceTransformer(embed_model_name)
        self._reranker = shared_reranker

        # Build Dense FAISS index (cosine similarity via L2-normalized Inner Product)
        # Uses deterministic disk cache keyed by model + full chunk IDs & texts for reproducibility
        import hashlib
        from pathlib import Path
        texts = [c.text for c in chunks]
        hasher = hashlib.sha256()
        hasher.update(f"{embed_model_name}::{len(chunks)}".encode("utf-8"))
        for c in chunks:
            hasher.update(b"\x00")
            hasher.update(c.chunk_id.encode("utf-8"))
            hasher.update(b"\x01")
            hasher.update(c.text.encode("utf-8"))
        sig = hasher.hexdigest()[:16]
        cache_dir = Path(__file__).resolve().parent.parent / "data" / "cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"emb_{sig}.npy"
        if cache_file.exists():
            self.embeddings = np.load(str(cache_file)).astype(np.float32)
        else:
            embeddings = self.embedder.encode(
                texts,
                batch_size=32,
                show_progress_bar=False,
                normalize_embeddings=True,
            )
            self.embeddings = np.asarray(embeddings, dtype=np.float32)
            np.save(str(cache_file), self.embeddings)
        dim = self.embeddings.shape[1]
        self.faiss_index = faiss.IndexFlatIP(dim)
        self.faiss_index.add(self.embeddings)

        # Build BM25 index
        self.tokenized_corpus = [tokenize_regulatory(c.text) for c in chunks]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def _get_reranker(self) -> CrossEncoder:
        if self._reranker is None:
            self._reranker = CrossEncoder(self.rerank_model_name)
        return self._reranker

    def _dense_search(self, query: str, pool_k: int) -> List[Tuple[int, float]]:
        q_text = BGE_QUERY_PREFIX + query if "bge" in self.embed_model_name.lower() else query
        q_emb = self.embedder.encode([q_text], normalize_embeddings=True)
        q_emb = np.asarray(q_emb, dtype=np.float32)
        scores, idxs = self.faiss_index.search(q_emb, min(pool_k, len(self.chunks)))
        return [(int(i), float(s)) for i, s in zip(idxs[0], scores[0]) if i >= 0]

    def _bm25_search(self, query: str, pool_k: int) -> List[Tuple[int, float]]:
        q_tokens = tokenize_regulatory(query)
        scores = self.bm25.get_scores(q_tokens)
        top_idxs = np.argsort(scores)[::-1][: min(pool_k, len(self.chunks))]
        return [(int(i), float(scores[i])) for i in top_idxs if scores[i] > 0]

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid",
        use_reranker: bool = False,
        handle_supersession: bool = True,
        rrf_k: int = 60,
    ) -> Tuple[List[RetrievedChunk], List[str]]:
        """
        Returns:
          (retrieved_chunks, supersession_advisories)
        """
        pool_k = max(25, top_k * 5)
        dense_res = self._dense_search(query, pool_k) if mode in ("dense", "hybrid") else []
        bm25_res = self._bm25_search(query, pool_k) if mode in ("bm25", "hybrid") else []

        dense_rank_map = {idx: rank for rank, (idx, _) in enumerate(dense_res, start=1)}
        bm25_rank_map = {idx: rank for rank, (idx, _) in enumerate(bm25_res, start=1)}
        dense_score_map = {idx: sc for idx, sc in dense_res}
        bm25_score_map = {idx: sc for idx, sc in bm25_res}

        if mode == "dense":
            scored_ids = dense_res
        elif mode == "bm25":
            scored_ids = bm25_res
        elif mode == "hybrid":
            all_ids = set(dense_rank_map.keys()) | set(bm25_rank_map.keys())
            rrf_scores = {}
            for idx in all_ids:
                s = 0.0
                if idx in dense_rank_map:
                    s += 1.0 / (rrf_k + dense_rank_map[idx])
                if idx in bm25_rank_map:
                    s += 1.0 / (rrf_k + bm25_rank_map[idx])
                rrf_scores[idx] = s
            scored_ids = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        else:
            raise ValueError(f"Unsupported retrieval mode: {mode}")

        # Temporal supersession filtering
        advisories: List[str] = []
        allow_historical = is_historical_query(query)
        filtered: List[RetrievedChunk] = []
        superseded_seen: Dict[str, str] = {}

        for idx, score in scored_ids:
            ch = self.chunks[idx]
            if handle_supersession and not allow_historical and ch.status == "superseded":
                if ch.doc_id not in superseded_seen:
                    superseded_seen[ch.doc_id] = ch.superseded_by or "newer RBI direction"
                    advisories.append(
                        f"Filtered superseded circular '{ch.doc_title}' ({ch.date}); "
                        f"replaced by {ch.superseded_by}."
                    )
                continue
            filtered.append(
                RetrievedChunk(
                    chunk=ch,
                    score=score,
                    dense_rank=dense_rank_map.get(idx),
                    bm25_rank=bm25_rank_map.get(idx),
                )
            )

        # Optional Cross-Encoder Reranking on top-15 candidates
        if use_reranker and filtered:
            reranker = self._get_reranker()
            candidates = filtered[:15]
            pairs = [(query, rc.chunk.text[:1500]) for rc in candidates]
            ce_scores = reranker.predict(pairs, show_progress_bar=False)
            for rc, ce_sc in zip(candidates, ce_scores):
                rc.rerank_score = float(ce_sc)
                rc.score = float(ce_sc)
            candidates.sort(key=lambda x: x.score, reverse=True)
            filtered = candidates

        # Attach top dense score on result[0] for downstream evidence-sufficiency checks
        top_results = filtered[:top_k]
        for rc in top_results:
            if rc.rerank_score is None and mode == "hybrid":
                # Keep RRF score in rc.score, attach dense cosine score as attribute for gating
                rc.dense_cosine = dense_score_map.get(self.chunks.index(rc.chunk), 0.0)
            elif mode == "dense":
                rc.dense_cosine = rc.score
            else:
                rc.dense_cosine = dense_score_map.get(self.chunks.index(rc.chunk), 0.0)
        return top_results, advisories
