"""
retriever.py
Phase 1 (also used in Phase 3): Hybrid TF-IDF + embedding retriever.

Loads prebuilt index from data/ and exposes retrieve(query, domain, top_k).
Confidence score flows to escalation.py and output.py.

Fixes applied:
  1. Score normalization (TF-IDF + embeddings) before combining
  2. Calibrated confidence formula: score / (score + 0.1)
  3. Garbage-chunk filtering (combined > 0.05 threshold)
  4. Soft domain boost instead of hard zero-mask
  5. Query preprocessing (lowercase + strip)
  6. Title-match bonus for high-signal chunks
"""

import os
import json
import pickle
import logging
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

log = logging.getLogger(__name__)

# Optional: sentence-transformers for semantic scoring
try:
    from sentence_transformers import SentenceTransformer
    _ST_AVAILABLE = True
except ImportError:
    _ST_AVAILABLE = False
    log.warning("sentence-transformers not installed. Using TF-IDF only.")


TFIDF_WEIGHT     = 0.6   # weight for TF-IDF score in hybrid
EMBEDDING_WEIGHT = 0.4   # weight for semantic score in hybrid

# Soft domain boost: preferred domain gets 1.0, others get DOMAIN_SOFT_OTHER
DOMAIN_PREFERRED  = 1.0
DOMAIN_SOFT_OTHER = 0.3

# Minimum combined score to be considered a valid chunk
MIN_SCORE_THRESHOLD = 0.05

# Title-match bonus (added to combined score)
TITLE_BONUS = 0.1

# Corpus coverage: domains with fewer than this many chunks get a confidence penalty
THIN_CORPUS_THRESHOLD = 30
THIN_CORPUS_PENALTY   = 0.7   # multiply confidence by this factor


def _normalize(scores: np.ndarray) -> np.ndarray:
    """Min-max normalise to [0, 1]. If all zeros, return as-is."""
    mx = scores.max()
    if mx == 0:
        return scores
    return scores / mx


def _clean_query(q: str) -> str:
    """Simple query preprocessing: lowercase and strip whitespace."""
    return q.lower().strip()


class HybridRetriever:
    """
    Retrieves top-k corpus chunks for a query.
    Returns chunks + a calibrated confidence score (0.0–1.0).

    Pipeline:
        TF-IDF → normalize
        Embedding → normalize
        → weighted combine
        → title bonus
        → soft domain boost
        → filter garbage chunks
        → top-k
        → calibrated confidence: score / (score + 0.1)
    """

    def __init__(
        self,
        chunks_path:    str = "data/chunks_all.json",
        index_path:     str = "data/tfidf_index.pkl",
        embed_model:    str = "all-MiniLM-L6-v2",
        use_embeddings: bool = True,
    ):
        # ── Load chunks ──────────────────────────────────────────────────
        log.info(f"Loading chunks from {chunks_path}")
        with open(chunks_path, "r", encoding="utf-8") as f:
            self.chunks = json.load(f)
        log.info(f"  {len(self.chunks)} chunks loaded.")

        # ── Compute per-domain chunk counts (coverage awareness) ─────────
        from collections import Counter
        self.domain_chunk_counts: dict[str, int] = Counter(
            c["domain"] for c in self.chunks
        )
        for dom, cnt in self.domain_chunk_counts.items():
            coverage = "⚠ THIN" if cnt < THIN_CORPUS_THRESHOLD else "OK"
            log.info(f"  [{dom}] {cnt} chunks  [{coverage}]")

        # ── Load TF-IDF index ────────────────────────────────────────────
        log.info(f"Loading TF-IDF index from {index_path}")
        with open(index_path, "rb") as f:
            data = pickle.load(f)
        self.vectorizer = data["vectorizer"]
        self.tfidf_matrix = data["matrix"]   # shape: (n_chunks, n_features)
        log.info(f"  TF-IDF matrix: {self.tfidf_matrix.shape}")

        # ── Load sentence embeddings (optional) ──────────────────────────
        self.embed_model = None
        self.chunk_embeddings = None
        embed_cache = "data/chunk_embeddings.npy"

        if use_embeddings and _ST_AVAILABLE:
            log.info(f"Loading embedding model: {embed_model}")
            self.embed_model = SentenceTransformer(embed_model)

            if os.path.exists(embed_cache):
                log.info("  Loading cached embeddings from disk...")
                self.chunk_embeddings = np.load(embed_cache)
            else:
                log.info("  Computing embeddings for all chunks (this takes a few minutes)...")
                texts = [c["text"] for c in self.chunks]
                self.chunk_embeddings = self.embed_model.encode(
                    texts,
                    batch_size=64,
                    show_progress_bar=True,
                    normalize_embeddings=True,   # pre-normalize for cosine
                )
                np.save(embed_cache, self.chunk_embeddings)
                log.info(f"  Saved embeddings → {embed_cache}")
        elif use_embeddings and not _ST_AVAILABLE:
            log.warning("Embeddings requested but sentence-transformers unavailable. TF-IDF only.")

    # ── Domain soft-boost mask ────────────────────────────────────────────────

    def _domain_boost(self, domain: str | None) -> np.ndarray:
        """
        Soft domain weighting:
          - Preferred domain chunks → multiplied by DOMAIN_PREFERRED (1.0)
          - Other domain chunks     → multiplied by DOMAIN_SOFT_OTHER (0.3)
        This keeps cross-domain results visible but deprioritised.
        """
        if not domain:
            return np.ones(len(self.chunks), dtype=float)
        mask = np.array(
            [c["domain"].lower() == domain.lower() for c in self.chunks],
            dtype=float,
        )
        # 1 → DOMAIN_PREFERRED, 0 → DOMAIN_SOFT_OTHER
        return mask * DOMAIN_PREFERRED + (1 - mask) * DOMAIN_SOFT_OTHER

    # ── Title-match bonus ─────────────────────────────────────────────────────

    def _title_bonus(self, query: str) -> np.ndarray:
        """
        Add a small bonus for chunks whose title contains any query word.
        High-signal titles (e.g. "reset password") deserve a nudge.
        """
        words = set(query.lower().split())
        bonus = np.array(
            [
                TITLE_BONUS if any(w in c["title"].lower() for w in words) else 0.0
                for c in self.chunks
            ],
            dtype=float,
        )
        return bonus

    # ── TF-IDF scores ─────────────────────────────────────────────────────────

    def _tfidf_scores(self, query: str) -> np.ndarray:
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.tfidf_matrix).flatten()
        return scores

    # ── Embedding scores ──────────────────────────────────────────────────────

    def _embedding_scores(self, query: str) -> np.ndarray | None:
        if self.embed_model is None or self.chunk_embeddings is None:
            return None
        q_emb = self.embed_model.encode(
            [query], normalize_embeddings=True
        )
        # chunk_embeddings already normalized → dot product = cosine similarity
        scores = (self.chunk_embeddings @ q_emb.T).flatten()
        return scores

    # ── Main retrieve ─────────────────────────────────────────────────────────

    def retrieve(
        self,
        query:  str,
        domain: str | None = None,
        top_k:  int = 5,
    ) -> tuple[list[dict], float]:
        """
        Returns:
            (top_chunks, confidence_score)

            top_chunks      : list of chunk dicts, best first
            confidence_score: calibrated float 0.0–1.0
                              < 0.4  → likely corpus gap → escalate
                              0.4–0.7 → gray zone → use soft rules
                              > 0.7  → reliable match → answer
        """
        # Fix 5: preprocess query
        query = _clean_query(query)

        # Fix 1a: TF-IDF → normalize
        tfidf_scores = _normalize(self._tfidf_scores(query))

        # Fix 1b: Embeddings → normalize
        embed_scores = self._embedding_scores(query)
        if embed_scores is not None:
            embed_scores = _normalize(embed_scores)

        # Combine
        if embed_scores is not None:
            combined = (
                TFIDF_WEIGHT * tfidf_scores
                + EMBEDDING_WEIGHT * embed_scores
            )
        else:
            combined = tfidf_scores

        # Fix 6: title-match bonus
        combined = combined + self._title_bonus(query)

        # Fix 4: soft domain boost (instead of hard zero-mask)
        combined = combined * self._domain_boost(domain)

        # Fix 3: filter garbage chunks below threshold
        valid_idx = np.where(combined > MIN_SCORE_THRESHOLD)[0]
        if len(valid_idx) > 0:
            top_idx = valid_idx[np.argsort(combined[valid_idx])[::-1][:top_k]]
        else:
            # Fall back to all chunks if nothing clears threshold
            log.warning("No chunks cleared the score threshold. Falling back.")
            top_idx = np.argsort(combined)[::-1][:top_k]

        top_chunks = [self.chunks[i] for i in top_idx]
        top_scores = combined[top_idx]

        # Fix 2: calibrated confidence formula
        raw_score = float(top_scores[0]) if len(top_scores) > 0 else 0.0
        confidence = raw_score / (raw_score + 0.1)

        # Corpus coverage awareness: penalise thin domains
        if domain:
            chunk_count = self.domain_chunk_counts.get(domain.lower(), 0)
            if chunk_count < THIN_CORPUS_THRESHOLD:
                original_conf = confidence
                confidence *= THIN_CORPUS_PENALTY
                log.warning(
                    f"  [THIN CORPUS] domain='{domain}' only has {chunk_count} chunks "
                    f"(< {THIN_CORPUS_THRESHOLD}). Confidence reduced: "
                    f"{original_conf:.3f} → {confidence:.3f}. "
                    "Answer may be incomplete."
                )

        log.debug(
            f"  retrieve: query='{query[:60]}' domain={domain} "
            f"raw={raw_score:.3f} conf={confidence:.3f} "
            f"top_title='{top_chunks[0]['title'][:50] if top_chunks else 'N/A'}'"
        )

        return top_chunks, confidence

    # ── Utility ───────────────────────────────────────────────────────────────

    def format_passages(self, chunks: list[dict], max_chars: int = 3000) -> str:
        """Format retrieved chunks into a single context string for the LLM."""
        parts = []
        total = 0
        for i, c in enumerate(chunks):
            block = (
                f"[Source {i+1}: {c['title']} | {c['url']}]\n"
                f"{c['text']}"
            )
            if total + len(block) > max_chars:
                break
            parts.append(block)
            total += len(block)
        return "\n\n---\n\n".join(parts)


# ── Quick smoke test ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO)

    # Run from project root: python code/retriver.py
    retriever = HybridRetriever(use_embeddings=True)

    test_queries = [
        ("how do I reset my password", "hackerrank"),
        ("dispute a visa transaction", "visa"),
        ("how many messages can I send per day", "claude"),
        ("fraud on my card", "visa"),
        ("assessment time limit", "hackerrank"),
    ]

    print("\n" + "="*60)
    print("RETRIEVER SMOKE TEST (with all fixes applied)")
    print("="*60)
    for query, domain in test_queries:
        chunks, conf = retriever.retrieve(query, domain=domain, top_k=3)
        print(f"\nQuery : {query}")
        print(f"Domain: {domain}  |  Confidence: {conf:.3f}")
        if chunks:
            print(f"Top-1 : {chunks[0]['title'][:70]}")
            print(f"        {chunks[0]['text'][:120]}...")