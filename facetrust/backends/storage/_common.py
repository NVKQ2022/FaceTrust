"""
Shared vector normalization, dimension validation, and multi-template cosine
ranking utilities for FaceTrust local storage backends.
"""

from typing import Dict, Iterable, List, Optional, Tuple
import numpy as np

from facetrust.core.types import MatchResult


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Flattens a vector to 1-D float32 and L2-normalizes it."""
    arr = np.asarray(vec, dtype=np.float32).flatten()
    if arr.size == 0:
        raise ValueError("Embedding vector cannot be empty.")
    norm = float(np.linalg.norm(arr))
    return arr / norm if norm > 0.0 else arr


def validate_embedding_dim(vec: np.ndarray, expected_dim: Optional[int]) -> int:
    """Validates vector dimensionality and returns its dimension size."""
    actual = int(vec.shape[0])
    if expected_dim is not None and actual != expected_dim:
        raise ValueError(
            f"Embedding dimension mismatch: expected {expected_dim}-D, got {actual}-D."
        )
    return actual


def rank_multi_template_matches(
    entries: Iterable[Tuple[str, np.ndarray]],
    query_embedding: np.ndarray,
    top_k: int = 1,
    threshold: float = 0.40,
    expected_dim: Optional[int] = None,
) -> List[MatchResult]:
    """
    Computes dot-product cosine similarity across (identity_id, embedding) pairs
    and aggregates the highest-scoring template per unique identity.
    """
    q_emb = l2_normalize(query_embedding)
    validate_embedding_dim(q_emb, expected_dim)

    pairs = list(entries)
    if not pairs:
        return []

    matrix = np.stack([vec for _, vec in pairs], axis=0)
    sims = np.dot(matrix, q_emb)

    best_per_id: Dict[str, float] = {}
    for idx, score in enumerate(sims):
        ident = pairs[idx][0]
        score_f = float(score)
        if ident not in best_per_id or score_f > best_per_id[ident]:
            best_per_id[ident] = score_f

    ranked = sorted(best_per_id.items(), key=lambda item: item[1], reverse=True)
    matches: List[MatchResult] = []
    for rank_idx, (ident, score_f) in enumerate(ranked[:top_k], start=1):
        if score_f >= threshold:
            matches.append(
                MatchResult(
                    identity_id=ident,
                    similarity=round(score_f, 4),
                    rank=rank_idx,
                )
            )
    return matches
