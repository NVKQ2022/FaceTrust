"""
Shared vector normalization and multi-template cosine ranking utilities
for FaceTrust local storage backends.
"""

from typing import Dict, Iterable, List, Tuple
import numpy as np

from facetrust.core.types import MatchResult


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Flattens a vector to 1-D float32 and L2-normalizes it."""
    arr = np.asarray(vec, dtype=np.float32).flatten()
    norm = float(np.linalg.norm(arr))
    return arr / norm if norm > 0.0 else arr


def rank_multi_template_matches(
    entries: Iterable[Tuple[str, np.ndarray]],
    query_embedding: np.ndarray,
    top_k: int = 1,
    threshold: float = 0.40,
) -> List[MatchResult]:
    """
    Computes dot-product cosine similarity across (identity_id, embedding) pairs
    and aggregates the highest-scoring template per unique identity.
    """
    pairs = list(entries)
    if not pairs:
        return []

    q_emb = l2_normalize(query_embedding)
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
