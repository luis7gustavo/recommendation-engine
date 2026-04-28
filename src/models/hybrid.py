"""
hybrid.py
---------
Hybrid Recommender that combines three component models:

    score_final = α * collaborative + β * content + γ * matrix_factorization

Where α + β + γ should sum to 1.0 (they are automatically normalised).

Design rationale
----------------
Each approach has complementary strengths and weaknesses:

  ┌───────────────────┬──────────────────────────────┬─────────────────────────┐
  │ Model             │ Strength                     │ Weakness                │
  ├───────────────────┼──────────────────────────────┼─────────────────────────┤
  │ Collaborative CF  │ Captures taste community     │ Cold start, sparse data │
  │ Content-Based     │ Works for new items/users    │ Genre-only, narrow      │
  │ SVD               │ Latent patterns, accuracy    │ Black-box, cold start   │
  └───────────────────┴──────────────────────────────┴─────────────────────────┘

By combining them, we mitigate individual weaknesses.

Score normalisation
-------------------
Each model produces scores on different scales:
  - CF:      predicted rating  [0.5, 5.0]
  - Content: cosine similarity [0.0, 1.0]
  - SVD:     predicted rating  [0.5, 5.0]

Before combining, all scores are min-max normalised to [0, 1] within
each candidate set.  This ensures weights (α, β, γ) are comparable.
"""

import logging
import numpy as np
import pandas as pd
from typing import Optional

from src.models.collaborative       import UserBasedCF
from src.models.content_based       import ContentBasedFilter
from src.models.matrix_factorization import SVDRecommender

logger = logging.getLogger(__name__)


class HybridRecommender:
    """
    Weighted hybrid of UserBasedCF + ContentBased + SVD.

    Parameters
    ----------
    alpha : float  – weight for collaborative filtering
    beta  : float  – weight for content-based filtering
    gamma : float  – weight for SVD / matrix factorization

    The three weights are automatically normalised to sum to 1.
    Setting a weight to 0 effectively disables that component.
    """

    def __init__(
        self,
        alpha: float = 0.4,
        beta:  float = 0.2,
        gamma: float = 0.4,
    ):
        self.alpha = alpha
        self.beta  = beta
        self.gamma = gamma

        # Normalise weights
        total = alpha + beta + gamma
        if total == 0:
            raise ValueError("At least one weight must be non-zero.")
        self._w_cf      = alpha / total
        self._w_content = beta  / total
        self._w_svd     = gamma / total

        # Component models — injected via .fit()
        self._cf:      UserBasedCF        | None = None
        self._content: ContentBasedFilter | None = None
        self._svd:     SVDRecommender     | None = None
        self._fitted:  bool               = False

        logger.info(
            f"HybridRecommender weights: "
            f"CF={self._w_cf:.2f} | Content={self._w_content:.2f} | SVD={self._w_svd:.2f}"
        )

    # ── Attach pre-trained models ──────────────────────────────────────────────

    def fit(
        self,
        cf_model:      UserBasedCF,
        content_model: ContentBasedFilter,
        svd_model:     SVDRecommender,
    ) -> "HybridRecommender":
        """
        Attach already-trained component models.
        The hybrid itself has no training step — it only combines scores.
        """
        self._cf      = cf_model
        self._content = content_model
        self._svd     = svd_model
        self._fitted  = True
        logger.info("HybridRecommender: component models attached.")
        return self

    # ── Recommendation ─────────────────────────────────────────────────────────

    def recommend(
        self,
        user_id:       int,
        user_ratings:  pd.DataFrame,
        all_movie_ids: list,
        n:             int = 10,
        already_rated: set | None = None,
    ) -> pd.DataFrame:
        """
        Generate top-n hybrid recommendations for user_id.

        Steps
        -----
        1. Collect raw scores from each component for all candidate items.
        2. Min-max normalise scores per component.
        3. Compute weighted final score.
        4. Sort and return top-n.

        Parameters
        ----------
        user_id       : target user
        user_ratings  : all historical ratings for this user
        all_movie_ids : full item pool to score
        n             : number of recommendations
        already_rated : items to exclude
        """
        self._check_fitted()
        already_rated  = already_rated or set()
        candidates     = [m for m in all_movie_ids if m not in already_rated]

        if not candidates:
            return pd.DataFrame(columns=["movieId", "hybrid_score"])

        scores_cf      = self._collect_cf_scores(user_id, candidates)
        scores_content = self._collect_content_scores(user_id, user_ratings, candidates)
        scores_svd     = self._collect_svd_scores(user_id, candidates)

        # Normalise each component's scores to [0, 1]
        cf_norm      = _minmax_normalize(scores_cf)
        content_norm = _minmax_normalize(scores_content)
        svd_norm     = _minmax_normalize(scores_svd)

        # Combine
        final_scores = (
            self._w_cf      * cf_norm +
            self._w_content * content_norm +
            self._w_svd     * svd_norm
        )

        df = pd.DataFrame({
            "movieId":       candidates,
            "hybrid_score":  final_scores,
            "cf_score":      cf_norm,
            "content_score": content_norm,
            "svd_score":     svd_norm,
        })

        df = (
            df.sort_values("hybrid_score", ascending=False)
              .head(n)
              .reset_index(drop=True)
        )
        return df

    # ── Scoring utilities ──────────────────────────────────────────────────────

    def _collect_cf_scores(self, user_id: int, candidates: list) -> np.ndarray:
        """Get collaborative filtering predicted ratings for all candidates."""
        if self._w_cf == 0 or self._cf is None:
            return np.zeros(len(candidates))

        scores = np.array([
            self._cf.predict(user_id, mid)
            for mid in candidates
        ])
        return scores

    def _collect_content_scores(
        self,
        user_id: int,
        user_ratings: pd.DataFrame,
        candidates: list,
    ) -> np.ndarray:
        """Get content-based scores for all candidates."""
        if self._w_content == 0 or self._content is None:
            return np.zeros(len(candidates))

        scores = np.array([
            self._content.score_item(user_ratings, mid)
            for mid in candidates
        ])
        return scores

    def _collect_svd_scores(self, user_id: int, candidates: list) -> np.ndarray:
        """Get SVD predicted ratings for all candidates."""
        if self._w_svd == 0 or self._svd is None:
            return np.zeros(len(candidates))

        scores = np.array([
            self._svd.predict(user_id, mid)
            for mid in candidates
        ])
        return scores

    # ── Explanation ────────────────────────────────────────────────────────────

    def explain(
        self,
        user_id:      int,
        movie_id:     int,
        user_ratings: pd.DataFrame,
    ) -> dict:
        """
        Multi-level explanation for a hybrid recommendation.

        Returns contributions from each component model and
        a human-readable rationale.
        """
        self._check_fitted()

        cf_score      = self._cf.predict(user_id, movie_id)       if self._cf      else 0.0
        content_score = self._content.score_item(user_ratings, movie_id) if self._content else 0.0
        svd_score     = self._svd.predict(user_id, movie_id)      if self._svd     else 0.0

        # Build rich sub-explanations
        cf_detail      = self._cf.explain(user_id, movie_id)      if self._cf      else {}
        content_detail = self._content.explain(user_ratings, movie_id) if self._content else {}
        svd_detail     = self._svd.explain(user_id, movie_id)     if self._svd     else {}

        hybrid_score = (
            self._w_cf      * cf_score +
            self._w_content * content_score +
            self._w_svd     * svd_score
        )

        reasons = []
        if cf_score > 3.5:
            reasons.append(
                f"Users similar to you gave this movie ~{cf_score:.1f}★ on average"
            )
        if content_score > 0.3:
            reasons.append(
                f"This movie shares genre characteristics with films you enjoyed"
            )
        if svd_score > 3.5:
            reasons.append(
                f"Your latent preference profile aligns with this movie (SVD score {svd_score:.2f})"
            )

        return {
            "movie_id":       movie_id,
            "user_id":        user_id,
            "hybrid_score":   round(hybrid_score, 4),
            "components": {
                "collaborative": {
                    "raw_score":  round(cf_score,      4),
                    "weight":     round(self._w_cf,    4),
                    "detail":     cf_detail,
                },
                "content_based": {
                    "raw_score":  round(content_score, 4),
                    "weight":     round(self._w_content, 4),
                    "detail":     content_detail,
                },
                "svd": {
                    "raw_score":  round(svd_score,     4),
                    "weight":     round(self._w_svd,   4),
                    "detail":     svd_detail,
                },
            },
            "reason": " | ".join(reasons) if reasons else "Recommended based on your overall profile.",
        }

    # ── Weight tuning ──────────────────────────────────────────────────────────

    def set_weights(self, alpha: float, beta: float, gamma: float) -> None:
        """
        Update component weights at runtime (e.g., from Streamlit sliders).
        Weights are re-normalised automatically.
        """
        total = alpha + beta + gamma
        if total == 0:
            raise ValueError("Weights cannot all be zero.")
        self._w_cf      = alpha / total
        self._w_content = beta  / total
        self._w_svd     = gamma / total
        logger.info(
            f"Weights updated → CF={self._w_cf:.2f} | "
            f"Content={self._w_content:.2f} | SVD={self._w_svd:.2f}"
        )

    # ── Internals ──────────────────────────────────────────────────────────────

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("Call .fit() before using this model.")


# ─── Utility ───────────────────────────────────────────────────────────────────

def _minmax_normalize(arr: np.ndarray) -> np.ndarray:
    """
    Normalise array to [0, 1].
    If all values are the same, return zeros (no information).
    """
    mn, mx = arr.min(), arr.max()
    if mx == mn:
        return np.zeros_like(arr, dtype=float)
    return (arr - mn) / (mx - mn)
