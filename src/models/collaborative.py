"""
collaborative.py
----------------
User-based Collaborative Filtering.

Core idea:  Find users who behaved similarly in the past and recommend
            items that they liked but the target user hasn't seen.

Similarity: Cosine similarity on the user-item rating matrix.
            We use mean-centred ratings to handle rating-scale bias
            (a user who always rates 5★ should not look identical to one
            who rates {1,2} for bad and {4,5} for good movies).
"""

import logging
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix

logger = logging.getLogger(__name__)


class UserBasedCF:
    """
    User-Based Collaborative Filtering recommender.

    Parameters
    ----------
    n_neighbors : int
        How many similar users (neighbours) to consider when scoring items.
    min_common : int
        Minimum number of co-rated items two users must share to be
        considered neighbours.  Prevents spurious high similarities from
        users who only share a single rating.
    """

    def __init__(self, n_neighbors: int = 30, min_common: int = 3):
        self.n_neighbors = n_neighbors
        self.min_common  = min_common

        # Populated by fit()
        self._user_item:   pd.DataFrame | None = None   # raw pivot
        self._user_mean:   pd.Series    | None = None   # per-user mean rating
        self._centred:     np.ndarray   | None = None   # mean-centred matrix
        self._sim_matrix:  np.ndarray   | None = None   # user×user cosine sim
        self._user_index:  list         = []             # ordered userId list
        self._item_index:  list         = []             # ordered movieId list
        self._fitted:      bool         = False

    # ── Training ───────────────────────────────────────────────────────────────

    def fit(self, user_item_matrix: pd.DataFrame) -> "UserBasedCF":
        """
        Compute and cache the user-user similarity matrix.

        Parameters
        ----------
        user_item_matrix : pd.DataFrame
            rows = users, columns = movieIds, values = ratings (0 = not rated)
        """
        logger.info("UserBasedCF: computing user-user similarity matrix…")

        self._user_item  = user_item_matrix
        self._user_index = list(user_item_matrix.index)
        self._item_index = list(user_item_matrix.columns)

        matrix = user_item_matrix.values.astype(float)  # shape: (U, I)

        # ── Mean-centering ───────────────────────────────────────────────────
        # Replace 0s with NaN so they don't affect the mean calculation,
        # then fill back with 0 after centering.
        with np.errstate(invalid="ignore"):
            masked        = np.where(matrix == 0, np.nan, matrix)
            self._user_mean = pd.Series(
                np.nanmean(masked, axis=1), index=self._user_index
            )
            mean_col          = self._user_mean.values[:, np.newaxis]
            centred           = np.where(matrix != 0, matrix - mean_col, 0.0)

        self._centred    = centred
        self._sim_matrix = cosine_similarity(centred)   # (U, U)

        # Self-similarity is always 1 — mask it so a user isn't their own neighbour
        np.fill_diagonal(self._sim_matrix, 0.0)

        self._fitted = True
        logger.info(
            f"UserBasedCF fitted: {len(self._user_index)} users × "
            f"{len(self._item_index)} items"
        )
        return self

    # ── Prediction ─────────────────────────────────────────────────────────────

    def predict(self, user_id: int, movie_id: int) -> float:
        """
        Predict the rating user_id would give to movie_id.

        Uses weighted average of neighbour ratings (mean-centred), then
        adds back the target user's mean rating.

        Returns the user mean if no neighbours have rated the item (fallback).
        """
        self._check_fitted()

        if user_id not in self._user_item.index:
            # Cold-start user: return global mean
            return float(self._user_mean.mean())

        if movie_id not in self._user_item.columns:
            return float(self._user_mean.get(user_id, self._user_mean.mean()))

        u_idx = self._user_index.index(user_id)
        i_idx = self._item_index.index(movie_id)

        sim_scores = self._sim_matrix[u_idx]               # (U,)
        item_ratings_centred = self._centred[:, i_idx]     # (U,) centred

        # Only consider neighbours who actually rated this item
        rated_mask = (self._user_item.values[:, i_idx] != 0)
        sim_scores = sim_scores * rated_mask

        # Apply min_common: zero out neighbours with too little overlap
        if self.min_common > 1:
            overlap = (
                (self._user_item.values != 0) &
                (self._user_item.values[u_idx] != 0)
            ).sum(axis=1)
            sim_scores = np.where(overlap >= self.min_common, sim_scores, 0.0)

        # Top-K neighbours
        top_k_idx = np.argsort(sim_scores)[-self.n_neighbors:]
        top_sims  = sim_scores[top_k_idx]
        top_ratings = item_ratings_centred[top_k_idx]

        denom = np.abs(top_sims).sum()
        if denom < 1e-10:
            return float(self._user_mean.get(user_id, self._user_mean.mean()))

        pred = self._user_mean[user_id] + np.dot(top_sims, top_ratings) / denom
        return float(np.clip(pred, 0.5, 5.0))

    # ── Recommendation ─────────────────────────────────────────────────────────

    def recommend(
        self,
        user_id: int,
        n: int = 10,
        already_rated: set | None = None,
    ) -> pd.DataFrame:
        """
        Recommend top-n unseen items for user_id.

        Parameters
        ----------
        user_id       : target user
        n             : number of recommendations to return
        already_rated : set of movieIds to exclude (already seen)

        Returns
        -------
        pd.DataFrame with columns: movieId, predicted_rating, similarity_score
        """
        self._check_fitted()
        already_rated = already_rated or set()

        if user_id not in self._user_item.index:
            logger.warning(
                f"UserBasedCF: unknown user {user_id} — cannot personalise"
            )
            return pd.DataFrame(columns=["movieId", "predicted_rating"])

        u_idx = self._user_index.index(user_id)
        sim_scores = self._sim_matrix[u_idx]

        # Get neighbours' top items
        top_k_idx  = np.argsort(sim_scores)[-self.n_neighbors:]
        top_sims   = sim_scores[top_k_idx]

        scores = {}
        for neighbour_idx, sim in zip(top_k_idx, top_sims):
            if sim <= 0:
                continue
            neighbour_ratings = self._user_item.values[neighbour_idx]
            for i_idx, rating in enumerate(neighbour_ratings):
                if rating == 0:
                    continue
                movie_id = self._item_index[i_idx]
                if movie_id in already_rated:
                    continue
                if movie_id not in scores:
                    scores[movie_id] = {"sim_sum": 0.0, "weighted_sum": 0.0}
                scores[movie_id]["sim_sum"]      += abs(sim)
                scores[movie_id]["weighted_sum"] += sim * rating

        if not scores:
            return pd.DataFrame(columns=["movieId", "predicted_rating"])

        results = []
        user_mean = self._user_mean.get(user_id, self._user_mean.mean())
        for movie_id, vals in scores.items():
            pred = user_mean + vals["weighted_sum"] / (vals["sim_sum"] + 1e-10)
            pred = float(np.clip(pred, 0.5, 5.0))
            results.append({
                "movieId":           movie_id,
                "predicted_rating":  pred,
                "similarity_score":  round(vals["sim_sum"] / self.n_neighbors, 4),
            })

        df = (
            pd.DataFrame(results)
              .sort_values("predicted_rating", ascending=False)
              .head(n)
              .reset_index(drop=True)
        )
        return df

    # ── Explanations ───────────────────────────────────────────────────────────

    def explain(self, user_id: int, movie_id: int, top_k: int = 5) -> dict:
        """
        Explain WHY movie_id was recommended to user_id.

        Returns the top_k most similar users who rated the movie,
        along with their similarity scores and ratings.
        """
        self._check_fitted()
        if user_id not in self._user_item.index:
            return {"error": "Unknown user"}

        u_idx  = self._user_index.index(user_id)
        i_idx  = self._item_index.index(movie_id) if movie_id in self._item_index else None

        if i_idx is None:
            return {"error": "Unknown movie"}

        sim_scores    = self._sim_matrix[u_idx]
        item_ratings  = self._user_item.values[:, i_idx]
        rated_mask    = item_ratings != 0

        combined = [
            {
                "neighbour_userId":  self._user_index[i],
                "similarity":        round(sim_scores[i], 4),
                "neighbour_rating":  item_ratings[i],
            }
            for i in range(len(self._user_index))
            if rated_mask[i] and sim_scores[i] > 0
        ]
        combined.sort(key=lambda x: x["similarity"], reverse=True)

        return {
            "user_id":    user_id,
            "movie_id":   movie_id,
            "neighbours": combined[:top_k],
            "reason":     (
                f"Users similar to user {user_id} who liked this movie: "
                + ", ".join(f"user {d['neighbour_userId']} (sim={d['similarity']})"
                            for d in combined[:3])
            )
        }

    # ── Internals ──────────────────────────────────────────────────────────────

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("Call .fit() before using this model.")
