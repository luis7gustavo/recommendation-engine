"""
metrics.py
----------
Evaluation metrics for recommender systems.

Metrics implemented
───────────────────
  RMSE        — for rating prediction accuracy (SVD / CF)
  Precision@K — fraction of recommended items that are relevant
  Recall@K    — fraction of relevant items captured in top-K
  F1@K        — harmonic mean of Precision@K and Recall@K
  NDCG@K      — normalised discounted cumulative gain (ranking quality)

Evaluation protocol
───────────────────
  For ranking metrics (P@K, R@K, NDCG@K):
    An item is "relevant" if the user's true rating ≥ relevance_threshold.
    The model is evaluated per user, then averaged (macro average).
"""

import logging
import numpy as np
import pandas as pd
from typing import Callable

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Core metric functions
# ─────────────────────────────────────────────────────────────────────────────

def rmse(true_ratings: np.ndarray, pred_ratings: np.ndarray) -> float:
    """Root Mean Squared Error for rating prediction."""
    diff = np.asarray(true_ratings) - np.asarray(pred_ratings)
    return float(np.sqrt(np.mean(diff ** 2)))


def mae(true_ratings: np.ndarray, pred_ratings: np.ndarray) -> float:
    """Mean Absolute Error for rating prediction."""
    diff = np.asarray(true_ratings) - np.asarray(pred_ratings)
    return float(np.mean(np.abs(diff)))


def precision_at_k(
    recommended: list,
    relevant: set,
    k: int,
) -> float:
    """
    Precision@K: fraction of top-K recommendations that are relevant.

    precision@K = |{relevant} ∩ top-K recommended| / K
    """
    top_k = recommended[:k]
    hits  = sum(1 for item in top_k if item in relevant)
    return hits / k if k > 0 else 0.0


def recall_at_k(
    recommended: list,
    relevant: set,
    k: int,
) -> float:
    """
    Recall@K: fraction of relevant items found in top-K.

    recall@K = |{relevant} ∩ top-K recommended| / |{relevant}|
    """
    if not relevant:
        return 0.0
    top_k = recommended[:k]
    hits  = sum(1 for item in top_k if item in relevant)
    return hits / len(relevant)


def f1_at_k(recommended: list, relevant: set, k: int) -> float:
    """Harmonic mean of Precision@K and Recall@K."""
    p = precision_at_k(recommended, relevant, k)
    r = recall_at_k(recommended, relevant, k)
    if p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)


def ndcg_at_k(
    recommended: list,
    relevant: set,
    k: int,
) -> float:
    """
    Normalised Discounted Cumulative Gain @ K.

    Better than P@K because it rewards finding relevant items earlier
    in the ranking.

    DCG@K  = Σ_{i=1}^{K} rel_i / log2(i+1)
    NDCG@K = DCG@K / IDCG@K   (normalised by ideal ordering)
    """
    top_k = recommended[:k]
    dcg   = sum(
        1.0 / np.log2(rank + 2)
        for rank, item in enumerate(top_k)
        if item in relevant
    )
    # Ideal: all relevant items come first
    n_relevant_in_k = min(len(relevant), k)
    idcg  = sum(1.0 / np.log2(rank + 2) for rank in range(n_relevant_in_k))
    return dcg / idcg if idcg > 0 else 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Model evaluator
# ─────────────────────────────────────────────────────────────────────────────

class RecommenderEvaluator:
    """
    Systematic evaluation of recommender models on a held-out test set.

    Usage
    -----
    evaluator = RecommenderEvaluator(test_df, train_df, k=10)

    # Rating prediction models
    rmse_score = evaluator.evaluate_rating_prediction(predict_fn)

    # Ranking models
    ranking_results = evaluator.evaluate_ranking(recommend_fn)
    """

    def __init__(
        self,
        test_df:             pd.DataFrame,
        train_df:            pd.DataFrame,
        k:                   int   = 10,
        relevance_threshold: float = 3.5,
        n_users_sample:      int   = 200,
        random_state:        int   = 42,
    ):
        """
        Parameters
        ----------
        test_df             : held-out ratings (userId, movieId, rating)
        train_df            : training ratings (to identify already-rated items)
        k                   : cutoff for ranking metrics
        relevance_threshold : min rating to call an item "relevant"
        n_users_sample      : max users to evaluate (for speed)
        random_state        : seed for user sampling
        """
        self.test_df             = test_df
        self.train_df            = train_df
        self.k                   = k
        self.relevance_threshold = relevance_threshold

        # Build per-user structures once (avoid recomputing in loops)
        self._test_by_user  = dict(tuple(test_df.groupby("userId")))
        self._train_by_user = dict(tuple(train_df.groupby("userId")))

        # Sample users for efficiency
        rng              = np.random.default_rng(random_state)
        all_users        = list(self._test_by_user.keys())
        sample_size      = min(n_users_sample, len(all_users))
        self._eval_users = rng.choice(all_users, size=sample_size, replace=False).tolist()

        self._all_movie_ids = list(
            pd.concat([train_df, test_df])["movieId"].unique()
        )

        logger.info(
            f"Evaluator ready: {len(self._eval_users)} users | "
            f"K={k} | relevance≥{relevance_threshold}"
        )

    # ── Rating prediction ──────────────────────────────────────────────────────

    def evaluate_rating_prediction(
        self,
        predict_fn: Callable[[int, int], float],
        model_name: str = "model",
    ) -> dict:
        """
        Evaluate rating-prediction accuracy.

        Parameters
        ----------
        predict_fn : callable(userId, movieId) → float
        """
        true_ratings = []
        pred_ratings = []

        for user_id in self._eval_users:
            if user_id not in self._test_by_user:
                continue
            user_test = self._test_by_user[user_id]
            for _, row in user_test.iterrows():
                true_ratings.append(row["rating"])
                pred_ratings.append(predict_fn(user_id, int(row["movieId"])))

        if not true_ratings:
            return {}

        result = {
            "model":  model_name,
            "n_predictions": len(true_ratings),
            "RMSE": round(rmse(true_ratings, pred_ratings), 4),
            "MAE":  round(mae(true_ratings,  pred_ratings), 4),
        }
        logger.info(f"{model_name} — RMSE={result['RMSE']} | MAE={result['MAE']}")
        return result

    # ── Ranking ────────────────────────────────────────────────────────────────

    def evaluate_ranking(
        self,
        recommend_fn: Callable[[int, set], list],
        model_name:   str = "model",
    ) -> dict:
        """
        Evaluate ranking quality with Precision@K, Recall@K, F1@K, NDCG@K.

        Parameters
        ----------
        recommend_fn : callable(userId, already_rated_set) → list of movieIds
                       Must return a ranked list (best first).
        """
        precisions = []
        recalls    = []
        f1s        = []
        ndcgs      = []

        skipped = 0
        for user_id in self._eval_users:
            if user_id not in self._test_by_user:
                skipped += 1
                continue

            user_test   = self._test_by_user[user_id]
            relevant    = set(
                user_test.loc[
                    user_test["rating"] >= self.relevance_threshold, "movieId"
                ].tolist()
            )
            if not relevant:
                skipped += 1
                continue

            already_rated = set(
                self._train_by_user.get(user_id, pd.DataFrame())
                    .get("movieId", pd.Series()).tolist()
            )

            recommended   = recommend_fn(user_id, already_rated)

            precisions.append(precision_at_k(recommended, relevant, self.k))
            recalls.append(   recall_at_k(   recommended, relevant, self.k))
            f1s.append(       f1_at_k(       recommended, relevant, self.k))
            ndcgs.append(     ndcg_at_k(     recommended, relevant, self.k))

        if not precisions:
            logger.warning(f"{model_name}: no valid users for ranking evaluation")
            return {}

        result = {
            "model":       model_name,
            "n_users":     len(precisions),
            f"Precision@{self.k}": round(float(np.mean(precisions)), 4),
            f"Recall@{self.k}":    round(float(np.mean(recalls)),    4),
            f"F1@{self.k}":        round(float(np.mean(f1s)),        4),
            f"NDCG@{self.k}":      round(float(np.mean(ndcgs)),      4),
        }
        logger.info(
            f"{model_name} — "
            f"P@{self.k}={result[f'Precision@{self.k}']} | "
            f"R@{self.k}={result[f'Recall@{self.k}']} | "
            f"NDCG@{self.k}={result[f'NDCG@{self.k}']}"
        )
        return result

    # ── Compare models ─────────────────────────────────────────────────────────

    def compare_models(
        self,
        models: list[dict],
    ) -> pd.DataFrame:
        """
        Evaluate multiple models and return a comparison DataFrame.

        Parameters
        ----------
        models : list of dicts with keys:
            - name         : str
            - predict_fn   : optional callable for RMSE
            - recommend_fn : optional callable for ranking metrics

        Returns
        -------
        pd.DataFrame sorted by NDCG@K descending
        """
        results = []
        for m in models:
            row = {"model": m["name"]}
            if "predict_fn" in m:
                row.update(
                    self.evaluate_rating_prediction(m["predict_fn"], m["name"])
                )
            if "recommend_fn" in m:
                row.update(
                    self.evaluate_ranking(m["recommend_fn"], m["name"])
                )
            results.append(row)

        df = pd.DataFrame(results).set_index("model")
        # Sort by NDCG if available, else RMSE
        ndcg_col = f"NDCG@{self.k}"
        if ndcg_col in df.columns:
            df = df.sort_values(ndcg_col, ascending=False)
        elif "RMSE" in df.columns:
            df = df.sort_values("RMSE")

        return df
