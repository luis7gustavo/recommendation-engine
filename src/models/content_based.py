"""
content_based.py
----------------
Content-Based Filtering using movie genres.

Core idea:  Represent each movie as a TF-IDF vector over its genre tags.
            Recommend items whose genre profile is most similar to items
            the target user liked.

Why TF-IDF instead of simple one-hot?
  - TF-IDF down-weights very common genres (e.g., "Drama" appears in 70%
    of movies) and up-weights rare, discriminative genres.
  - This gives more informative similarity scores.
"""

import logging
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


class ContentBasedFilter:
    """
    Content-Based recommender using TF-IDF on movie genres.

    Parameters
    ----------
    min_df : int or float
        Ignore genre terms that appear in fewer than min_df movies.
    max_df : float
        Ignore genre terms that appear in more than max_df fraction of movies.
    """

    def __init__(self, min_df: int = 1, max_df: float = 1.0):
        self.min_df  = min_df
        self.max_df  = max_df

        self._vectorizer: TfidfVectorizer | None = None
        self._tfidf_matrix: np.ndarray    | None = None   # (n_movies, n_genres)
        self._movie_ids:  list             = []
        self._movie_lookup: dict           = {}           # movieId → row index
        self._sim_cache:  dict             = {}           # LRU-free cache
        self._fitted:     bool             = False

    # ── Training ───────────────────────────────────────────────────────────────

    def fit(self, movies: pd.DataFrame) -> "ContentBasedFilter":
        """
        Vectorise movie genres with TF-IDF and compute item-item cosine similarity.

        Parameters
        ----------
        movies : pd.DataFrame  with columns: movieId, genres (pipe-separated str)
        """
        logger.info("ContentBasedFilter: building TF-IDF genre vectors…")

        movies = movies.copy().reset_index(drop=True)
        self._movie_ids   = list(movies["movieId"].values)
        self._movie_lookup = {mid: idx for idx, mid in enumerate(self._movie_ids)}

        # TF-IDF treats each pipe-separated genre as a "word".
        # We replace '|' with spaces so the default tokeniser works correctly.
        genre_docs = (
            movies["genres"]
            .fillna("")
            .str.replace(r"\(no genres listed\)", "", regex=True)
            .str.replace("|", " ", regex=False)
            .str.lower()
        )

        self._vectorizer  = TfidfVectorizer(
            min_df=self.min_df,
            max_df=self.max_df,
            token_pattern=r"[a-zA-Z\-]+",  # allow hyphenated genres like "sci-fi"
        )
        self._tfidf_matrix = self._vectorizer.fit_transform(genre_docs).toarray()
        # shape: (n_movies, n_genre_terms)

        self._fitted = True
        logger.info(
            f"ContentBasedFilter fitted: {len(self._movie_ids)} movies | "
            f"{self._tfidf_matrix.shape[1]} genre features"
        )
        return self

    # ── Item-item similarity ───────────────────────────────────────────────────

    def item_similarity(self, movie_id_a: int, movie_id_b: int) -> float:
        """Cosine similarity between two movies based on genre vectors."""
        self._check_fitted()
        idx_a = self._movie_lookup.get(movie_id_a)
        idx_b = self._movie_lookup.get(movie_id_b)
        if idx_a is None or idx_b is None:
            return 0.0
        return float(cosine_similarity(
            self._tfidf_matrix[idx_a:idx_a+1],
            self._tfidf_matrix[idx_b:idx_b+1]
        )[0, 0])

    def top_similar_items(
        self, movie_id: int, n: int = 10
    ) -> pd.DataFrame:
        """
        Return the n movies most similar to movie_id by genre.

        Returns
        -------
        pd.DataFrame: columns [movieId, similarity]
        """
        self._check_fitted()
        if movie_id not in self._movie_lookup:
            return pd.DataFrame(columns=["movieId", "similarity"])

        idx      = self._movie_lookup[movie_id]
        vec      = self._tfidf_matrix[idx:idx+1]                # (1, F)
        sims     = cosine_similarity(vec, self._tfidf_matrix)[0] # (n_movies,)
        sims[idx] = 0.0  # exclude self

        top_idx  = np.argsort(sims)[::-1][:n]
        return pd.DataFrame({
            "movieId":    [self._movie_ids[i] for i in top_idx],
            "similarity": [round(sims[i], 4)   for i in top_idx],
        })

    # ── Recommendation ─────────────────────────────────────────────────────────

    def recommend(
        self,
        user_id: int,
        user_ratings: pd.DataFrame,
        n: int = 10,
        already_rated: set | None = None,
        liked_threshold: float = 3.5,
    ) -> pd.DataFrame:
        """
        Recommend n unseen items for a user based on content similarity
        to their highly-rated movies.

        Algorithm
        ---------
        1. Build a "user profile vector" as the weighted average of TF-IDF
           vectors of liked movies (rating ≥ liked_threshold).
        2. Score all unseen movies by cosine similarity to this profile.
        3. Return top-n by score.

        Parameters
        ----------
        user_id        : target user id (used for logging only)
        user_ratings   : subset of ratings for this user
        n              : number of items to return
        already_rated  : movieIds to exclude
        liked_threshold: minimum rating to consider a movie "liked"
        """
        self._check_fitted()
        already_rated = already_rated or set()

        # Build profile from liked movies
        liked = user_ratings[user_ratings["rating"] >= liked_threshold]
        if liked.empty:
            # Fallback: use all rated movies
            liked = user_ratings

        profile_vector = self._build_user_profile(liked)
        if profile_vector is None:
            logger.warning(f"ContentBased: no known movies for user {user_id}")
            return pd.DataFrame(columns=["movieId", "content_score"])

        # Compute similarity of every movie to the user profile
        sims = cosine_similarity(
            profile_vector.reshape(1, -1),
            self._tfidf_matrix
        )[0]  # shape: (n_movies,)

        results = []
        for idx, sim in enumerate(sims):
            movie_id = self._movie_ids[idx]
            if movie_id in already_rated:
                continue
            results.append({"movieId": movie_id, "content_score": round(float(sim), 4)})

        df = (
            pd.DataFrame(results)
              .sort_values("content_score", ascending=False)
              .head(n)
              .reset_index(drop=True)
        )
        return df

    def score_item(self, user_ratings: pd.DataFrame, movie_id: int) -> float:
        """
        Return the content-based score for a single (user, movie) pair.
        Useful when the hybrid model needs a score for a specific candidate.
        """
        self._check_fitted()
        if movie_id not in self._movie_lookup:
            return 0.0

        profile = self._build_user_profile(user_ratings)
        if profile is None:
            return 0.0

        movie_idx = self._movie_lookup[movie_id]
        return float(cosine_similarity(
            profile.reshape(1, -1),
            self._tfidf_matrix[movie_idx:movie_idx+1]
        )[0, 0])

    # ── Explanations ───────────────────────────────────────────────────────────

    def explain(
        self,
        user_ratings: pd.DataFrame,
        movie_id: int,
        top_k: int = 3,
    ) -> dict:
        """
        Explain why movie_id was recommended.

        Returns the top-k rated movies by the user that are most similar
        to the recommended item (these are the "driving" items).
        """
        self._check_fitted()
        if movie_id not in self._movie_lookup:
            return {"error": "Movie not in content model"}

        target_idx = self._movie_lookup[movie_id]
        target_vec = self._tfidf_matrix[target_idx:target_idx+1]

        drivers = []
        for _, row in user_ratings.iterrows():
            mid = int(row["movieId"])
            if mid not in self._movie_lookup:
                continue
            src_idx = self._movie_lookup[mid]
            sim = float(cosine_similarity(
                target_vec,
                self._tfidf_matrix[src_idx:src_idx+1]
            )[0, 0])
            drivers.append({
                "movieId":   mid,
                "rating":    row["rating"],
                "similarity": round(sim, 4),
            })

        drivers.sort(key=lambda x: x["similarity"], reverse=True)

        # Retrieve genre vectors for explanation
        target_genres = self._get_genres_from_vector(target_idx)
        reason_parts  = []
        for d in drivers[:top_k]:
            src_genres = self._get_genres_from_vector(self._movie_lookup[d["movieId"]])
            overlap    = set(target_genres) & set(src_genres)
            reason_parts.append(
                f"movie {d['movieId']} (genres: {', '.join(src_genres)}, "
                f"sim={d['similarity']}, you rated {d['rating']}★)"
            )

        return {
            "movie_id":       movie_id,
            "movie_genres":   target_genres,
            "driving_items":  drivers[:top_k],
            "reason": (
                f"Recommended because it shares genres with: " +
                "; ".join(reason_parts)
            ) if reason_parts else "No clear driving items found.",
        }

    # ── Utilities ──────────────────────────────────────────────────────────────

    def _build_user_profile(
        self, user_ratings: pd.DataFrame
    ) -> np.ndarray | None:
        """
        Weighted average of TF-IDF vectors for known rated movies.
        Weights = rating values (higher-rated movies pull profile more).
        """
        vecs    = []
        weights = []
        for _, row in user_ratings.iterrows():
            mid = int(row["movieId"])
            if mid not in self._movie_lookup:
                continue
            idx = self._movie_lookup[mid]
            vecs.append(self._tfidf_matrix[idx])
            weights.append(row["rating"])

        if not vecs:
            return None

        vecs    = np.array(vecs)
        weights = np.array(weights)
        profile = np.average(vecs, axis=0, weights=weights)
        return profile

    def _get_genres_from_vector(self, movie_idx: int) -> list:
        """Return non-zero genre feature names for a movie."""
        vec        = self._tfidf_matrix[movie_idx]
        vocab      = self._vectorizer.get_feature_names_out()
        nonzero_i  = np.where(vec > 0)[0]
        return [vocab[i] for i in nonzero_i]

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("Call .fit() before using this model.")
