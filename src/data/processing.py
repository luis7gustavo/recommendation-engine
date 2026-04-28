"""
processing.py
-------------
All data transformation steps:
  - Deduplication & null handling
  - ID encoding (userId / movieId → compact integer indices)
  - User-item matrix construction
  - Train / test split (leave-one-out or random)
  - Persistence of processed artefacts
"""

import logging
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.sparse import csr_matrix
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


class DataProcessor:
    """
    Transforms validated raw DataFrames into model-ready structures.

    Attributes (after calling .process())
    ───────────────────────────────────────
    ratings_clean  : pd.DataFrame   – deduplicated & complete ratings
    movies_clean   : pd.DataFrame   – movies with split genre lists
    user_item_matrix : pd.DataFrame – dense pivot (rows=users, cols=items)
    user_item_sparse : csr_matrix   – sparse version for memory efficiency
    train / test   : pd.DataFrame   – split subsets
    user_encoder   : dict           – userId  → matrix row index
    item_encoder   : dict           – movieId → matrix col index
    user_decoder   : dict           – row index → userId
    item_decoder   : dict           – col index → movieId
    """

    def __init__(self, processed_dir: str = "data/processed"):
        self.processed_dir = Path(processed_dir)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

        # Populated by process()
        self.ratings_clean:    pd.DataFrame | None = None
        self.movies_clean:     pd.DataFrame | None = None
        self.user_item_matrix: pd.DataFrame | None = None
        self.user_item_sparse: csr_matrix   | None = None
        self.train:            pd.DataFrame | None = None
        self.test:             pd.DataFrame | None = None
        self.user_encoder:     dict = {}
        self.item_encoder:     dict = {}
        self.user_decoder:     dict = {}
        self.item_decoder:     dict = {}

    # ── Public API ─────────────────────────────────────────────────────────────

    def process(
        self,
        ratings: pd.DataFrame,
        movies: pd.DataFrame,
        test_size: float = 0.2,
        min_ratings_per_user: int = 5,
        random_state: int = 42,
    ) -> "DataProcessor":
        """
        Full processing pipeline.  Returns self for method chaining.

        Parameters
        ----------
        ratings              : raw ratings DataFrame
        movies               : raw movies DataFrame
        test_size            : fraction of ratings to hold out
        min_ratings_per_user : filter out sparse users (cold-start handling)
        random_state         : reproducibility seed
        """
        logger.info("Starting data processing pipeline…")

        self.ratings_clean = self._clean_ratings(ratings, min_ratings_per_user)
        self.movies_clean  = self._clean_movies(movies)

        # Align movies to only those present in cleaned ratings
        valid_movie_ids        = set(self.ratings_clean["movieId"].unique())
        self.movies_clean      = self.movies_clean[
            self.movies_clean["movieId"].isin(valid_movie_ids)
        ].reset_index(drop=True)

        self._build_encoders()
        self._build_user_item_matrix()
        self.train, self.test  = self._split(test_size, random_state)
        self._save_processed()

        logger.info(
            f"Processing complete: {len(self.ratings_clean):,} ratings | "
            f"{len(self.user_encoder):,} users | {len(self.item_encoder):,} items"
        )
        return self

    # ── Cleaning ───────────────────────────────────────────────────────────────

    @staticmethod
    def _clean_ratings(
        df: pd.DataFrame, min_ratings_per_user: int
    ) -> pd.DataFrame:
        """
        1. Drop nulls in critical columns.
        2. Remove duplicate (userId, movieId) – keep highest rating.
        3. Filter users with fewer than min_ratings_per_user interactions.
        """
        df = df.dropna(subset=["userId", "movieId", "rating"]).copy()
        df["userId"]  = df["userId"].astype(int)
        df["movieId"] = df["movieId"].astype(int)
        df["rating"]  = df["rating"].astype(float)

        # Keep highest rating when a user rated the same movie more than once
        df = (
            df.sort_values("rating", ascending=False)
              .drop_duplicates(subset=["userId", "movieId"])
        )

        # Remove users who rated too few movies (they degrade CF quality)
        user_counts = df.groupby("userId")["movieId"].count()
        active_users = user_counts[user_counts >= min_ratings_per_user].index
        n_removed = df["userId"].nunique() - len(active_users)
        if n_removed > 0:
            logger.info(f"Removed {n_removed} users with < {min_ratings_per_user} ratings")
        df = df[df["userId"].isin(active_users)]

        return df.reset_index(drop=True)

    @staticmethod
    def _clean_movies(df: pd.DataFrame) -> pd.DataFrame:
        """
        1. Drop rows missing title or genres.
        2. Normalise '(no genres listed)' → empty string.
        3. Add 'genre_list' column (Python list).
        """
        df = df.dropna(subset=["movieId", "title"]).copy()
        df["genres"] = df["genres"].fillna("").str.replace(
            r"\(no genres listed\)", "", regex=True
        ).str.strip()

        df["genre_list"] = df["genres"].apply(
            lambda g: [x.strip() for x in g.split("|") if x.strip()]
        )
        return df.reset_index(drop=True)

    # ── Encoding ───────────────────────────────────────────────────────────────

    def _build_encoders(self) -> None:
        """
        Build compact 0-based integer indices for users and items.
        This is required for matrix construction and embedding lookup.
        """
        users  = sorted(self.ratings_clean["userId"].unique())
        items  = sorted(self.ratings_clean["movieId"].unique())

        self.user_encoder = {u: i for i, u in enumerate(users)}
        self.item_encoder = {m: i for i, m in enumerate(items)}
        self.user_decoder = {i: u for u, i in self.user_encoder.items()}
        self.item_decoder = {i: m for m, i in self.item_encoder.items()}

    # ── User-item matrix ───────────────────────────────────────────────────────

    def _build_user_item_matrix(self) -> None:
        """
        Create both a dense pandas pivot (handy for exploratory analysis)
        and a scipy CSR sparse matrix (efficient for CF computation).

        Missing entries are filled with 0 (meaning 'not rated').
        """
        df = self.ratings_clean.copy()
        df["user_idx"] = df["userId"].map(self.user_encoder)
        df["item_idx"] = df["movieId"].map(self.item_encoder)

        n_users = len(self.user_encoder)
        n_items = len(self.item_encoder)

        # Sparse matrix
        self.user_item_sparse = csr_matrix(
            (df["rating"].values, (df["user_idx"].values, df["item_idx"].values)),
            shape=(n_users, n_items)
        )

        # Dense pivot (only practical for 100k; skip for 1M to save RAM)
        if n_users * n_items < 50_000_000:
            self.user_item_matrix = df.pivot_table(
                index="userId", columns="movieId",
                values="rating", fill_value=0
            )
        else:
            logger.warning(
                "Matrix too large for dense representation — skipping pivot table."
            )
            self.user_item_matrix = None

    # ── Train / test split ─────────────────────────────────────────────────────

    def _split(
        self, test_size: float, random_state: int
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Stratified split: each user contributes proportionally to both sets.
        This preserves per-user evaluation integrity.
        """
        train_list, test_list = [], []

        for _, group in self.ratings_clean.groupby("userId"):
            if len(group) < 2:
                train_list.append(group)
                continue
            tr, te = train_test_split(
                group, test_size=test_size, random_state=random_state
            )
            train_list.append(tr)
            test_list.append(te)

        train = pd.concat(train_list).reset_index(drop=True)
        test  = pd.concat(test_list).reset_index(drop=True)

        logger.info(f"Split: {len(train):,} train | {len(test):,} test")
        return train, test

    # ── Persistence ────────────────────────────────────────────────────────────

    def _save_processed(self) -> None:
        """Save processed artefacts to disk for reproducibility."""
        self.ratings_clean.to_csv(self.processed_dir / "ratings_clean.csv",  index=False)
        self.movies_clean.to_csv( self.processed_dir / "movies_clean.csv",   index=False)
        self.train.to_csv(        self.processed_dir / "train.csv",           index=False)
        self.test.to_csv(         self.processed_dir / "test.csv",            index=False)
        logger.info(f"Processed data saved to {self.processed_dir}")

    # ── Utilities ──────────────────────────────────────────────────────────────

    def get_user_rated_items(self, user_id: int) -> set:
        """Return the set of movieIds already rated by a user."""
        return set(
            self.ratings_clean.loc[
                self.ratings_clean["userId"] == user_id, "movieId"
            ].tolist()
        )

    def get_movie_title(self, movie_id: int) -> str:
        """Convenience: look up a movie title by movieId."""
        row = self.movies_clean[self.movies_clean["movieId"] == movie_id]
        if row.empty:
            return f"Unknown ({movie_id})"
        return row.iloc[0]["title"]
