"""
validation.py
-------------
Schema and quality checks for raw ingested data.
Raises informative errors early in the pipeline rather than letting
bad data corrupt model training silently.
"""

import logging
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

# ─── Expected constants ────────────────────────────────────────────────────────
RATING_MIN  = 0.5
RATING_MAX  = 5.0
MIN_RATINGS = 1_000  # sanity floor — something is wrong if fewer


class DataValidator:
    """
    Validates ratings and movies DataFrames before processing.

    Usage
    -----
    validator = DataValidator()
    validator.validate(ratings, movies)   # raises on critical failures
    report    = validator.report          # dict with stats
    """

    def __init__(self):
        self.report: dict = {}

    # ── Public API ─────────────────────────────────────────────────────────────

    def validate(
        self,
        ratings: pd.DataFrame,
        movies: pd.DataFrame,
        raise_on_error: bool = True,
    ) -> bool:
        """
        Run all checks.  Returns True if everything passes.
        Raises ValueError on critical issues when raise_on_error=True.
        """
        errors   = []
        warnings = []

        # ── Schema checks ──────────────────────────────────────────────────────
        errors   += self._check_schema(ratings, ["userId", "movieId", "rating", "timestamp"], "ratings")
        errors   += self._check_schema(movies,  ["movieId", "title",  "genres"],              "movies")

        # ── Missing values ─────────────────────────────────────────────────────
        warnings += self._check_nulls(ratings, "ratings")
        warnings += self._check_nulls(movies,  "movies")

        # ── Rating range ───────────────────────────────────────────────────────
        errors   += self._check_rating_range(ratings)

        # ── Duplicates ─────────────────────────────────────────────────────────
        warnings += self._check_duplicates(ratings)

        # ── Referential integrity ──────────────────────────────────────────────
        warnings += self._check_referential_integrity(ratings, movies)

        # ── Minimum size ───────────────────────────────────────────────────────
        errors   += self._check_minimum_size(ratings)

        # ── Collect stats ──────────────────────────────────────────────────────
        self.report = self._build_report(ratings, movies, errors, warnings)
        self._log_report()

        if errors and raise_on_error:
            raise ValueError(
                f"Validation failed with {len(errors)} error(s):\n" +
                "\n".join(f"  ✗ {e}" for e in errors)
            )

        return len(errors) == 0

    # ── Individual checks ──────────────────────────────────────────────────────

    @staticmethod
    def _check_schema(df: pd.DataFrame, required_cols: list, name: str) -> list:
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            return [f"[{name}] Missing columns: {missing}"]
        return []

    @staticmethod
    def _check_nulls(df: pd.DataFrame, name: str) -> list:
        null_counts = df.isnull().sum()
        issues = []
        for col, count in null_counts.items():
            if count > 0:
                pct = 100 * count / len(df)
                issues.append(f"[{name}] Column '{col}' has {count} nulls ({pct:.1f}%)")
        return issues

    @staticmethod
    def _check_rating_range(ratings: pd.DataFrame) -> list:
        out_of_range = ratings[
            (ratings["rating"] < RATING_MIN) | (ratings["rating"] > RATING_MAX)
        ]
        if len(out_of_range) > 0:
            return [
                f"[ratings] {len(out_of_range)} ratings outside "
                f"[{RATING_MIN}, {RATING_MAX}]: "
                f"min={ratings['rating'].min()}, max={ratings['rating'].max()}"
            ]
        return []

    @staticmethod
    def _check_duplicates(ratings: pd.DataFrame) -> list:
        dups = ratings.duplicated(subset=["userId", "movieId"]).sum()
        if dups > 0:
            return [f"[ratings] {dups} duplicate (userId, movieId) pairs found"]
        return []

    @staticmethod
    def _check_referential_integrity(
        ratings: pd.DataFrame, movies: pd.DataFrame
    ) -> list:
        movie_ids_in_ratings = set(ratings["movieId"].unique())
        movie_ids_in_catalog = set(movies["movieId"].unique())
        orphaned = movie_ids_in_ratings - movie_ids_in_catalog
        if orphaned:
            return [
                f"[integrity] {len(orphaned)} movieIds in ratings have no "
                f"entry in movies catalog"
            ]
        return []

    @staticmethod
    def _check_minimum_size(ratings: pd.DataFrame) -> list:
        if len(ratings) < MIN_RATINGS:
            return [f"[ratings] Only {len(ratings)} rows — expected at least {MIN_RATINGS}"]
        return []

    # ── Report builder ─────────────────────────────────────────────────────────

    @staticmethod
    def _build_report(
        ratings: pd.DataFrame,
        movies: pd.DataFrame,
        errors: list,
        warnings: list,
    ) -> dict:
        return {
            "n_ratings":         len(ratings),
            "n_users":           ratings["userId"].nunique(),
            "n_movies_rated":    ratings["movieId"].nunique(),
            "n_movies_catalog":  len(movies),
            "rating_mean":       round(ratings["rating"].mean(), 3),
            "rating_std":        round(ratings["rating"].std(),  3),
            "rating_min":        ratings["rating"].min(),
            "rating_max":        ratings["rating"].max(),
            "sparsity_pct":      round(
                100 * (1 - len(ratings) /
                (ratings["userId"].nunique() * ratings["movieId"].nunique())), 2
            ),
            "errors":            errors,
            "warnings":          warnings,
        }

    def _log_report(self) -> None:
        r = self.report
        logger.info("─── Validation Report ───────────────────────────────")
        logger.info(f"  Ratings : {r['n_ratings']:,}")
        logger.info(f"  Users   : {r['n_users']:,}")
        logger.info(f"  Movies  : {r['n_movies_rated']:,} rated / {r['n_movies_catalog']:,} in catalog")
        logger.info(f"  Ratings : μ={r['rating_mean']} σ={r['rating_std']} range=[{r['rating_min']},{r['rating_max']}]")
        logger.info(f"  Matrix sparsity: {r['sparsity_pct']}%")
        for w in r["warnings"]:
            logger.warning(f"  ⚠  {w}")
        for e in r["errors"]:
            logger.error(f"  ✗  {e}")
        status = "PASSED" if not r["errors"] else "FAILED"
        logger.info(f"─── Validation {status} ──────────────────────────────")
