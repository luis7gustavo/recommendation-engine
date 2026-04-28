"""
helpers.py
----------
Shared utilities: logging setup, visualisations, cold-start handlers,
weight experiments, and joblib model persistence.
"""

import logging
import sys
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Any


# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────

def setup_logging(level: str = "INFO", log_file: str | None = None) -> None:
    """
    Configure root logger with a consistent format.
    Optionally write to a file in addition to stdout.
    """
    fmt     = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    # Force UTF-8 on Windows terminals that default to cp1252
    import io
    stdout_stream = (
        io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        if hasattr(sys.stdout, "buffer") else sys.stdout
    )
    handlers = [logging.StreamHandler(stdout_stream)]
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    logging.basicConfig(
        level   = getattr(logging, level.upper(), logging.INFO),
        format  = fmt,
        datefmt = datefmt,
        handlers = handlers,
        force   = True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Model persistence
# ─────────────────────────────────────────────────────────────────────────────

def save_model(model: Any, path: str) -> None:
    """Serialise a model to disk with joblib."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    logging.getLogger(__name__).info(f"Model saved → {path}")


def load_model(path: str) -> Any:
    """Deserialise a model from disk."""
    obj = joblib.load(path)
    logging.getLogger(__name__).info(f"Model loaded ← {path}")
    return obj


# ─────────────────────────────────────────────────────────────────────────────
# Timing decorator
# ─────────────────────────────────────────────────────────────────────────────

def timed(func):
    """Decorator that logs the wall-clock time of a function call."""
    logger = logging.getLogger(func.__module__)

    def wrapper(*args, **kwargs):
        t0     = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - t0
        logger.info(f"{func.__name__} completed in {elapsed:.2f}s")
        return result

    wrapper.__name__ = func.__name__
    return wrapper


# ─────────────────────────────────────────────────────────────────────────────
# Cold-start helpers
# ─────────────────────────────────────────────────────────────────────────────

class ColdStartHandler:
    """
    Strategies for users or items with no interaction history.

    Cold-start problem
    ------------------
    A new user has no ratings → collaborative and SVD models cannot
    personalise → fall back to popularity-based or demographic-based recs.

    A new item has no ratings → CF won't recommend it → content-based
    model can still score it by genre similarity.
    """

    def __init__(self, ratings: pd.DataFrame, movies: pd.DataFrame):
        self._ratings = ratings
        self._movies  = movies
        self._popularity: pd.DataFrame | None = None
        self._genre_popularity: dict = {}
        self._precompute()

    def _precompute(self) -> None:
        """Pre-compute popularity rankings (most-rated & highest-rated)."""
        stats = self._ratings.groupby("movieId").agg(
            n_ratings=("rating", "count"),
            avg_rating=("rating", "mean"),
        ).reset_index()

        # Bayesian average (prevents a single 5★ rating from topping charts)
        C   = stats["n_ratings"].mean()   # mean count
        m   = stats["avg_rating"].mean()  # global mean
        stats["bayesian_avg"] = (
            (C * m + stats["n_ratings"] * stats["avg_rating"]) /
            (C + stats["n_ratings"])
        )

        self._popularity = (
            stats.merge(self._movies[["movieId", "title", "genres"]], on="movieId")
                 .sort_values("bayesian_avg", ascending=False)
                 .reset_index(drop=True)
        )

        # Pre-compute popularity per genre for new-user cold start
        for _, row in self._movies.iterrows():
            for genre in str(row["genres"]).split("|"):
                genre = genre.strip()
                if not genre or genre == "(no genres listed)":
                    continue
                if genre not in self._genre_popularity:
                    self._genre_popularity[genre] = []
                self._genre_popularity[genre].append(row["movieId"])

    def recommend_new_user(
        self,
        n: int = 10,
        preferred_genres: list | None = None,
    ) -> pd.DataFrame:
        """
        Recommend to a brand-new user with no history.

        If preferred_genres is supplied (e.g., from an onboarding survey),
        filter popularity list to those genres.  Otherwise return globally
        popular movies.
        """
        pop = self._popularity.copy()

        if preferred_genres:
            genre_movie_ids = set()
            for g in preferred_genres:
                genre_movie_ids |= set(self._genre_popularity.get(g, []))
            pop = pop[pop["movieId"].isin(genre_movie_ids)]

        return pop.head(n)[["movieId", "title", "genres", "bayesian_avg"]].reset_index(drop=True)

    def recommend_for_new_item(
        self,
        new_movie_genres: str,
        content_model,
        n: int = 10,
    ) -> pd.DataFrame:
        """
        Handle a new item by finding existing similar items via content model.
        (The new item itself can't be recommended via CF because it has no ratings.)
        """
        # Temporarily build a fake movie entry and query content model
        fake_id = -1
        fake_row = pd.DataFrame([{
            "movieId": fake_id,
            "genres": new_movie_genres,
            "title": "NEW ITEM"
        }])
        # Refit content model with new item appended (or use genre query directly)
        # For simplicity: find most similar known item and proxy recommend
        genre_terms = new_movie_genres.replace("|", " ").lower()

        # Build a vector from the new genres and find most similar catalogue items
        if content_model._fitted:
            try:
                vec = content_model._vectorizer.transform([genre_terms]).toarray()[0]
                from sklearn.metrics.pairwise import cosine_similarity
                sims = cosine_similarity(
                    vec.reshape(1, -1), content_model._tfidf_matrix
                )[0]
                top_idx  = np.argsort(sims)[::-1][:n]
                movie_ids = [content_model._movie_ids[i] for i in top_idx]
                sims_top  = [round(sims[i], 4) for i in top_idx]
                return pd.DataFrame({
                    "movieId":    movie_ids,
                    "similarity": sims_top,
                })
            except Exception:
                pass

        return self._popularity.head(n)[["movieId", "title"]].reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# Visualisations
# ─────────────────────────────────────────────────────────────────────────────

def plot_rating_distribution(
    ratings: pd.DataFrame,
    save_path: str | None = None,
) -> None:
    """Histogram of rating values."""
    fig, ax = plt.subplots(figsize=(8, 5))
    counts  = ratings["rating"].value_counts().sort_index()
    ax.bar(counts.index, counts.values, color="#4C72B0", edgecolor="white", width=0.4)
    ax.set_xlabel("Rating", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title("Distribution of Ratings", fontsize=14, fontweight="bold")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_user_item_heatmap(
    user_item_matrix: pd.DataFrame,
    n_users: int = 50,
    n_items: int = 80,
    save_path: str | None = None,
) -> None:
    """Heatmap of a subset of the user-item matrix (shows sparsity)."""
    subset = user_item_matrix.iloc[:n_users, :n_items]
    fig, ax = plt.subplots(figsize=(14, 8))
    sns.heatmap(
        subset,
        cmap="YlOrRd",
        linewidths=0,
        ax=ax,
        xticklabels=False,
        yticklabels=False,
        cbar_kws={"label": "Rating"},
    )
    ax.set_title(
        f"User-Item Matrix Heatmap (first {n_users} users × {n_items} items)\n"
        f"White = not rated",
        fontsize=13, fontweight="bold"
    )
    ax.set_xlabel("Movies", fontsize=11)
    ax.set_ylabel("Users",  fontsize=11)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_item_similarity(
    similarity_df: pd.DataFrame,
    movie_title: str = "Target Movie",
    save_path: str | None = None,
) -> None:
    """
    Horizontal bar chart of top-N most similar movies to a query movie.

    Parameters
    ----------
    similarity_df : pd.DataFrame with columns [movieId | title, similarity]
    """
    label_col = "title" if "title" in similarity_df.columns else "movieId"
    fig, ax   = plt.subplots(figsize=(9, 5))
    colors    = plt.cm.Blues(np.linspace(0.4, 0.9, len(similarity_df)))[::-1]
    ax.barh(
        similarity_df[label_col].astype(str),
        similarity_df["similarity"],
        color=colors,
        edgecolor="white",
    )
    ax.set_xlabel("Cosine Similarity", fontsize=11)
    ax.set_title(f"Items Most Similar to: {movie_title}", fontsize=13, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    for bar, val in zip(ax.patches, similarity_df["similarity"]):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=9)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_embedding_space(
    item_factors: np.ndarray,
    movie_ids:    list,
    movies:       pd.DataFrame,
    n_items:      int = 200,
    save_path:    str | None = None,
) -> None:
    """
    2-D PCA projection of SVD item embeddings.
    Points are colour-coded by the most common genre.
    """
    from sklearn.decomposition import PCA

    if item_factors.shape[0] > n_items:
        idx          = np.random.choice(len(movie_ids), n_items, replace=False)
        item_factors = item_factors[idx]
        movie_ids    = [movie_ids[i] for i in idx]

    pca      = PCA(n_components=2, random_state=42)
    coords   = pca.fit_transform(item_factors)

    # Map each movie to its first genre for colour
    genre_map = dict(zip(movies["movieId"], movies["genres"]))
    genres    = [
        str(genre_map.get(mid, "")).split("|")[0].strip() or "Unknown"
        for mid in movie_ids
    ]
    unique_genres = list(set(genres))
    cmap          = plt.cm.tab20
    colour_idx    = {g: i / len(unique_genres) for i, g in enumerate(unique_genres)}

    fig, ax = plt.subplots(figsize=(11, 8))
    for genre in unique_genres:
        mask = [g == genre for g in genres]
        ax.scatter(
            coords[mask, 0], coords[mask, 1],
            c=[cmap(colour_idx[genre])],
            label=genre, alpha=0.6, s=20,
        )

    ax.set_title(
        f"SVD Item Embedding Space — PCA 2D Projection (n={n_items})",
        fontsize=13, fontweight="bold"
    )
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)", fontsize=10)
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)", fontsize=10)
    ax.legend(
        fontsize=7, markerscale=2,
        bbox_to_anchor=(1.01, 1), loc="upper left",
        ncol=1, framealpha=0.7,
    )
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_model_comparison(
    comparison_df: pd.DataFrame,
    metric: str = "NDCG@10",
    save_path: str | None = None,
) -> None:
    """Bar chart comparing models on a chosen metric."""
    if metric not in comparison_df.columns:
        print(f"Metric '{metric}' not found. Available: {list(comparison_df.columns)}")
        return

    df   = comparison_df[[metric]].dropna().sort_values(metric, ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(df.index, df[metric], color="#2196F3", edgecolor="white")
    ax.set_title(f"Model Comparison — {metric}", fontsize=13, fontweight="bold")
    ax.set_ylabel(metric, fontsize=11)
    ax.set_xlabel("Model",  fontsize=11)
    ax.set_ylim(0, min(1.15, df[metric].max() * 1.3))
    for bar, val in zip(bars, df[metric]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{val:.4f}",
            ha="center", va="bottom", fontsize=9,
        )
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_weight_experiment(
    results: list[dict],
    save_path: str | None = None,
) -> None:
    """
    Line chart of hybrid performance as α, β, γ weights vary.

    Parameters
    ----------
    results : list of dicts, each with keys:
              alpha, beta, gamma, and one metric key (e.g. NDCG@10)
    """
    df = pd.DataFrame(results)
    metric_cols = [c for c in df.columns if c not in ["alpha", "beta", "gamma"]]
    if not metric_cols:
        return

    metric = metric_cols[0]
    fig, ax = plt.subplots(figsize=(10, 5))
    df["config"] = df.apply(
        lambda r: f"α={r['alpha']:.1f}\nβ={r['beta']:.1f}\nγ={r['gamma']:.1f}", axis=1
    )
    ax.bar(df["config"], df[metric], color="#4CAF50", edgecolor="white")
    ax.set_title(f"Hybrid Weight Experiment — {metric}", fontsize=13, fontweight="bold")
    ax.set_ylabel(metric, fontsize=11)
    ax.set_xlabel("Weight Configuration (α=CF, β=Content, γ=SVD)", fontsize=10)
    plt.xticks(fontsize=7, rotation=0)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
