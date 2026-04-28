"""
notebooks/01_exploration.py
---------------------------
Exploratory Data Analysis script.
Run with:  python notebooks/01_exploration.py
Or convert to Jupyter: jupytext --to notebook notebooks/01_exploration.py
"""

# %% [markdown]
# # 🎬 Hybrid Recommender — Exploratory Data Analysis
# This notebook walks through the data and model outputs step by step.

# %%
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.data.ingestion  import DataIngestion
from src.data.validation import DataValidator
from src.data.processing import DataProcessor

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.dpi"] = 120

# %% [markdown]
# ## 1. Load Data

# %%
ingestion        = DataIngestion(data_dir="../data/raw", version="100k")
ratings, movies  = ingestion.load()

print(f"Ratings shape : {ratings.shape}")
print(f"Movies shape  : {movies.shape}")
ratings.head()

# %% [markdown]
# ## 2. Validation

# %%
validator = DataValidator()
validator.validate(ratings, movies)
print(validator.report)

# %% [markdown]
# ## 3. Rating Distribution

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Histogram
ratings["rating"].value_counts().sort_index().plot(
    kind="bar", ax=axes[0], color="#4C72B0", edgecolor="white", rot=0
)
axes[0].set_title("Rating Distribution", fontweight="bold")
axes[0].set_xlabel("Rating")
axes[0].set_ylabel("Count")

# Ratings per user
ratings_per_user = ratings.groupby("userId").size()
axes[1].hist(ratings_per_user, bins=50, color="#DD8452", edgecolor="white")
axes[1].set_title("Ratings per User", fontweight="bold")
axes[1].set_xlabel("Number of Ratings")
axes[1].set_ylabel("Number of Users")
plt.tight_layout()
plt.savefig("../outputs/figures/eda_overview.png", bbox_inches="tight")
plt.show()

print(f"Avg ratings per user : {ratings_per_user.mean():.1f}")
print(f"Median               : {ratings_per_user.median():.0f}")
print(f"Max                  : {ratings_per_user.max()}")

# %% [markdown]
# ## 4. Genre Analysis

# %%
genre_series = (
    movies["genres"]
    .str.split("|")
    .explode()
    .str.strip()
    .replace("(no genres listed)", pd.NA)
    .dropna()
)

genre_counts = genre_series.value_counts()

plt.figure(figsize=(10, 6))
genre_counts.head(20).sort_values().plot(
    kind="barh", color="#76b900", edgecolor="white"
)
plt.title("Top 20 Movie Genres", fontweight="bold", fontsize=13)
plt.xlabel("Number of Movies")
plt.tight_layout()
plt.savefig("../outputs/figures/genre_distribution.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 5. Process Data & Build User-Item Matrix

# %%
processor = DataProcessor(processed_dir="../data/processed")
processor.process(ratings, movies)

print(f"Train size : {len(processor.train):,}")
print(f"Test size  : {len(processor.test):,}")
print(f"Users      : {len(processor.user_encoder):,}")
print(f"Items      : {len(processor.item_encoder):,}")

# %%
if processor.user_item_matrix is not None:
    mat = processor.user_item_matrix.values
    sparsity = 100 * (mat == 0).sum() / mat.size
    print(f"\nMatrix shape    : {mat.shape}")
    print(f"Sparsity        : {sparsity:.1f}%")
    print(f"Non-zero entries: {(mat != 0).sum():,}")

    # Heatmap of subset
    fig, ax = plt.subplots(figsize=(14, 7))
    subset = processor.user_item_matrix.iloc[:40, :60].replace(0, np.nan)
    sns.heatmap(
        subset, cmap="YlOrRd", ax=ax,
        xticklabels=False, yticklabels=False,
        cbar_kws={"label": "Rating"},
        linewidths=0,
    )
    ax.set_title(
        "User-Item Matrix Subset (40 users × 60 movies)\nWhite = not rated",
        fontweight="bold"
    )
    ax.set_xlabel("Movies")
    ax.set_ylabel("Users")
    plt.tight_layout()
    plt.savefig("../outputs/figures/user_item_heatmap.png", bbox_inches="tight")
    plt.show()

# %% [markdown]
# ## 6. Content-Based: TF-IDF Genre Vectors

# %%
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

genre_docs = (
    processor.movies_clean["genres"]
    .fillna("")
    .str.replace("|", " ", regex=False)
    .str.lower()
)

tfidf    = TfidfVectorizer(token_pattern=r"[a-zA-Z\-]+")
tfidf_mat = tfidf.fit_transform(genre_docs).toarray()

print(f"TF-IDF matrix shape: {tfidf_mat.shape}")
print(f"Feature names: {tfidf.get_feature_names_out()[:10]}")

# %%
# Sample: similarity between first 5 movies
sample_movies   = processor.movies_clean.head(5)
sample_tfidf    = tfidf_mat[:5]
sim_matrix      = cosine_similarity(sample_tfidf)
sim_df          = pd.DataFrame(
    sim_matrix,
    index=sample_movies["title"],
    columns=sample_movies["title"]
)

plt.figure(figsize=(8, 6))
sns.heatmap(
    sim_df, annot=True, fmt=".2f", cmap="Blues",
    linewidths=0.5, vmin=0, vmax=1,
)
plt.title("Genre-Based Item Similarity (sample)", fontweight="bold")
plt.tight_layout()
plt.savefig("../outputs/figures/item_similarity_sample.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 7. SVD Embedding Visualisation

# %%
from sklearn.decomposition import PCA
from src.models.matrix_factorization import SVDRecommender

svd = SVDRecommender(n_factors=50, n_epochs=10)
svd.fit(processor.train)

item_factors, movie_ids = svd.get_all_item_embeddings()
print(f"Item factors shape: {item_factors.shape}")

# %%
pca    = PCA(n_components=2, random_state=42)
coords = pca.fit_transform(item_factors[:300])

# Map genres for colour coding
movie_genre_map = dict(zip(
    processor.movies_clean["movieId"],
    processor.movies_clean["genres"].str.split("|").apply(
        lambda g: g[0].strip() if g else "Unknown"
    )
))

subset_ids   = movie_ids[:300]
genres_plot  = [str(movie_genre_map.get(mid, "Unknown")) for mid in subset_ids]

plt.figure(figsize=(12, 8))
unique_genres = list(set(genres_plot))
cmap          = plt.cm.tab20
for i, g in enumerate(unique_genres):
    mask = [genre == g for genre in genres_plot]
    plt.scatter(
        coords[mask, 0], coords[mask, 1],
        c=[cmap(i / len(unique_genres))],
        label=g, alpha=0.65, s=18,
    )
plt.title("SVD Item Embeddings — PCA Projection (first 300 movies)", fontweight="bold")
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
plt.legend(fontsize=7, bbox_to_anchor=(1.01, 1), loc="upper left", ncol=1)
plt.tight_layout()
plt.savefig("../outputs/figures/svd_embeddings_pca.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 8. Full Model Evaluation Comparison

# %%
from src.models.collaborative  import UserBasedCF
from src.models.content_based  import ContentBasedFilter
from src.models.hybrid         import HybridRecommender
from src.evaluation.metrics    import RecommenderEvaluator

# Train all models
cf_model = UserBasedCF(n_neighbors=30)
cf_model.fit(processor.user_item_matrix or
    processor.train.pivot_table(index="userId", columns="movieId", values="rating", fill_value=0)
)

cb_model = ContentBasedFilter()
cb_model.fit(processor.movies_clean)

svd_model = SVDRecommender(n_factors=50, n_epochs=20)
svd_model.fit(processor.train)

hybrid = HybridRecommender(alpha=0.4, beta=0.2, gamma=0.4)
hybrid.fit(cf_model, cb_model, svd_model)

# %%
all_movie_ids = processor.movies_clean["movieId"].tolist()
evaluator     = RecommenderEvaluator(
    processor.test, processor.train, k=10, n_users_sample=150
)

models_to_eval = [
    {
        "name":         "Collaborative CF",
        "predict_fn":   cf_model.predict,
        "recommend_fn": lambda uid, ar: cf_model.recommend(uid, n=20, already_rated=ar)["movieId"].tolist(),
    },
    {
        "name":         "Content-Based",
        "recommend_fn": lambda uid, ar: cb_model.recommend(
            uid, processor.train[processor.train["userId"]==uid], n=20, already_rated=ar
        )["movieId"].tolist(),
    },
    {
        "name":         "SVD",
        "predict_fn":   svd_model.predict,
        "recommend_fn": lambda uid, ar: svd_model.recommend(uid, all_movie_ids, n=20, already_rated=ar)["movieId"].tolist(),
    },
    {
        "name":         "Hybrid",
        "recommend_fn": lambda uid, ar: hybrid.recommend(
            uid, processor.train[processor.train["userId"]==uid],
            all_movie_ids, n=20, already_rated=ar
        )["movieId"].tolist(),
    },
]

comparison = evaluator.compare_models(models_to_eval)
print("\n=== Model Comparison ===")
print(comparison.to_string())

# %%
# Visualise
from src.utils.helpers import plot_model_comparison
plot_model_comparison(
    comparison, metric="NDCG@10",
    save_path="../outputs/figures/final_comparison.png"
)
