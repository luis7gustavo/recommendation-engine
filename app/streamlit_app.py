"""
app/streamlit_app.py
--------------------
Interactive Streamlit interface for the Hybrid Recommender System.

Run with:
    streamlit run app/streamlit_app.py

Features
--------
  • Enter a User ID → receive personalised movie recommendations
  • Adjust α, β, γ weight sliders in real time
  • View explanations for each recommendation
  • See cold-start fallback for new users
  • Browse item-to-item similarity
"""

import sys
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ── Path setup ─────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.utils.helpers import load_model, ColdStartHandler

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="🎬 Hybrid Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Load models (cached so they load only once)
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading models…")
def load_all_models():
    """Load pre-trained models from disk. Train them first with main.py."""
    try:
        cf_model     = load_model(str(ROOT / "models/saved/cf_model.pkl"))
        cb_model     = load_model(str(ROOT / "models/saved/cb_model.pkl"))
        svd_model    = load_model(str(ROOT / "models/saved/svd_model.pkl"))
        hybrid_model = load_model(str(ROOT / "models/saved/hybrid_model.pkl"))
        return cf_model, cb_model, svd_model, hybrid_model
    except FileNotFoundError:
        return None, None, None, None


@st.cache_data(show_spinner="Loading data…")
def load_data():
    """Load processed data."""
    try:
        ratings  = pd.read_csv(str(ROOT / "data/processed/ratings_clean.csv"))
        movies   = pd.read_csv(str(ROOT / "data/processed/movies_clean.csv"))
        train_df = pd.read_csv(str(ROOT / "data/processed/train.csv"))
        return ratings, movies, train_df
    except FileNotFoundError:
        return None, None, None


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

def render_sidebar():
    st.sidebar.image(
        "https://upload.wikimedia.org/wikipedia/commons/thumb/6/69/IMDB_Logo_2016.svg/320px-IMDB_Logo_2016.svg.png",
        width=120,
    )
    st.sidebar.title("⚙️ Configuration")

    st.sidebar.markdown("### 🔀 Hybrid Weights")
    st.sidebar.markdown(
        "Adjust how much each model contributes to the final score.\n"
        "Values are automatically normalised to sum to 1."
    )
    alpha = st.sidebar.slider("α — Collaborative Filtering", 0.0, 1.0, 0.4, 0.05)
    beta  = st.sidebar.slider("β — Content-Based",           0.0, 1.0, 0.2, 0.05)
    gamma = st.sidebar.slider("γ — SVD / Matrix Fact.",      0.0, 1.0, 0.4, 0.05)

    total = alpha + beta + gamma
    if total == 0:
        st.sidebar.error("At least one weight must be > 0")
        alpha, beta, gamma = 1.0 / 3, 1.0 / 3, 1.0 / 3
        total = 1.0

    st.sidebar.markdown(
        f"**Normalised:** α={alpha/total:.2f} | β={beta/total:.2f} | γ={gamma/total:.2f}"
    )

    n_recs  = st.sidebar.slider("# Recommendations", 5, 20, 10)
    show_exp = st.sidebar.checkbox("Show Explanations", value=True)

    return alpha, beta, gamma, n_recs, show_exp


# ─────────────────────────────────────────────────────────────────────────────
# Main tabs
# ─────────────────────────────────────────────────────────────────────────────

def tab_recommend(
    cf_model, cb_model, svd_model, hybrid_model,
    ratings, movies, train_df,
    alpha, beta, gamma, n_recs, show_exp,
):
    st.header("🎯 Personalised Recommendations")

    col1, col2 = st.columns([1, 2])
    with col1:
        user_id = st.number_input(
            "Enter User ID", min_value=1, max_value=999999, value=1, step=1
        )
        go_btn = st.button("🔍 Get Recommendations", use_container_width=True)

    if not go_btn:
        st.info("Enter a User ID and click **Get Recommendations**.")
        return

    # Check if user exists
    known_users = set(ratings["userId"].unique()) if ratings is not None else set()
    all_movie_ids = movies["movieId"].tolist() if movies is not None else []

    if user_id not in known_users:
        st.warning(
            f"User {user_id} has no history — showing **cold-start** recommendations."
        )
        cold = ColdStartHandler(ratings, movies)
        cold_recs = cold.recommend_new_user(n=n_recs)
        st.dataframe(cold_recs, use_container_width=True)
        return

    # Update hybrid weights
    hybrid_model.set_weights(alpha, beta, gamma)

    user_ratings  = train_df[train_df["userId"] == user_id]
    already_rated = set(ratings[ratings["userId"] == user_id]["movieId"].tolist())

    with st.spinner("Computing recommendations…"):
        recs = hybrid_model.recommend(
            user_id, user_ratings, all_movie_ids,
            n=n_recs, already_rated=already_rated,
        )

    if recs.empty:
        st.warning("No recommendations generated.")
        return

    recs = recs.merge(movies[["movieId", "title", "genres"]], on="movieId", how="left")

    st.success(f"Top {n_recs} recommendations for User {user_id}")

    # ── Score bar chart ─────────────────────────────────────────────────────
    fig = px.bar(
        recs[::-1],
        x="hybrid_score", y="title",
        orientation="h",
        color="hybrid_score",
        color_continuous_scale="Blues",
        labels={"hybrid_score": "Hybrid Score", "title": "Movie"},
        title="Recommendation Scores",
        height=max(300, n_recs * 35),
    )
    fig.update_layout(showlegend=False, yaxis_title="")
    st.plotly_chart(fig, use_container_width=True)

    # ── Table ────────────────────────────────────────────────────────────────
    display_cols = ["title", "genres", "hybrid_score", "cf_score", "content_score", "svd_score"]
    st.dataframe(
        recs[display_cols].rename(columns={
            "hybrid_score":  "Hybrid",
            "cf_score":      "CF",
            "content_score": "Content",
            "svd_score":     "SVD",
        }),
        use_container_width=True,
    )

    # ── Explanations ─────────────────────────────────────────────────────────
    if show_exp:
        st.subheader("📖 Why these movies?")
        for _, row in recs.head(3).iterrows():
            with st.expander(f"🎬 {row['title']}"):
                explanation = hybrid_model.explain(
                    user_id, int(row["movieId"]), user_ratings
                )
                st.markdown(f"**{explanation['reason']}**")
                comp = explanation["components"]
                cols = st.columns(3)
                cols[0].metric("CF Score",      f"{comp['collaborative']['raw_score']:.3f}",
                               f"weight: {comp['collaborative']['weight']:.2f}")
                cols[1].metric("Content Score", f"{comp['content_based']['raw_score']:.3f}",
                               f"weight: {comp['content_based']['weight']:.2f}")
                cols[2].metric("SVD Score",     f"{comp['svd']['raw_score']:.3f}",
                               f"weight: {comp['svd']['weight']:.2f}")


def tab_similarity(cb_model, movies):
    st.header("🔁 Movie Similarity Explorer")

    if movies is None or cb_model is None:
        st.warning("Data / model not loaded.")
        return

    col1, col2 = st.columns(2)
    with col1:
        query = st.text_input("Search movie title", value="Toy Story")
        matches = movies[movies["title"].str.contains(query, case=False, na=False)]
        if matches.empty:
            st.warning("No movies found.")
            return
        selected = st.selectbox(
            "Select movie",
            matches["title"].tolist(),
            index=0,
        )

    movie_row    = movies[movies["title"] == selected].iloc[0]
    movie_id     = int(movie_row["movieId"])
    similar      = cb_model.top_similar_items(movie_id, n=10)
    similar      = similar.merge(movies[["movieId", "title", "genres"]], on="movieId", how="left")

    with col2:
        st.metric("Genres", movie_row["genres"])

    fig = px.bar(
        similar[::-1],
        x="similarity", y="title",
        orientation="h",
        color="similarity",
        color_continuous_scale="Greens",
        labels={"similarity": "Cosine Similarity", "title": "Movie"},
        title=f"Movies Most Similar to: {selected}",
        height=360,
    )
    fig.update_layout(showlegend=False, yaxis_title="")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(similar[["title", "genres", "similarity"]], use_container_width=True)


def tab_stats(ratings, movies):
    st.header("📊 Dataset Statistics")
    if ratings is None:
        st.warning("Data not loaded.")
        return

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Ratings", f"{len(ratings):,}")
    col2.metric("Users",         f"{ratings['userId'].nunique():,}")
    col3.metric("Movies",        f"{ratings['movieId'].nunique():,}")
    col4.metric("Avg Rating",    f"{ratings['rating'].mean():.2f} ★")

    # Rating distribution
    count_by_rating = ratings["rating"].value_counts().sort_index().reset_index()
    count_by_rating.columns = ["rating", "count"]
    fig1 = px.bar(
        count_by_rating, x="rating", y="count",
        title="Rating Distribution",
        color="count", color_continuous_scale="Blues",
        labels={"rating": "Rating", "count": "Number of Ratings"},
    )
    st.plotly_chart(fig1, use_container_width=True)

    # Ratings per user distribution
    ratings_per_user = ratings.groupby("userId").size().reset_index(name="n_ratings")
    fig2 = px.histogram(
        ratings_per_user, x="n_ratings",
        nbins=50, title="Ratings per User Distribution",
        labels={"n_ratings": "Number of Ratings"},
        color_discrete_sequence=["#4C72B0"],
    )
    st.plotly_chart(fig2, use_container_width=True)

    # Top genres
    if movies is not None:
        genre_counts = (
            movies["genres"]
            .str.split("|")
            .explode()
            .str.strip()
            .value_counts()
            .head(15)
            .reset_index()
        )
        genre_counts.columns = ["genre", "count"]
        fig3 = px.bar(
            genre_counts, x="count", y="genre",
            orientation="h", title="Top Genres in Catalogue",
            color="count", color_continuous_scale="Purples",
        )
        fig3.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig3, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# App entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    st.title("🎬 Hybrid Movie Recommender System")
    st.markdown(
        "> Combining **Collaborative Filtering**, **Content-Based Filtering**, "
        "and **SVD Matrix Factorization** to deliver personalised recommendations."
    )

    alpha, beta, gamma, n_recs, show_exp = render_sidebar()

    cf_model, cb_model, svd_model, hybrid_model = load_all_models()
    ratings, movies, train_df = load_data()

    models_loaded = all(m is not None for m in [cf_model, cb_model, svd_model, hybrid_model])
    data_loaded   = all(d is not None for d in [ratings, movies, train_df])

    if not models_loaded or not data_loaded:
        st.error(
            "⚠️  Models or data not found.  "
            "Please run `python main.py` first to train the models."
        )
        st.code("python main.py --version 100k", language="bash")
        return

    tabs = st.tabs(["🎯 Recommendations", "🔁 Similarity", "📊 Statistics"])

    with tabs[0]:
        tab_recommend(
            cf_model, cb_model, svd_model, hybrid_model,
            ratings, movies, train_df,
            alpha, beta, gamma, n_recs, show_exp,
        )
    with tabs[1]:
        tab_similarity(cb_model, movies)
    with tabs[2]:
        tab_stats(ratings, movies)


if __name__ == "__main__":
    main()
