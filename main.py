"""
main.py
-------
End-to-end pipeline for the Hybrid Recommender System.

Run with:
    python main.py                        # default settings
    python main.py --version 100k --k 10
    python main.py --user 42              # recommend for user 42
    python main.py --experiment           # run weight experiment
"""

import argparse
import logging
from pathlib import Path

from src.utils.helpers       import setup_logging, save_model, timed
from src.data.ingestion      import DataIngestion
from src.data.validation     import DataValidator
from src.data.processing     import DataProcessor
from src.models.collaborative       import UserBasedCF
from src.models.content_based       import ContentBasedFilter
from src.models.matrix_factorization import SVDRecommender
from src.models.hybrid               import HybridRecommender
from src.evaluation.metrics          import RecommenderEvaluator
from src.utils.helpers import (
    ColdStartHandler,
    plot_rating_distribution,
    plot_user_item_heatmap,
    plot_item_similarity,
    plot_embedding_space,
    plot_model_comparison,
    plot_weight_experiment,
)

logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Pipeline steps
# -----------------------------------------------------------------------------

@timed
def step_ingest(version: str) -> tuple:
    logger.info("--- Step 1 / 6 : Data Ingestion ---")
    ingestion = DataIngestion(data_dir="data/raw", version=version)
    ratings, movies = ingestion.load()
    return ratings, movies


@timed
def step_validate(ratings, movies) -> None:
    logger.info("--- Step 2 / 6 : Data Validation ---")
    validator = DataValidator()
    validator.validate(ratings, movies, raise_on_error=True)
    logger.info(f"Sparsity: {validator.report['sparsity_pct']}%")


@timed
def step_process(ratings, movies) -> DataProcessor:
    logger.info("--- Step 3 / 6 : Data Processing ---")
    processor = DataProcessor(processed_dir="data/processed")
    processor.process(ratings, movies, min_ratings_per_user=5)
    return processor


@timed
def step_train(processor: DataProcessor):
    logger.info("--- Step 4 / 6 : Model Training ---")

    # -- Collaborative Filtering ---------------------------------------------
    logger.info("Training UserBasedCF...")
    cf_model = UserBasedCF(n_neighbors=30, min_common=3)
    if processor.user_item_matrix is not None:
        cf_model.fit(processor.user_item_matrix)
    else:
        # Build a smaller pivot from train set only for 1M
        pivot = processor.train.pivot_table(
            index="userId", columns="movieId",
            values="rating", fill_value=0
        )
        cf_model.fit(pivot)

    # -- Content-Based Filtering ---------------------------------------------
    logger.info("Training ContentBasedFilter...")
    cb_model = ContentBasedFilter()
    cb_model.fit(processor.movies_clean)

    # -- SVD -----------------------------------------------------------------
    logger.info("Training SVDRecommender...")
    svd_model = SVDRecommender(n_factors=50, n_epochs=20)
    svd_model.fit(processor.train)

    # -- Hybrid --------------------------------------------------------------
    logger.info("Assembling HybridRecommender...")
    hybrid_model = HybridRecommender(alpha=0.4, beta=0.2, gamma=0.4)
    hybrid_model.fit(cf_model, cb_model, svd_model)

    # Persist models
    save_model(cf_model,     "models/saved/cf_model.pkl")
    save_model(cb_model,     "models/saved/cb_model.pkl")
    save_model(svd_model,    "models/saved/svd_model.pkl")
    save_model(hybrid_model, "models/saved/hybrid_model.pkl")

    return cf_model, cb_model, svd_model, hybrid_model


@timed
def step_evaluate(
    processor: DataProcessor,
    cf_model:  UserBasedCF,
    cb_model:  ContentBasedFilter,
    svd_model: SVDRecommender,
    hybrid:    HybridRecommender,
    k:         int,
    n_users_sample: int,
    candidate_limit: int,
) -> None:
    logger.info("--- Step 5 / 6 : Evaluation ---")

    evaluator = RecommenderEvaluator(
        test_df         = processor.test,
        train_df        = processor.train,
        k               = k,
        n_users_sample  = n_users_sample,
    )

    all_movie_ids = processor.movies_clean["movieId"].tolist()
    popularity_stats = processor.train.groupby("movieId").agg(
        n_ratings=("rating", "count"),
        avg_rating=("rating", "mean"),
    ).reset_index()
    count_prior = popularity_stats["n_ratings"].mean()
    global_mean = popularity_stats["avg_rating"].mean()
    popularity_stats["bayesian_avg"] = (
        (count_prior * global_mean + popularity_stats["n_ratings"] * popularity_stats["avg_rating"]) /
        (count_prior + popularity_stats["n_ratings"])
    )
    global_popular_ids = popularity_stats.sort_values(
        ["bayesian_avg", "n_ratings"], ascending=False
    )["movieId"].tolist()
    candidate_movie_ids = (
        global_popular_ids[:candidate_limit]
        if candidate_limit and candidate_limit > 0
        else all_movie_ids
    )

    # -- Build recommend_fn wrappers -----------------------------------------
    def popularity_recommend(user_id, already_rated):
        return [
            movie_id for movie_id in global_popular_ids
            if movie_id not in already_rated
        ][:k*2]

    def cf_recommend(user_id, already_rated):
        recs = cf_model.recommend(user_id, n=k*2, already_rated=already_rated)
        return recs["movieId"].tolist()

    def cb_recommend(user_id, already_rated):
        user_ratings = processor.train[processor.train["userId"] == user_id]
        recs = cb_model.recommend(user_id, user_ratings, n=k*2, already_rated=already_rated)
        return recs["movieId"].tolist()

    def svd_recommend(user_id, already_rated):
        recs = svd_model.recommend(user_id, candidate_movie_ids, n=k*2, already_rated=already_rated)
        return recs["movieId"].tolist()

    def hybrid_recommend(user_id, already_rated):
        user_ratings = processor.train[processor.train["userId"] == user_id]
        recs = hybrid.recommend(
            user_id, user_ratings, candidate_movie_ids, n=k*2, already_rated=already_rated
        )
        return recs["movieId"].tolist()

    models = [
        {"name": "PopularityBaseline", "recommend_fn": popularity_recommend},
        {"name": "CollaborativeCF",  "predict_fn": cf_model.predict,  "recommend_fn": cf_recommend},
        {"name": "ContentBased",                                        "recommend_fn": cb_recommend},
        {"name": "SVD",              "predict_fn": svd_model.predict,  "recommend_fn": svd_recommend},
        {"name": "Hybrid",                                              "recommend_fn": hybrid_recommend},
    ]

    comparison = evaluator.compare_models(models)
    print("\n" + "=" * 60)
    print(f"  MODEL COMPARISON - K={k}")
    print("=" * 60)
    print(comparison.to_string())
    print("=" * 60 + "\n")

    comparison.to_csv("outputs/model_comparison.csv")
    plot_model_comparison(comparison, metric=f"NDCG@{k}", save_path="outputs/figures/model_comparison.png")


@timed
def step_visualise(
    processor:  DataProcessor,
    cb_model:   ContentBasedFilter,
    svd_model:  SVDRecommender,
    ratings:    object,  # raw ratings for distribution plot
) -> None:
    logger.info("--- Step 6 / 6 : Visualisations ---")

    plot_rating_distribution(
        processor.ratings_clean,
        save_path="outputs/figures/rating_distribution.png"
    )

    if processor.user_item_matrix is not None:
        plot_user_item_heatmap(
            processor.user_item_matrix,
            save_path="outputs/figures/user_item_heatmap.png"
        )

    # Item similarity for a sample movie
    sample_movie_id = processor.movies_clean.iloc[0]["movieId"]
    sim_df = cb_model.top_similar_items(sample_movie_id, n=10)
    sim_df = sim_df.merge(
        processor.movies_clean[["movieId", "title"]], on="movieId", how="left"
    )
    plot_item_similarity(
        sim_df,
        movie_title=processor.get_movie_title(sample_movie_id),
        save_path="outputs/figures/item_similarity.png"
    )

    # SVD embedding space
    if svd_model._fitted:
        item_factors, movie_ids = svd_model.get_all_item_embeddings()
        plot_embedding_space(
            item_factors, movie_ids, processor.movies_clean,
            save_path="outputs/figures/embedding_space.png"
        )


# -----------------------------------------------------------------------------
# Weight experiment
# -----------------------------------------------------------------------------

def run_weight_experiment(
    processor:  DataProcessor,
    cf_model:   UserBasedCF,
    cb_model:   ContentBasedFilter,
    svd_model:  SVDRecommender,
    k:          int,
    n_users_sample: int = 50,
) -> None:
    """
    Systematically vary alpha, beta, gamma and measure NDCG@K for each configuration.
    Helps practitioners choose the best weight combination.
    """
    logger.info("Running weight experiment...")
    from itertools import product as iterproduct

    weight_options = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    configs = [
        (a, b, c)
        for a, b, c in iterproduct(weight_options, repeat=3)
        if a + b + c > 0
    ]

    all_movie_ids = processor.movies_clean["movieId"].tolist()
    evaluator     = RecommenderEvaluator(
        processor.test, processor.train, k=k, n_users_sample=n_users_sample
    )
    results = []

    for alpha, beta, gamma in configs:
        hybrid = HybridRecommender(alpha, beta, gamma)
        hybrid.fit(cf_model, cb_model, svd_model)

        def recommend(user_id, already_rated):
            user_ratings = processor.train[processor.train["userId"] == user_id]
            recs = hybrid.recommend(
                user_id, user_ratings, all_movie_ids,
                n=k * 2, already_rated=already_rated
            )
            return recs["movieId"].tolist()

        metrics = evaluator.evaluate_ranking(recommend, model_name=f"H({alpha},{beta},{gamma})")
        metrics.update({"alpha": alpha, "beta": beta, "gamma": gamma})
        results.append(metrics)

    results_df = (
        import_pd().DataFrame(results)
        .sort_values(f"NDCG@{k}", ascending=False)
    )
    results_df.to_csv("outputs/weight_experiment.csv", index=False)
    plot_weight_experiment(results[:20], save_path="outputs/figures/weight_experiment.png")
    logger.info(f"Best config: {results_df.iloc[0][['alpha','beta','gamma']].to_dict()}")


def import_pd():
    import pandas as pd
    return pd


# -----------------------------------------------------------------------------
# Demo: show recommendations for a user
# -----------------------------------------------------------------------------

def demo_user(
    user_id:   int,
    processor: DataProcessor,
    cf_model:  UserBasedCF,
    cb_model:  ContentBasedFilter,
    svd_model: SVDRecommender,
    hybrid:    HybridRecommender,
    n:         int = 10,
    candidate_limit: int = 1000,
) -> None:
    import pandas as pd
    popularity = processor.train.groupby("movieId")["rating"].agg(["count", "mean"]).reset_index()
    popularity["score"] = popularity["count"] * popularity["mean"]
    all_movie_ids = popularity.sort_values("score", ascending=False)["movieId"].head(candidate_limit).tolist()
    user_ratings  = processor.train[processor.train["userId"] == user_id]
    already_rated = processor.get_user_rated_items(user_id)

    print(f"\n{'='*60}")
    print(f"  Recommendations for USER {user_id}  (rated {len(already_rated)} movies)")
    print(f"{'='*60}")

    recs = hybrid.recommend(
        user_id, user_ratings, all_movie_ids, n=n, already_rated=already_rated
    )
    recs = recs.merge(processor.movies_clean[["movieId", "title", "genres"]], on="movieId", how="left")

    print(f"\n{'-'*60}")
    print(f"  HYBRID RECOMMENDATIONS (alpha=0.4, beta=0.2, gamma=0.4)")
    print(f"{'-'*60}")
    for i, row in recs.iterrows():
        print(
            f"  {i+1:2d}. [{row['hybrid_score']:.3f}] {row['title']}  "
            f"| {row['genres']}"
        )

    # Show explanation for top recommendation
    if not recs.empty:
        top_movie = int(recs.iloc[0]["movieId"])
        explanation = hybrid.explain(user_id, top_movie, user_ratings)
        print(f"\n  Explanation for #{1} ({recs.iloc[0]['title']}):")
        print(f"  -> {explanation['reason']}")
        print(f"  Components: CF={explanation['components']['collaborative']['raw_score']:.2f} | "
              f"Content={explanation['components']['content_based']['raw_score']:.2f} | "
              f"SVD={explanation['components']['svd']['raw_score']:.2f}")

    # Cold-start demo
    print(f"\n{'-'*60}")
    print("  NEW USER (cold start) - Top Popular Movies:")
    print(f"{'-'*60}")
    cold = ColdStartHandler(processor.ratings_clean, processor.movies_clean)
    cold_recs = cold.recommend_new_user(n=5)
    for i, row in cold_recs.iterrows():
        print(f"  {i+1}. {row['title']} | score={row['bayesian_avg']:.2f}")


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Hybrid Recommender System Pipeline")
    p.add_argument("--version",    default="100k", choices=["100k", "1m"],
                   help="MovieLens version to use")
    p.add_argument("--k",          default=10,  type=int,
                   help="Cutoff K for evaluation metrics")
    p.add_argument("--user",       default=None, type=int,
                   help="User ID to generate recommendations for")
    p.add_argument("--eval-users",  default=50, type=int,
                   help="Number of users sampled for ranking evaluation")
    p.add_argument("--candidate-limit", default=1000, type=int,
                   help="Limit ranking candidates for fast local evaluation")
    p.add_argument("--experiment", action="store_true",
                   help="Run weight experiment (slow)")
    p.add_argument("--no-plots",   action="store_true",
                   help="Skip visualisation step")
    p.add_argument("--log-level",  default="INFO",
                   help="Logging level: DEBUG / INFO / WARNING")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging(level=args.log_level, log_file="outputs/pipeline.log")
    Path("outputs/figures").mkdir(parents=True, exist_ok=True)

    # -- Execute pipeline -----------------------------------------------------
    ratings, movies            = step_ingest(args.version)
    step_validate(ratings, movies)
    processor                  = step_process(ratings, movies)
    cf, cb, svd, hybrid        = step_train(processor)
    step_evaluate(
        processor,
        cf,
        cb,
        svd,
        hybrid,
        k=args.k,
        n_users_sample=args.eval_users,
        candidate_limit=args.candidate_limit,
    )

    if not args.no_plots:
        step_visualise(processor, cb, svd, ratings)

    # -- Optional demo --------------------------------------------------------
    user_id = args.user
    if user_id is None:
        # Pick the first user in the test set
        user_id = int(processor.test["userId"].iloc[0])

    demo_user(user_id, processor, cf, cb, svd, hybrid, n=10, candidate_limit=args.candidate_limit)

    # -- Optional weight experiment -------------------------------------------
    if args.experiment:
        run_weight_experiment(processor, cf, cb, svd, args.k, n_users_sample=args.eval_users)

    logger.info("Pipeline complete.  Results in outputs/")


if __name__ == "__main__":
    main()
