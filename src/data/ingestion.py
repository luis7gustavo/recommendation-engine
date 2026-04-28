"""
ingestion.py
------------
Responsible for loading raw MovieLens data from disk or downloading it.
Supports MovieLens 100k and 1M formats.
"""

import os
import zipfile
import logging
import requests
import pandas as pd
from pathlib import Path
from tqdm import tqdm

logger = logging.getLogger(__name__)

# ─── Dataset URLs ─────────────────────────────────────────────────────────────
MOVIELENS_URLS = {
    "100k": "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip",
    "1m":   "https://files.grouplens.org/datasets/movielens/ml-1m.zip",
}

# ─── Expected column schemas ──────────────────────────────────────────────────
RATINGS_SCHEMA  = ["userId", "movieId", "rating", "timestamp"]
MOVIES_SCHEMA   = ["movieId", "title", "genres"]


class DataIngestion:
    """
    Handles downloading, extracting and loading raw MovieLens datasets.

    Parameters
    ----------
    data_dir : str
        Root directory where raw files will be stored.
    version : str
        Dataset version: '100k' or '1m'.
    """

    def __init__(self, data_dir: str = "data/raw", version: str = "100k"):
        self.data_dir = Path(data_dir)
        self.version  = version.lower()
        self.data_dir.mkdir(parents=True, exist_ok=True)

        if self.version not in MOVIELENS_URLS:
            raise ValueError(f"Version must be one of {list(MOVIELENS_URLS.keys())}")

    # ── Public API ─────────────────────────────────────────────────────────────

    def load(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load ratings and movies DataFrames.
        Downloads the dataset automatically if not found locally.

        Returns
        -------
        ratings : pd.DataFrame  (userId, movieId, rating, timestamp)
        movies  : pd.DataFrame  (movieId, title, genres)
        """
        ratings_path, movies_path = self._resolve_paths()

        if not ratings_path.exists() or not movies_path.exists():
            logger.info("Dataset not found locally. Downloading…")
            self._download_and_extract()
            ratings_path, movies_path = self._resolve_paths()

        ratings = self._load_ratings(ratings_path)
        movies  = self._load_movies(movies_path)

        logger.info(
            f"Loaded {len(ratings):,} ratings | "
            f"{ratings['userId'].nunique():,} users | "
            f"{ratings['movieId'].nunique():,} movies"
        )
        return ratings, movies

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _resolve_paths(self) -> tuple[Path, Path]:
        """Return expected file paths based on dataset version."""
        if self.version == "100k":
            base = self.data_dir / "ml-latest-small"
            return base / "ratings.csv", base / "movies.csv"
        else:  # 1m
            base = self.data_dir / "ml-1m"
            return base / "ratings.dat", base / "movies.dat"

    def _download_and_extract(self) -> None:
        """Download zip and extract to data_dir."""
        url      = MOVIELENS_URLS[self.version]
        zip_path = self.data_dir / f"ml-{self.version}.zip"

        logger.info(f"Downloading from {url} …")
        self._download_file(url, zip_path)

        logger.info(f"Extracting to {self.data_dir} ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(self.data_dir)
        # unlink AFTER the with-block so Windows releases the file handle first
        try:
            zip_path.unlink()
        except PermissionError:
            logger.warning(f"Could not delete {zip_path} (still locked). Safe to ignore.")

    @staticmethod
    def _download_file(url: str, dest: Path) -> None:
        """Stream download with a tqdm progress bar."""
        response = requests.get(url, stream=True, timeout=60)
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))

        with open(dest, "wb") as fh, tqdm(
            desc=dest.name, total=total, unit="iB", unit_scale=True
        ) as bar:
            for chunk in response.iter_content(chunk_size=8192):
                size = fh.write(chunk)
                bar.update(size)

    def _load_ratings(self, path: Path) -> pd.DataFrame:
        """Parse ratings file, handling both csv (100k) and dat (1m) formats."""
        if path.suffix == ".dat":
            df = pd.read_csv(
                path, sep="::", engine="python", header=None,
                names=RATINGS_SCHEMA, encoding="latin-1"
            )
        else:
            df = pd.read_csv(path, dtype={"userId": int, "movieId": int})

        df = df[RATINGS_SCHEMA]
        df["rating"]    = df["rating"].astype(float)
        df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
        return df.reset_index(drop=True)

    def _load_movies(self, path: Path) -> pd.DataFrame:
        """Parse movies file, handling both csv (100k) and dat (1m) formats."""
        if path.suffix == ".dat":
            df = pd.read_csv(
                path, sep="::", engine="python", header=None,
                names=MOVIES_SCHEMA, encoding="latin-1"
            )
        else:
            df = pd.read_csv(path, encoding="latin-1")

        df = df[MOVIES_SCHEMA]
        df["movieId"] = df["movieId"].astype(int)
        return df.reset_index(drop=True)
