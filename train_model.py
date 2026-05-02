from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import requests
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors


try:
    from nltk.stem.porter import PorterStemmer
except ModuleNotFoundError:
    PorterStemmer = None


STEMMER = PorterStemmer() if PorterStemmer else None
TITLE_STOPWORDS = {
    "a",
    "an",
    "and",
    "part",
    "the",
    "ii",
    "iii",
    "iv",
    "v",
    "vi",
    "vii",
    "viii",
    "ix",
    "x",
}
CREW_JOBS = {
    "director": {"Director"},
    "cinematographer": {"Director of Photography", "Cinematography"},
    "composer": {"Original Music Composer", "Music", "Music Director"},
    "writer": {"Writer", "Screenplay", "Story"},
    "editor": {"Editor"},
    "production_designer": {"Production Design"},
    "costume_designer": {"Costume Design", "Costume Designer"},
}
TEXT_COLUMNS = [
    "overview",
    "tmdb_genres",
    "tmdb_keywords",
    "director",
    "cinematographer",
    "composer",
    "writer",
    "editor",
    "production_designer",
    "costume_designer",
    "cast",
]
PERSON_COLUMNS = [
    "director",
    "cinematographer",
    "composer",
    "writer",
    "editor",
    "production_designer",
    "costume_designer",
    "cast",
]
PERSON_WEIGHTS = {
    "director": 0.30,
    "cinematographer": 0.24,
    "composer": 0.20,
    "writer": 0.14,
    "editor": 0.08,
    "production_designer": 0.08,
    "costume_designer": 0.08,
    "cast": 0.04,
}
TITLE_MAX_MATCHES = 25


def normalize_tokens(values: list[str]) -> list[str]:
    tokens = []
    for value in values:
        cleaned = value.strip()
        if not cleaned or cleaned == "(no genres listed)":
            continue
        tokens.append(cleaned.replace(" ", ""))
    return tokens


def normalize_genres(raw: str) -> list[str]:
    return normalize_tokens(raw.split("|"))


def stem_text(text: str) -> str:
    if STEMMER is None:
        return text
    return " ".join(STEMMER.stem(word) for word in text.split())


def normalize_title_tokens(title: str) -> set[str]:
    without_year = re.sub(r"\(\d{4}\)", "", str(title).lower())
    return {
        token
        for token in re.findall(r"[a-z0-9]+", without_year)
        if len(token) > 1 and token not in TITLE_STOPWORDS
    }


def normalize_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def split_people(raw: str) -> set[str]:
    if not isinstance(raw, str) or not raw.strip():
        return set()
    return {value.strip() for value in raw.split("|") if value.strip()}


def tokenize_people(raw: str, repeat: int) -> str:
    tokens = []
    for name in split_people(raw):
        token = normalize_name(name)
        if token:
            tokens.extend([token] * repeat)
    return " ".join(tokens)


def genre_similarity(left: str, right: str) -> float:
    left_tokens = set(normalize_genres(str(left)))
    right_tokens = set(normalize_genres(str(right)))
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / float(np.sqrt(len(left_tokens) * len(right_tokens)))


def set_similarity(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / float(np.sqrt(len(left) * len(right)))


def pipe_join(values: list[str]) -> str:
    seen = set()
    cleaned = []
    for value in values:
        value = value.strip()
        if value and value not in seen:
            cleaned.append(value)
            seen.add(value)
    return "|".join(cleaned)


def log(message: str) -> None:
    print(message, flush=True)


def aggregate_user_tags(tags_path: Path) -> pd.DataFrame:
    tags = pd.read_csv(tags_path)
    if tags.empty:
        return pd.DataFrame(columns=["movieId", "user_tags"])

    tags["tag"] = tags["tag"].fillna("").astype(str)
    grouped = (
        tags.groupby("movieId")["tag"]
        .apply(lambda values: " ".join(value.strip().replace(" ", "") for value in values if value))
        .reset_index(name="user_tags")
    )
    return grouped


def aggregate_genome_tags(
    genome_scores_path: Path | None,
    genome_tags_path: Path | None,
    top_n: int = 10,
    min_relevance: float = 0.45,
) -> pd.DataFrame:
    if not genome_scores_path or not genome_tags_path:
        return pd.DataFrame(columns=["movieId", "genome_tags"])

    if not genome_scores_path.exists() or not genome_tags_path.exists():
        return pd.DataFrame(columns=["movieId", "genome_tags"])

    scores = pd.read_csv(genome_scores_path)
    tags = pd.read_csv(genome_tags_path)
    if scores.empty or tags.empty:
        return pd.DataFrame(columns=["movieId", "genome_tags"])

    merged = scores.merge(tags, on="tagId", how="left")
    merged = merged[merged["relevance"] >= min_relevance].copy()
    if merged.empty:
        return pd.DataFrame(columns=["movieId", "genome_tags"])

    merged = merged.sort_values(["movieId", "relevance"], ascending=[True, False])
    merged = merged.groupby("movieId").head(top_n)
    grouped = (
        merged.groupby("movieId")["tag"]
        .apply(lambda values: " ".join(value.strip().replace(" ", "") for value in values if isinstance(value, str)))
        .reset_index(name="genome_tags")
    )
    return grouped


def extract_tmdb_metadata(payload: dict[str, Any]) -> dict[str, str]:
    credits = payload.get("credits") or {}
    crew = credits.get("crew") or []
    cast = credits.get("cast") or []
    keywords_payload = payload.get("keywords") or {}

    fields: dict[str, list[str]] = {key: [] for key in CREW_JOBS}
    for person in crew:
        job = person.get("job")
        name = person.get("name")
        if not job or not name:
            continue
        for field, jobs in CREW_JOBS.items():
            if job in jobs:
                fields[field].append(name)

    keywords = keywords_payload.get("keywords") or []
    genres = payload.get("genres") or []
    top_cast = [person.get("name", "") for person in cast[:6]]

    return {
        "overview": payload.get("overview") or "",
        "tmdb_genres": pipe_join([genre.get("name", "") for genre in genres]),
        "tmdb_keywords": pipe_join([keyword.get("name", "") for keyword in keywords]),
        "cast": pipe_join(top_cast),
        **{field: pipe_join(values) for field, values in fields.items()},
    }


def fetch_tmdb_payload(tmdb_id: int, api_key: str) -> dict[str, Any]:
    response = requests.get(
        f"https://api.themoviedb.org/3/movie/{tmdb_id}",
        params={
            "api_key": api_key,
            "append_to_response": "credits,keywords",
            "language": "en-US",
        },
        timeout=15,
    )
    response.raise_for_status()
    return response.json()


def load_tmdb_metadata(
    dataset: pd.DataFrame,
    api_key: str,
    cache_path: Path,
    limit: int | None = None,
    sleep_seconds: float = 0.05,
) -> pd.DataFrame:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        with cache_path.open("r", encoding="utf-8") as file:
            cache = json.load(file)
    else:
        cache = {}

    rows = dataset[["movieId", "tmdbId"]].dropna().copy()
    rows["tmdbId"] = rows["tmdbId"].astype(int)
    if limit is not None:
        rows = rows.head(limit)

    fetched = 0
    log(f"      loading TMDB metadata for {len(rows):,} movies")
    for position, row in enumerate(rows.itertuples(index=False), start=1):
        key = str(int(row.tmdbId))
        if key in cache:
            continue
        try:
            cache[key] = extract_tmdb_metadata(fetch_tmdb_payload(int(row.tmdbId), api_key))
            fetched += 1
        except requests.RequestException as exc:
            cache[key] = {"error": str(exc)}
        if fetched and fetched % 100 == 0:
            with cache_path.open("w", encoding="utf-8") as file:
                json.dump(cache, file)
            log(f"      fetched {fetched:,} new TMDB records; scanned {position:,}/{len(rows):,}")
        if sleep_seconds > 0:
            time.sleep(sleep_seconds)

    with cache_path.open("w", encoding="utf-8") as file:
        json.dump(cache, file)

    metadata_rows = []
    for row in rows.itertuples(index=False):
        key = str(int(row.tmdbId))
        metadata = cache.get(key, {})
        if "error" in metadata:
            metadata = {}
        metadata_rows.append({"tmdbId": int(row.tmdbId), **metadata})

    metadata = pd.DataFrame(metadata_rows)
    for column in TEXT_COLUMNS:
        if column not in metadata:
            metadata[column] = ""
    return metadata[["tmdbId", *TEXT_COLUMNS]]


def build_vibe_text(row: pd.Series) -> str:
    pieces = [
        (" ".join(row["genres_list"]) + " ") * 3,
        (str(row["tmdb_genres"]).replace("|", " ") + " ") * 3,
        (str(row["tmdb_keywords"]).replace("|", " ") + " ") * 3,
        str(row["overview"]),
        str(row["user_tags"]),
        str(row["genome_tags"]),
        tokenize_people(row["director"], 8),
        tokenize_people(row["cinematographer"], 7),
        tokenize_people(row["composer"], 6),
        tokenize_people(row["writer"], 4),
        tokenize_people(row["editor"], 3),
        tokenize_people(row["production_designer"], 3),
        tokenize_people(row["costume_designer"], 3),
        tokenize_people(row["cast"], 1),
    ]
    return " ".join(piece for piece in pieces if piece)


def build_dataset(
    movielens_dir: Path,
    genome_top_n: int = 10,
    genome_min_relevance: float = 0.45,
    tmdb_api_key: str = "",
    tmdb_cache: Path | None = None,
    tmdb_limit: int | None = None,
) -> pd.DataFrame:
    movies_path = movielens_dir / "movies.csv"
    tags_path = movielens_dir / "tags.csv"
    links_path = movielens_dir / "links.csv"
    genome_scores_path = movielens_dir / "genome-scores.csv"
    genome_tags_path = movielens_dir / "genome-tags.csv"

    log(f"[1/4] Loading MovieLens data from {movielens_dir}")
    movies = pd.read_csv(movies_path)
    links = pd.read_csv(links_path) if links_path.exists() else pd.DataFrame(columns=["movieId", "tmdbId"])
    user_tags = aggregate_user_tags(tags_path) if tags_path.exists() else pd.DataFrame(columns=["movieId", "user_tags"])
    genome_tags = aggregate_genome_tags(
        genome_scores_path if genome_scores_path.exists() else None,
        genome_tags_path if genome_tags_path.exists() else None,
        top_n=genome_top_n,
        min_relevance=genome_min_relevance,
    )
    log(
        f"      movies={len(movies):,}, user_tag_rows={len(user_tags):,}, "
        f"genome_tag_rows={len(genome_tags):,}, links={len(links):,}"
    )

    log("[2/4] Building text features")
    dataset = movies.copy()
    dataset["genres_list"] = dataset["genres"].fillna("").apply(normalize_genres)
    dataset = dataset.merge(user_tags, on="movieId", how="left")
    dataset = dataset.merge(genome_tags, on="movieId", how="left")
    dataset = dataset.merge(links[["movieId", "tmdbId"]], on="movieId", how="left")
    dataset["tmdbId"] = pd.to_numeric(dataset["tmdbId"], errors="coerce")

    if tmdb_api_key:
        metadata = load_tmdb_metadata(
            dataset,
            tmdb_api_key,
            tmdb_cache or Path("artifacts") / "tmdb_metadata.json",
            limit=tmdb_limit,
        )
        dataset = dataset.merge(metadata, on="tmdbId", how="left")

    dataset["user_tags"] = dataset["user_tags"].fillna("")
    dataset["genome_tags"] = dataset["genome_tags"].fillna("")
    for column in TEXT_COLUMNS:
        if column not in dataset:
            dataset[column] = ""
        dataset[column] = dataset[column].fillna("")
    dataset["tags"] = dataset.apply(
        lambda row: build_vibe_text(row),
        axis=1,
    )
    dataset["tags"] = dataset["tags"].str.strip().str.lower()
    dataset["tags"] = dataset["tags"].apply(stem_text)
    dataset = dataset[dataset["tags"].str.len() > 0].reset_index(drop=True)
    log(f"      usable_movies={len(dataset):,}")
    return dataset


def build_rating_neighbors(
    dataset: pd.DataFrame,
    ratings_path: Path | None,
    neighbors: int,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    if not ratings_path or not ratings_path.exists():
        return None

    log("      loading ratings for collaborative tie-breaking")
    ratings = pd.read_csv(ratings_path)
    if ratings.empty:
        return None

    movie_id_to_index = {movie_id: index for index, movie_id in enumerate(dataset["movieId"])}
    rows = ratings["movieId"].map(movie_id_to_index)
    valid = rows.notna()
    ratings = ratings[valid].copy()
    if ratings.empty:
        return None

    rows = rows[valid].astype(int)
    user_codes = ratings["userId"].astype("category").cat.codes
    rating_vectors = csr_matrix(
        (ratings["rating"].astype(float), (rows, user_codes)),
        shape=(len(dataset), ratings["userId"].nunique()),
    )

    k = min(neighbors, len(dataset))
    distances = np.ones((len(dataset), k), dtype=np.float32)
    indices = np.zeros((len(dataset), k), dtype=np.int32)

    for start in range(0, len(dataset), batch_size):
        end = min(start + batch_size, len(dataset))
        similarities = cosine_similarity(rating_vectors[start:end], rating_vectors).astype(np.float32)
        for local_index, row_scores in enumerate(similarities):
            movie_index = start + local_index
            row_scores[movie_index] = -1
            candidate_indices = np.argpartition(-row_scores, range(k))[:k]
            candidate_indices = candidate_indices[np.argsort(-row_scores[candidate_indices])]
            indices[movie_index] = candidate_indices.astype(np.int32)
            distances[movie_index] = (1 - row_scores[candidate_indices]).astype(np.float32)

    return indices, distances


def build_value_index(dataset: pd.DataFrame, columns: list[str]) -> dict[tuple[str, str], list[int]]:
    value_to_indices: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, (_row_index, row) in enumerate(dataset.iterrows()):
        for column in columns:
            for value in split_people(row.get(column, "")):
                value_to_indices[(column, value)].append(index)
    return value_to_indices


def person_affinity(left: pd.Series, right: pd.Series) -> float:
    score = 0.0
    total = sum(PERSON_WEIGHTS.values())
    for column, weight in PERSON_WEIGHTS.items():
        score += weight * set_similarity(split_people(left.get(column, "")), split_people(right.get(column, "")))
    return min(score / total, 1.0)


def title_affinity(left: set[str], right: set[str]) -> float:
    return set_similarity(left, right)


def train(
    dataset: pd.DataFrame,
    ratings_path: Path | None = None,
    neighbors: int = 50,
    batch_size: int = 1000,
) -> dict:
    log("[3/4] Vectorizing movie vibe text")
    vectorizer = TfidfVectorizer(max_features=12000, stop_words="english", ngram_range=(1, 2))
    vectors = vectorizer.fit_transform(dataset["tags"])
    title_to_index = {title: index for index, title in enumerate(dataset["title"])}
    log(f"      matrix_shape={vectors.shape[0]:,} x {vectors.shape[1]:,}")

    log(f"[4/4] Fitting nearest-neighbors model and precomputing top {neighbors} matches")
    model = NearestNeighbors(metric="cosine", algorithm="brute")
    model.fit(vectors)
    k = min(neighbors + 1, len(dataset))
    total_rows = vectors.shape[0]
    distances = np.empty((total_rows, k), dtype=np.float32)
    indices = np.empty((total_rows, k), dtype=np.int32)

    for start in range(0, total_rows, batch_size):
        end = min(start + batch_size, total_rows)
        batch_distances, batch_indices = model.kneighbors(
            vectors[start:end],
            n_neighbors=k,
        )
        distances[start:end] = batch_distances.astype(np.float32)
        indices[start:end] = batch_indices.astype(np.int32)
        log(f"      neighbors ready for rows {start + 1:,}-{end:,} of {total_rows:,}")

    rating_neighbors = build_rating_neighbors(dataset, ratings_path, neighbors, batch_size)

    log("      blending vibe, creative-team, ratings, and franchise signals")
    title_tokens = [normalize_title_tokens(title) for title in dataset["title"]]
    token_to_indices: dict[str, list[int]] = defaultdict(list)
    for index, tokens in enumerate(title_tokens):
        for token in tokens:
            token_to_indices[token].append(index)
    value_to_indices = build_value_index(dataset, PERSON_COLUMNS)

    genres = dataset["genres"].tolist()
    titles = dataset["title"].tolist()
    movie_rows = [row for _index, row in dataset.iterrows()]
    for movie_index, tokens in enumerate(title_tokens):
        candidates = set()
        content_scores: dict[int, float] = {}
        for idx, distance in zip(indices[movie_index], distances[movie_index]):
            idx = int(idx)
            if idx == movie_index:
                continue
            candidates.add(idx)
            content_scores[idx] = float(1 - distance)

        for token in tokens:
            if len(token_to_indices[token]) <= TITLE_MAX_MATCHES:
                candidates.update(token_to_indices[token])

        source_row = movie_rows[movie_index]
        for column in ["director", "cinematographer", "composer", "writer"]:
            for value in split_people(source_row.get(column, "")):
                candidates.update(value_to_indices[(column, value)])

        rating_scores: dict[int, float] = {}
        if rating_neighbors is not None:
            rating_indices, rating_distances = rating_neighbors
            for idx, distance in zip(rating_indices[movie_index], rating_distances[movie_index]):
                idx = int(idx)
                if idx == movie_index:
                    continue
                candidates.add(idx)
                rating_scores[idx] = max(0.0, float(1 - distance))

        candidates.discard(movie_index)
        if not candidates:
            continue

        scored: dict[int, float] = {}
        for candidate_index in candidates:
            candidate_row = movie_rows[candidate_index]
            content_score = content_scores.get(candidate_index, 0.0)
            rating_score = rating_scores.get(candidate_index, 0.0)
            creative_score = person_affinity(source_row, candidate_row)
            genre_score = genre_similarity(genres[movie_index], genres[candidate_index])
            candidate_title_tokens = title_tokens[candidate_index]
            shared_title_tokens = tokens & candidate_title_tokens
            franchise_score = title_affinity(tokens, candidate_title_tokens)
            if len(shared_title_tokens) < 2 and genre_score < 0.65:
                franchise_score = 0.0
            scored[candidate_index] = (
                0.32 * content_score
                + 0.26 * rating_score
                + 0.22 * creative_score
                + 0.08 * genre_score
                + 0.12 * franchise_score
            )
            if franchise_score > 0:
                scored[candidate_index] = max(
                    scored[candidate_index],
                    0.70 * franchise_score + 0.15 * creative_score + 0.15 * genre_score,
                )

        ordered = sorted(
            scored.items(),
            key=lambda item: (
                -item[1],
                -rating_scores.get(item[0], 0.0),
                -content_scores.get(item[0], 0.0),
                titles[item[0]],
            ),
        )
        ordered = [(movie_index, 1.0)] + ordered[: k - 1]
        indices[movie_index, : len(ordered)] = [idx for idx, _score in ordered]
        distances[movie_index, : len(ordered)] = [1 - score for _idx, score in ordered]

    return {
        "movies": dataset[["movieId", "title", "genres", "tmdbId", *TEXT_COLUMNS]].reset_index(drop=True),
        "neighbor_indices": indices,
        "neighbor_distances": distances,
        "vectorizer_vocabulary": vectorizer.vocabulary_,
        "title_to_index": title_to_index,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the movie recommender artifacts from MovieLens CSV files.")
    parser.add_argument(
        "--movielens-dir",
        required=True,
        type=Path,
        help="Directory containing MovieLens CSV files such as movies.csv, tags.csv, links.csv, and optional genome files",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "artifacts" / "model.joblib",
        help="Where to write the trained model artifact",
    )
    parser.add_argument("--genome-top-n", type=int, default=10, help="Top genome tags to keep per movie")
    parser.add_argument(
        "--genome-min-relevance",
        type=float,
        default=0.45,
        help="Minimum genome tag relevance score to keep",
    )
    parser.add_argument(
        "--neighbors",
        type=int,
        default=50,
        help="How many nearest neighbors to precompute per movie",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1000,
        help="How many movies to process per nearest-neighbor batch",
    )
    parser.add_argument(
        "--tmdb-api-key",
        default=os.getenv("TMDB_API_KEY", ""),
        help="TMDB API key used to fetch director, cinematographer, composer, cast, overview, and keywords",
    )
    parser.add_argument(
        "--tmdb-cache",
        type=Path,
        default=Path(__file__).resolve().parent / "artifacts" / "tmdb_metadata.json",
        help="Local JSON cache for TMDB metadata",
    )
    parser.add_argument(
        "--tmdb-limit",
        type=int,
        default=None,
        help="Optional cap for TMDB fetches while testing the training pipeline",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()

    dataset = build_dataset(
        args.movielens_dir,
        genome_top_n=args.genome_top_n,
        genome_min_relevance=args.genome_min_relevance,
        tmdb_api_key=args.tmdb_api_key.strip(),
        tmdb_cache=args.tmdb_cache,
        tmdb_limit=args.tmdb_limit,
    )
    payload = train(
        dataset,
        ratings_path=args.movielens_dir / "ratings.csv",
        neighbors=args.neighbors,
        batch_size=args.batch_size,
    )
    joblib.dump(payload, args.output)

    log(f"Saved model artifact to {args.output}")
    log(f"Movies indexed: {len(payload['movies'])}")
    log(f"Elapsed: {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
