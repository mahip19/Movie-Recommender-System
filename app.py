from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
DEFAULT_POSTER = "https://placehold.co/500x750?text=No+Poster"
REASON_FIELDS = [
    ("director", "Same director"),
    ("cinematographer", "Same cinematographer"),
    ("composer", "Same composer"),
    ("writer", "Same writer"),
    ("editor", "Same editor"),
    ("production_designer", "Same production designer"),
    ("costume_designer", "Same costume designer"),
    ("cast", "Shared cast"),
]


@st.cache_resource(show_spinner=False)
def load_model() -> dict[str, Any]:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model artifacts are missing. Run train_model.py after adding the TMDB CSV files."
        )
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def fetch_movie_details(movie_id: int, api_key: str) -> dict[str, Any]:
    url = f"https://api.themoviedb.org/3/movie/{movie_id}"
    response = requests.get(
        url,
        params={"api_key": api_key, "language": "en-US"},
        timeout=10,
    )
    response.raise_for_status()
    return response.json()


def poster_url(movie_details: dict[str, Any]) -> str:
    poster_path = movie_details.get("poster_path")
    if not poster_path:
        return DEFAULT_POSTER
    return f"https://image.tmdb.org/t/p/w500/{poster_path}"


def overview_text(movie_details: dict[str, Any]) -> str:
    overview = movie_details.get("overview") or ""
    return overview.strip() or "No overview available."


def split_values(raw: Any) -> set[str]:
    if not isinstance(raw, str) or not raw.strip():
        return set()
    return {value.strip() for value in raw.split("|") if value.strip()}


def recommendation_reasons(source: pd.Series, candidate: pd.Series) -> list[str]:
    reasons = []
    for column, label in REASON_FIELDS:
        shared = sorted(split_values(source.get(column, "")) & split_values(candidate.get(column, "")))
        if shared:
            reasons.append(f"{label}: {', '.join(shared[:2])}")
    source_genres = split_values(str(source.get("genres", "")).replace("|", "|"))
    candidate_genres = split_values(str(candidate.get("genres", "")).replace("|", "|"))
    shared_genres = sorted(source_genres & candidate_genres)
    if shared_genres:
        reasons.append(f"Shared vibe: {', '.join(shared_genres[:3])}")
    return reasons[:3]


def recommend(title: str, top_k: int = 5) -> list[dict[str, Any]]:
    payload = load_model()
    movies = payload["movies"]
    neighbor_indices = payload["neighbor_indices"]
    neighbor_distances = payload["neighbor_distances"]
    title_to_index = payload["title_to_index"]

    movie_index = title_to_index.get(title)
    if movie_index is None:
        return []

    source = movies.iloc[movie_index]
    results: list[dict[str, Any]] = []
    for idx, distance in zip(neighbor_indices[movie_index], neighbor_distances[movie_index]):
        if idx == movie_index:
            continue
        row = movies.iloc[idx]
        results.append(
            {
                "title": row["title"],
                "movie_id": int(row["movieId"]),
                "tmdb_id": int(row["tmdbId"]) if not pd.isna(row["tmdbId"]) else None,
                "genres": row.get("genres", ""),
                "score": float(1 - distance),
                "reasons": recommendation_reasons(source, row),
            }
        )
        if len(results) >= top_k:
            break
    return results


def render_recommendation_card(movie: dict[str, Any], api_key: str) -> None:
    try:
        if movie["tmdb_id"] is None:
            raise ValueError("Missing TMDB id")
        details = fetch_movie_details(movie["tmdb_id"], api_key)
        image = poster_url(details)
        overview = overview_text(details)
        rating = details.get("vote_average")
        release_date = details.get("release_date") or "Unknown"
    except (requests.RequestException, ValueError):
        image = DEFAULT_POSTER
        overview = "We could not load details from TMDB right now."
        rating = None
        release_date = "Unknown"

    st.image(image, use_container_width=True)
    st.subheader(movie["title"])
    meta = [f"Similarity: {movie['score']:.3f}", f"Release: {release_date}"]
    if rating is not None:
        meta.append(f"TMDB Rating: {rating}")
    st.caption(" | ".join(meta))
    for reason in movie.get("reasons", []):
        st.caption(reason)
    st.write(overview)


def render_basic_card(movie: dict[str, Any]) -> None:
    st.image(DEFAULT_POSTER, use_container_width=True)
    st.subheader(movie["title"])
    meta = [f"Similarity: {movie['score']:.3f}"]
    if movie.get("genres"):
        meta.append(str(movie["genres"]).replace("|", " | "))
    st.caption(" | ".join(meta))
    for reason in movie.get("reasons", []):
        st.caption(reason)
    st.write("Add `TMDB_API_KEY` and include `links.csv` to show live posters, ratings, and overviews.")


def main() -> None:
    st.set_page_config(
        page_title="Movie Recommender",
        page_icon="🎬",
        layout="wide",
    )
    st.title("Movie Recommender")
    st.write(
        "Pick a movie you already like and get vibe-first recommendations with creative-team signals."
    )

    api_key = os.getenv("TMDB_API_KEY", "").strip()
    if not api_key:
        st.warning("Set `TMDB_API_KEY` in your environment to load posters and live metadata.")

    try:
        payload = load_model()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.code(
            "python train_model.py --movielens-dir /path/to/ml-latest-small",
            language="bash",
        )
        return

    movies = payload["movies"]
    movie_titles = sorted(movies["title"].dropna().unique())

    left, right = st.columns([2, 1])
    with left:
        selected_movie = st.selectbox("Select a movie", movie_titles, index=None)
    with right:
        top_k = st.slider("Results", min_value=3, max_value=10, value=5)

    if selected_movie:
        matches = recommend(selected_movie, top_k=top_k)
        if not matches:
            st.info("No recommendations found for that movie.")
            return

        st.markdown("### Recommended for you")
        columns = st.columns(min(5, len(matches)))
        for index, movie in enumerate(matches):
            with columns[index % len(columns)]:
                if api_key:
                    render_recommendation_card(movie, api_key)
                else:
                    render_basic_card(movie)


if __name__ == "__main__":
    main()
