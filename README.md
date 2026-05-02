# Vibe-First Movie Recommender

A Streamlit movie recommender that tries to answer the question people actually ask after loving a film:

> "What else has the same feeling, craft, and creative DNA?"

Instead of relying only on broad genre labels, the model blends MovieLens ratings with TMDB metadata such as directors, cinematographers, composers, writers, cast, keywords, and overviews. The goal is to avoid shallow matches like "two movies are both `Action|Adventure|Thriller`" and recommend films that feel meaningfully related.

## What It Uses

- **MovieLens** titles, genres, ratings, links, and user tags
- **TMDB** metadata for posters, overviews, keywords, cast, and crew
- **Creative-team signals** with stronger weight for director, cinematographer, composer, and writer
- **Audience behavior** from ratings as a collaborative signal
- **Franchise/title hints** for obvious series relationships
- **Explanation text** in the UI so recommendations can say why they appeared

## Project Files

- `app.py` - Streamlit app
- `train_model.py` - training pipeline
- `requirements.txt` - Python dependencies
- `ml-latest-small/` - MovieLens small dataset
- `artifacts/model.joblib` - trained model used by the app

## Run Locally

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python3 -m pip install -r requirements.txt
```

Set your TMDB API key for live posters and metadata:

```bash
export TMDB_API_KEY="your_tmdb_api_key"
```

Start the app:

```bash
streamlit run app.py
```

The app can still show recommendations without `TMDB_API_KEY`, but posters and live TMDB details require it.

## Retrain The Model

The repository includes a trained model artifact, so retraining is not required for normal app use.

Retrain after changing the scoring logic, changing the dataset, or rebuilding TMDB metadata:

```bash
export TMDB_API_KEY="your_tmdb_api_key"
python3 train_model.py --movielens-dir ml-latest-small
```

Training writes:

- `artifacts/model.joblib`
- `artifacts/tmdb_metadata.json` as a local TMDB cache

The cache is ignored by git because it is generated data. The trained model is committed so deployment can start quickly.

## Deploy On Streamlit Community Cloud

1. Push this repository to GitHub.
2. Create a new app in Streamlit Community Cloud.
3. Select this repo and use `app.py` as the entry point.
4. Add this secret in the Streamlit app settings:

```toml
TMDB_API_KEY = "your_tmdb_api_key"
```

5. Deploy.

## Data Note

The included MovieLens dataset is the small development dataset from GroupLens. Review the license and usage terms in `ml-latest-small/README.txt` before using this project beyond personal or educational work.
