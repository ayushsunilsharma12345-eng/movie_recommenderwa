"""Interactive dashboard:  streamlit run app/streamlit_app.py   (after `make train`)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))  # lets the app run without `pip install -e .`

import streamlit as st  # noqa: E402

from movierec.recommender import Recommender  # noqa: E402

st.set_page_config(page_title="Movie Recommendation Engine", page_icon="🎬", layout="wide")

MODEL_LABELS = {
    "knn_pop": "Item-kNN (cosine) + popularity prior",
    "knn": "Item-kNN (cosine), pure collaborative",
    "mf_pop": "Matrix factorization + popularity prior",
    "mf": "Matrix factorization, pure collaborative",
    "popularity": "Popularity baseline",
}


@st.cache_resource(show_spinner="Loading model…")
def load_recommender() -> Recommender:
    return Recommender.load(ROOT / "artifacts" / "model.pt")


def load_metrics() -> dict | None:
    path = ROOT / "results" / "metrics.json"
    return json.loads(path.read_text()) if path.exists() else None


def rec_table(recs):
    return [
        {"Title": r.title, "Genres": r.genres.replace("|", " · "), "Predicted rating": round(r.predicted_rating, 2),
         "Because you rated": ", ".join(r.because) or "-"}
        for r in recs
    ]


if not (ROOT / "artifacts" / "model.pt").exists():
    import os
    import subprocess
    with st.spinner("First-time setup: downloading MovieLens and training model (takes ~1 minute)…"):
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
        subprocess.run([sys.executable, "scripts/download_movielens.py"], cwd=ROOT, check=True)
        subprocess.run([sys.executable, "-m", "movierec.evaluate", "--data-dir", "data/ml-latest-small"], cwd=ROOT, env=env, check=True)
        subprocess.run([sys.executable, "-m", "movierec.train", "--data-dir", "data/ml-latest-small"], cwd=ROOT, env=env, check=True)

rec = load_recommender()
stats = rec.art["stats"]

st.title("🎬 Movie Recommendation Engine")
st.caption(f"Dataset: {stats['dataset']} · {stats['ratings']:,} ratings · {stats['users']:,} users · {stats['movies']:,} movies")
if stats["dataset"].startswith("synthetic"):
    st.warning("Running on SYNTHETIC demo data - not real movie preferences.")

with st.sidebar:
    st.header("Settings")
    available = [m for m in MODEL_LABELS if m in rec.models]
    model = st.selectbox("Ranking model", available, format_func=MODEL_LABELS.get)
    k = st.slider("Recommendations", 5, 25, 10)

tab_user, tab_new, tab_similar, tab_perf, tab_data = st.tabs(["For an existing user", "New user", "Similar movies", "Model performance", "Data"])

with tab_user:
    user_id = st.selectbox("User id", rec.user_ids)
    row = rec.R[rec.user_index[user_id]]
    favourites = row.topk(min(8, int((row > 0).sum()))).indices.tolist()
    with st.expander("Their highest-rated movies"):
        st.dataframe([{"Title": rec.titles[i], "Rating": float(row[i])} for i in favourites], use_container_width=True)
    ms = rec.time_request(user_id, k, model)
    st.dataframe(rec_table(rec.recommend_for_user(user_id, k, model)), use_container_width=True)
    st.caption(f"Top-{k} list generated in {ms:.1f} ms (single request, CPU).")

with tab_new:
    st.write("Rate a few movies you know and get recommendations (uses item-kNN, which works without retraining).")
    query = st.text_input("Search a title")
    options = rec.search_titles(query, 25) if query else rec.popular_movies(25)
    labels = {mid: title for mid, title in options}
    chosen = st.multiselect("Movies you have seen", list(labels), format_func=lambda m: labels.get(m, str(m)))
    ratings = {mid: st.slider(labels.get(mid, str(mid)), 0.5, 5.0, 4.0, 0.5, key=f"r{mid}") for mid in chosen}
    if st.button("Recommend", disabled=not ratings):
        st.dataframe(rec_table(rec.recommend_for_ratings(ratings, k)), use_container_width=True)

with tab_similar:
    options = rec.popular_movies(min(1500, rec.n_items))
    mid = st.selectbox("Pick a movie", [m for m, _ in options], format_func=dict(options).get)
    sims = rec.similar_movies(mid, k)
    st.dataframe([{"Title": t, "Genres": g.replace("|", " · "), "Cosine similarity": round(s, 3)} for _, t, g, s in sims], use_container_width=True)

with tab_perf:
    metrics = load_metrics()
    if not metrics:
        st.info("Run `make evaluate` to produce results/metrics.json.")
    else:
        if metrics.get("synthetic"):
            st.warning("These metrics come from synthetic data and are only a pipeline smoke test.")
        kk = metrics["config"]["eval"]["k"]
        rows = [{"Model": n, "RMSE": m["rmse"], f"Precision@{kk}": m[f"precision@{kk}"], f"Recall@{kk}": m[f"recall@{kk}"],
                 f"NDCG@{kk}": m[f"ndcg@{kk}"], "Coverage": m["coverage"], "Latency p50 (ms)": m["latency_ms"]["p50_ms"],
                 "Latency p95 (ms)": m["latency_ms"]["p95_ms"]} for n, m in metrics["models"].items()]
        st.dataframe(rows, use_container_width=True)
        c1, c2 = st.columns(2)
        c1.subheader(f"Precision@{kk} (higher is better)")
        c1.bar_chart({r["Model"]: r[f"Precision@{kk}"] for r in rows})
        c2.subheader("RMSE (lower is better)")
        c2.bar_chart({r["Model"]: r["RMSE"] for r in rows})
        st.caption(f"Global-mean baseline RMSE {metrics['baseline_global_mean_rmse']} · per-user hold-out · "
                   f"{metrics['split']['test_ratings']:,} test ratings · Polars preprocessing {metrics['dataset']['preprocess_seconds']} s")

with tab_data:
    c1, c2 = st.columns(2)
    c1.subheader("Rating distribution")
    c1.bar_chart({k_: v for k_, v in sorted(rec.art["rating_hist"].items(), key=lambda kv: float(kv[0]))})
    c2.subheader("Most common genres")
    c2.bar_chart(rec.art["genre_counts"])
    st.json({k_: v for k_, v in stats.items()})
