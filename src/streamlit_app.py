from html import escape
import re

import pandas as pd
import requests
import streamlit as st

from recommender import MovieRecommender


st.set_page_config(page_title="Film Index · Movie Recommender", page_icon="🎞️",
                   layout="wide", initial_sidebar_state="collapsed")

st.html("""
<style>
.fi-mast, .fi-focus, .fi-wall { font-family: system-ui, sans-serif; }
.fi-mast { background: #142625; color: #fff4dd; border-top: 5px solid #e3aa61;
    padding: clamp(1.4rem, 4vw, 3.4rem); margin-bottom: 1.2rem; }
.fi-mast h1 { color: inherit; font: 500 clamp(3.4rem, 8vw, 7rem)/1 Georgia, serif;
    letter-spacing: -.055em; padding: 0; margin: 0; }
.fi-mast p { color: #e9d7b9; margin: .85rem 0 0; }
.fi-focus { display: flex; gap: 1.2rem; align-items: center; margin: .5rem 0;
    padding: 1rem; background: #203332; color: #fff4dd; border-radius: .6rem; }
.fi-focus h2, .fi-card h3 { font-family: Georgia, serif; color: inherit;
    line-height: 1.15; margin: 0; padding: 0; overflow-wrap: anywhere; }
.fi-focus p, .fi-card p { color: #e4cbaa; font-size: .85rem; margin: .4rem 0 0; }
.fi-wall { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(145px, 100%), 1fr));
    gap: 1rem; }
.fi-card { background: #203332; color: #fff4dd; border-radius: .6rem;
    overflow: hidden; max-width: 250px; }
.fi-copy { padding: .85rem; }
.fi-card h3 { font-size: 1.18rem; }
.fi-art { display: grid; aspect-ratio: 2 / 3; place-items: center; width: 100%;
    background: repeating-linear-gradient(135deg,#304847 0 12px,#344d4b 12px 24px);
    color: #f1d2a4; font: italic 2rem Georgia,serif; object-fit: cover; }
.fi-focus .fi-art { width: clamp(66px, 10vw, 98px); flex: none; border-radius: .25rem; }
</style>
<header class="fi-mast"><h1>Film Index</h1>
<p>Find your next watch from the films you already love.</p></header>
""")


@st.cache_data(ttl=86400, show_spinner=False)
def poster_url(title, year):
    try:
        key = st.secrets.get("TMDB_API_KEY")
    except FileNotFoundError:
        return None
    if not key:
        return None
    params = {"api_key": key, "query": re.sub(r"\s*\(\d{4}\)\s*$", "", title).strip()}
    if year:
        params["year"] = year
    try:
        response = requests.get("https://api.themoviedb.org/3/search/movie",
                                params=params, timeout=3)
        response.raise_for_status()
        for movie in response.json().get("results", []):
            path = movie.get("poster_path")
            if path:
                return f"https://image.tmdb.org/t/p/w342{path}"
    except (requests.RequestException, ValueError):
        pass
    return None


def artwork(title, year):
    url = poster_url(title, year)
    if url:
        return f'<img class="fi-art" src="{escape(url)}" alt="" loading="lazy">'
    return f'<span class="fi-art" aria-hidden="true">{escape(title[:1].upper())}</span>'


def show_results(results):
    if not results:
        st.info("There are no other films in this catalogue to recommend.")
        return
    st.subheader("Recommended for you")
    cards = []
    for film in results:
        year = f"{film.year} · " if film.year is not None else ""
        cards.append(f'<article class="fi-card">{artwork(film.title, film.year)}'
                     f'<div class="fi-copy"><h3>{escape(film.title)}</h3>'
                     f'<p>{year}Similarity {film.score:.4f}</p></div></article>')
    st.html('<div class="fi-wall">' + "".join(cards) + '</div>')


def fit_model(path):
    model = MovieRecommender()
    model.fit(pd.read_csv(path))
    return model


@st.cache_resource(show_spinner="Opening the film catalogue…")
def default_model():
    return fit_model("data/movies_tmdb_clean.csv")


with st.sidebar:
    st.header("Model settings")
    data_path = st.text_input("Dataset", "data/movies_tmdb_clean.csv")
    model_path = st.text_input("Model path", "models/movie_recommender.joblib")
    train = st.button("Train and save")
    load = st.button("Load model")
    if train or load:
        try:
            if train:
                model = fit_model(data_path)
                model.save(model_path)
            else:
                model = MovieRecommender.load(model_path)
        except (OSError, ValueError, EOFError) as error:
            st.error(str(error))
        else:
            st.session_state.recommender = model
            st.session_state.pop("last_search", None)
            st.success("Model ready.")

model = st.session_state.get("recommender") or default_model()
titles = model.available_titles()
if not titles:
    st.info("Load a catalogue with at least one film to get started.")
    st.stop()

mode = st.radio("Discovery mode", ["Similar films", "Personalized picks"], horizontal=True)
if mode == "Similar films":
    selected = st.selectbox("Find a film", titles)
    row = model.movies_df.loc[model.movies_df[model.title_column] == selected].iloc[0]
    year = pd.to_numeric(row.get("year"), errors="coerce")
    year = int(year) if pd.notna(year) else None
    metadata = [str(year)] if year else []
    for column in ["genres", "director"]:
        value = row.get(column)
        if pd.notna(value) and str(value).strip():
            prefix = "Directed by " if column == "director" else ""
            metadata.append(prefix + str(value).replace("|", " · ").title())
    st.html(f'<section class="fi-focus">{artwork(selected, year)}<div>'
            f'<h2>{escape(selected)}</h2><p>{escape(" · ".join(metadata))}</p></div></section>')
    seeds = (selected,)
else:
    seeds = tuple(st.multiselect("Which films did you enjoy?", titles,
                                 placeholder="Search for one or more films"))
count = st.slider("Number of recommendations", 1, 20, 10)
query = (mode, seeds, count)
if st.button("Find recommendations", type="primary", disabled=not seeds):
    st.session_state.last_search = query

if st.session_state.get("last_search") == query:
    with st.spinner("Finding your films…"):
        results = (model.recommend_similar(seeds[0], count) if mode == "Similar films"
                   else model.recommend_for_user(seeds, count))
        show_results(results)
