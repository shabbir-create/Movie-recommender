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
[data-testid="stMainBlockContainer"] { max-width: 1320px; padding: 3.5rem clamp(18px,4vw,60px) 4rem; }
.fx-brand { display:flex; align-items:center; gap:10px; font:750 20px/1 system-ui;
    letter-spacing:-.06em; padding:0 0 14px; color:#f4f4fc; }
.fx-icon { width:29px; height:25px; border-radius:5px; background:repeating-linear-gradient(
    118deg,#b4a3ff 0 5px,transparent 5px 8px); transform:skew(-9deg); }
.fx-total { margin-left:auto; color:#b6b9c9; font:500 13px system-ui; letter-spacing:0; }
.fx-hero { position:relative; isolation:isolate; overflow:hidden; border-radius:18px;
    min-height:clamp(270px,32vw,420px); display:flex; align-items:flex-end; padding:clamp(24px,5vw,68px);
    background:radial-gradient(ellipse at 80% 45%,#566483,#202d45 44%,#131727 82%); color:#fff; }
.fx-hero img { position:absolute; inset:0; width:100%; height:100%; object-fit:cover; object-position:50% 42%; z-index:-2; }
.fx-hero:after { content:""; position:absolute; inset:0; z-index:-1; background:linear-gradient(90deg,
    rgba(10,12,24,.91),rgba(13,16,27,.57) 48%,transparent 82%),linear-gradient(0deg,#10121bd9,transparent 66%); }
.fx-kicker { margin:0 0 10px; color:#d4caff; font:700 11px system-ui; letter-spacing:.17em; text-transform:uppercase; }
.fx-hero h1 { color:white; font:750 clamp(2.8rem,6.5vw,6rem)/1.03 system-ui; letter-spacing:-.065em; padding:0;
    margin:0 0 .65rem; overflow-wrap:anywhere; }
.fx-meta { color:#ececf3; font:500 clamp(.85rem,1.4vw,1rem)/1.6 system-ui; margin:0; }
.fx-intro { color:#eff0f8; max-width:45ch; margin:14px 0 0; font-size:1rem; line-height:1.5; }
[data-testid="stRadio"] [role="radiogroup"] {gap:.5rem;}
[data-testid="stRadio"] [role="radiogroup"] label {border:1px solid #505268; border-radius:2rem; padding:.25rem .85rem; margin:0;}
[data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) {background:#332e4b; border-color:#b3a0ff; color:#fff;}
.fx-section { margin:1.5rem 0 0; }
.fx-section h2 { font:700 clamp(1.5rem,3vw,2.2rem)/1.15 system-ui; letter-spacing:-.045em; margin:0; padding:0; }
.fx-section p { color:#b5b8ca; margin:.45rem 0 .15rem; }
.fi-wall { display:grid; grid-template-columns:repeat(auto-fill,minmax(min(170px,100%),1fr)); gap:22px 16px; }
.fi-card { min-width:0; }
.fi-art { width:100%; display:grid; place-items:center; aspect-ratio:2/3; object-fit:cover; border-radius:10px;
    background:radial-gradient(ellipse at 75% 16%,#605783,transparent 48%),linear-gradient(145deg,#292744,#141724);
    color:#c5baff; font:italic 3rem Georgia; }
.fi-copy h3 { margin:10px 0 4px; padding:0; font:650 1rem/1.25 system-ui; }
.fi-copy p { color:#b5b8ca; margin:0; font-size:.81rem; }
@media(max-width:640px) {
  .fi-wall {grid-template-columns:repeat(2,minmax(0,1fr)); gap:18px 12px;}
  .fx-hero {min-height:270px; padding:22px;}
  .fx-hero img {object-position:58% center;}
}
</style>
""")

# TMDB artwork for the opening spotlight and frequently selected films.
TMDB_IMAGES = "https://image.tmdb.org/t/p"
SPOTLIGHT_BACKDROP = f"{TMDB_IMAGES}/w1280/xJHokMbljvjADYdit5fK5VQsXEG.jpg"
POSTERS = {
    ("Interstellar", 2014): "/gEU2QniE6E77NI6lCU6MxlNBvIx2.jpg",
    ("Inception", 2010): "/oYuLEt3zVCKq57qu2F8dT7NIa6f.jpg",
    ("The Dark Knight", 2008): "/qJ2tW6WMUDux911r6m7haRef0WH.jpg",
}
@st.cache_data(ttl=86400, show_spinner=False)
def poster_url(title, year):
    if (title, year) in POSTERS:
        return TMDB_IMAGES + "/w342" + POSTERS[title, year]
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
    section("Recommended for you", f"{len(results)} films ranked by similarity to your selection.")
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

def section(title, description):
    st.html(f'<header class="fx-section"><h2>{escape(title)}</h2>'
            f'<p>{escape(description)}</p></header>')


st.html(f'<div class="fx-brand"><span class="fx-icon" aria-hidden="true"></span>'
        f'Film Index<span class="fx-total">{len(titles):,} films</span></div>')

featured = "Interstellar" if "Interstellar" in titles else titles[0]
row = model.movies_df.loc[model.movies_df[model.title_column] == featured].iloc[0]
year = pd.to_numeric(row.get("year"), errors="coerce")
year = int(year) if pd.notna(year) else None
spotlight = featured == "Interstellar" and year == 2014
image = SPOTLIGHT_BACKDROP if spotlight else poster_url(featured, year)
visual = f'<img src="{escape(image)}" alt="">' if image else ""
genres = row.get("genres")
meta = " · ".join(filter(None, [str(year) if year else "", str(genres).title() if pd.notna(genres) else ""]))
synopsis = ('<p class="fx-intro">A pilot leaves his family on a dying Earth to search '
            'for a future beyond our solar system.</p>' if spotlight else "")
st.html(f'<section class="fx-hero">{visual}<div><p class="fx-kicker">Film spotlight</p>'
        f'<h1>{escape(featured)}</h1><p class="fx-meta">{escape(meta)}</p>{synopsis}</div></section>')

section("Find your next film", "Start with one favourite, or combine a few for a more personal selection.")
mode = st.radio("Discovery mode", ["Similar films", "Personalized picks"], horizontal=True)
with st.container(border=True):
    picker, limit = st.columns([3, 1])
    with picker:
        if mode == "Similar films":
            selected = st.selectbox("Find a film", titles, index=titles.index(featured))
            seeds = (selected,)
        else:
            seeds = tuple(st.multiselect("Films you enjoyed", titles, placeholder="Search the catalogue"))
    with limit:
        count = st.number_input("Number of films", min_value=1, max_value=20, value=10)
    submitted = st.button("Find recommendations", type="primary", disabled=not seeds)

query = (mode, seeds, count)
if submitted:
    st.session_state.last_search = query

if st.session_state.get("last_search") == query:
    with st.spinner("Finding your films…"):
        results = (model.recommend_similar(seeds[0], count) if mode == "Similar films"
                   else model.recommend_for_user(seeds, count))
        show_results(results)
else:
    picks = ["Inception", "The Dark Knight", "Avatar", "The Grand Budapest Hotel", "Spirited Away", "Gladiator"]
    collection = [title for title in picks if title in titles]
    if collection:
        section("Editor's shelf", "Six starting points across genres." if len(collection) == 6
                else "Starting points across genres.")
        shelf = []
        for title in collection:
            film = model.movies_df.loc[model.movies_df[model.title_column] == title].iloc[0]
            release = pd.to_numeric(film.get("year"), errors="coerce")
            release = int(release) if pd.notna(release) else None
            shelf.append(f'<article class="fi-card">{artwork(title, release)}'
                         f'<div class="fi-copy"><h3>{escape(title)}</h3><p>{release or ""}</p></div></article>')
        st.html('<div class="fi-wall">' + "".join(shelf) + '</div>')
