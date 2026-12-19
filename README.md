# Film Index · Movie Recommender

[Open the live movie recommender](https://movie-recommender-shabbir.streamlit.app/)

Search the catalogue for a film you like, or select several favourites under **Personalized picks**. Choose how many recommendations to see and click **Find recommendations**. The app ranks films using TF-IDF features and cosine similarity, and uses TMDB for poster artwork.

## Run locally

From the repository root:

```sh
python -m pip install -r requirements.txt
python -m streamlit run src/streamlit_app.py
```

To enable TMDB poster searches, configure `TMDB_API_KEY` in Streamlit secrets. Recommendations also work without poster credentials.
