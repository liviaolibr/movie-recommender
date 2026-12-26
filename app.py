"""Interface web do recomendador. Execute com: streamlit run app.py"""

import re

import pandas as pd
import streamlit as st

from src.data_loader import (
    NO_GENRE,
    build_catalog,
    build_user_movie_matrix,
    load_movies,
    load_ratings,
    merge_data,
)
from src.recommender import recommend

DEFAULT_MOVIE = "Toy Story (1995)"
TOP_N = 5

st.set_page_config(page_title="Recomendador de filmes", page_icon="🎬", layout="centered")


# --- Dados em cache -----------------------------------------------------------------
# O Streamlit reexecuta este arquivo a cada interação. Com o cache, os CSVs são lidos e a
# matriz é montada uma única vez. A matriz fica em uma função separada porque o cache_data
# devolve uma cópia a cada chamada, e só vale copiá-la quando há uma busca nova.


@st.cache_data(show_spinner="Carregando avaliações...")
def get_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    movies = load_movies()
    merged = merge_data(movies, load_ratings())
    return build_catalog(movies, merged), merged


@st.cache_data(show_spinner="Montando a matriz usuário × filme...")
def get_matrix() -> pd.DataFrame:
    _, merged = get_data()
    return build_user_movie_matrix(merged)


@st.cache_data(show_spinner=False)
def get_catalog_and_summary() -> tuple[pd.DataFrame, dict[str, int]]:
    catalog, merged = get_data()
    summary = {
        "Filmes": len(catalog),
        "Usuários": merged["userId"].nunique(),
        "Avaliações": len(merged),
    }
    return catalog, summary


@st.cache_data(show_spinner=False, max_entries=500)
def get_recommendations(movie_id: int, min_ratings: int) -> pd.DataFrame:
    catalog, _ = get_catalog_and_summary()
    return recommend(get_matrix(), catalog, movie_id, min_ratings, TOP_N)


# --- Formatação ---------------------------------------------------------------------


def escape_md(text: str) -> str:
    """Evita que títulos como "$9.99" ou "M*A*S*H" sejam lidos como Markdown."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!$~|:<>])", r"\\\1", text)


def format_int(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def format_decimal(value: float) -> str:
    return f"{value:.1f}".replace(".", ",")


def format_stats(movie: pd.Series) -> str:
    if movie["n_ratings"] == 0:
        return "Sem avaliações"
    noun = "avaliação" if movie["n_ratings"] == 1 else "avaliações"
    return f"★ {format_decimal(movie['mean_rating'])} · {format_int(movie['n_ratings'])} {noun}"


def show_card(rank: int, movie: pd.Series) -> None:
    """Mostra uma recomendação: posição, dados do filme e barra de similaridade."""
    with st.container(border=True):
        rank_col, info_col, score_col = st.columns([1, 6, 4], vertical_alignment="center")
        rank_col.markdown(f"### :primary[\\#{rank}]")
        with info_col:
            st.markdown(f"**{escape_md(movie['title'])}**")
            st.caption(escape_md(movie["genres"]))
        with score_col:
            percent = format_decimal(movie["similarity"] * 100)
            st.progress(float(movie["similarity"]), text=f"**{percent}%** similar")
            st.caption(format_stats(movie))


# --- Página -------------------------------------------------------------------------

try:
    catalog, summary = get_catalog_and_summary()
except FileNotFoundError as error:
    st.error(
        f"Arquivo não encontrado: `{error.filename}`. Baixe o ml-latest-small em "
        "https://grouplens.org/datasets/movielens/ e copie `movies.csv` e `ratings.csv` "
        "para a pasta `data/`."
    )
    st.stop()

with st.sidebar:
    min_ratings = st.slider(
        "Mínimo de avaliações",
        min_value=10,
        max_value=100,
        value=30,
        help="Só recomenda filmes com pelo menos esta quantidade de avaliações.",
    )
    st.divider()
    st.subheader("Dados")
    for name, total in summary.items():
        st.metric(name, format_int(total))

st.title("Recomendador de filmes")
st.write("Escolha um filme de que você gosta e veja os 5 mais parecidos em gênero e público.")

# As opções são os IDs (chave única); format_func mostra o título correspondente.
movie_ids = catalog["label"].sort_values().index.tolist()
default_ids = catalog.index[catalog["title"] == DEFAULT_MOVIE]
selected_id = st.selectbox(
    "Filme",
    options=movie_ids,
    index=movie_ids.index(default_ids[0]) if len(default_ids) else 0,
    format_func=catalog["label"].to_dict().get,
    help="Clique e digite parte do título para buscar.",
)

selected = catalog.loc[selected_id]
st.caption(f"{escape_md(selected['genres'])} · {format_stats(selected)}")

recommendations = get_recommendations(selected_id, min_ratings)

# Os avisos são exclusivos: mostramos só o mais relevante para a situação.
if recommendations.empty and selected["n_ratings"] == 0:
    st.warning("Este filme não tem dados suficientes para a comparação. Escolha outro.")
elif len(recommendations) < TOP_N:
    st.warning(
        f"Só {len(recommendations)} de {TOP_N} recomendações com o filtro atual. "
        "Reduza o mínimo de avaliações na barra lateral."
    )
elif selected["n_ratings"] == 0:
    st.info("Ninguém avaliou este filme ainda: a comparação usa só os gêneros.")
elif selected["genres"] == NO_GENRE:
    st.info("Este filme não tem gênero informado: a comparação usa só o público.")
elif selected["n_ratings"] < min_ratings:
    st.info("Este filme tem poucas avaliações: a parte do público no score é menos confiável.")

if not recommendations.empty:
    st.subheader("Filmes mais parecidos")
    for position, (_, movie) in enumerate(recommendations.iterrows(), start=1):
        show_card(position, movie)
