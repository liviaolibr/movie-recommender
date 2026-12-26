"""Carregamento e limpeza do MovieLens e criação da matriz usuário × filme."""

from pathlib import Path

import pandas as pd

# Caminho relativo a este arquivo: funciona de qualquer pasta em que o app for iniciado.
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Texto exibido quando o MovieLens não informa o gênero do filme.
NO_GENRE = "Gênero não informado"


def load_movies(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Lê movies.csv e devolve movieId, title, genres e label (nome único para a busca)."""
    movies = pd.read_csv(data_dir / "movies.csv", usecols=["movieId", "title", "genres"])
    movies = movies.dropna(subset=["movieId", "title"]).drop_duplicates("movieId")
    movies["title"] = movies["title"].str.strip()

    # O CSV separa os gêneros com "|"; trocamos por vírgula para facilitar a leitura.
    movies["genres"] = (
        movies["genres"]
        .fillna("(no genres listed)")
        .replace("(no genres listed)", NO_GENRE)
        .str.replace("|", ", ", regex=False)
    )

    # Há filmes diferentes com título idêntico (ex.: "Emma (1996)"). Por isso o projeto
    # usa movieId como chave, e aqui diferenciamos os repetidos apenas na exibição.
    repeated = movies["title"].duplicated(keep=False)
    movies["label"] = movies["title"].where(
        ~repeated, movies["title"] + " [ID " + movies["movieId"].astype(str) + "]"
    )
    return movies.reset_index(drop=True)


def load_ratings(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Lê ratings.csv e mantém só avaliações válidas, uma por usuário e filme."""
    ratings = pd.read_csv(data_dir / "ratings.csv")
    ratings = ratings.dropna(subset=["userId", "movieId", "rating"])

    # A escala do MovieLens vai de 0,5 a 5. Uma nota 0 seria confundida com
    # "não avaliou" no cálculo do cosseno, então valores fora da escala são descartados.
    ratings = ratings[ratings["rating"].between(0.5, 5)]

    # Se alguém avaliou o mesmo filme duas vezes, vale a opinião mais recente.
    return ratings.sort_values("timestamp").drop_duplicates(["userId", "movieId"], keep="last")


def merge_data(movies: pd.DataFrame, ratings: pd.DataFrame) -> pd.DataFrame:
    """Junta cada avaliação aos dados do filme."""
    # how="inner" descarta avaliações de filmes ausentes do catálogo: sem título,
    # eles não poderiam ser exibidos como recomendação.
    return ratings.merge(movies, on="movieId", how="inner")


def build_catalog(movies: pd.DataFrame, merged: pd.DataFrame) -> pd.DataFrame:
    """Devolve os filmes (índice = movieId) com nota média e total de avaliações."""
    stats = merged.groupby("movieId")["rating"].agg(mean_rating="mean", n_ratings="count")

    # join é um left join: filmes nunca avaliados continuam no catálogo, com contagem 0.
    catalog = movies.set_index("movieId").join(stats)
    catalog["n_ratings"] = catalog["n_ratings"].fillna(0).astype(int)
    return catalog


def build_user_movie_matrix(merged: pd.DataFrame) -> pd.DataFrame:
    """Cria a matriz em que linha = usuário, coluna = filme e célula = nota."""
    # pivot_table transforma a lista de avaliações em tabela: cada filme vira uma coluna
    # de notas, ou seja, um vetor que pode ser comparado com o de outro filme.
    # As células vazias (NaN) indicam que o usuário não avaliou o filme.
    matrix = merged.pivot_table(index="userId", columns="movieId", values="rating")

    # float32 ocupa metade da memória de float64 e sobra precisão para notas de 0,5 a 5.
    return matrix.astype("float32")
