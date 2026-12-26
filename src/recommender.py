"""Recomendação híbrida: combina gêneros em comum (70%) e semelhança de público (30%).

Por que cosseno e não Pearson (corrwith) no público? Ele compara um filme com todos em uma só
operação e não gera NaN nem falsos 100% quando só 2 ou 3 pessoas avaliaram os dois filmes.
"""

import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from src.data_loader import NO_GENRE

RESULT_COLUMNS = ["title", "genres", "similarity", "mean_rating", "n_ratings"]

# O gênero define que tipo de filme aparece; o público ordena os filmes de gênero parecido.
GENRE_WEIGHT = 0.7
AUDIENCE_WEIGHT = 1 - GENRE_WEIGHT


def split_genres(genres: str) -> set[str]:
    """Converte "Comedy, Drama" em {"Comedy", "Drama"}; sem gênero, devolve conjunto vazio."""
    return set() if genres == NO_GENRE else set(genres.split(", "))


def genre_similarity(target: set[str], genres: pd.Series) -> pd.Series:
    """Índice de Jaccard: gêneros em comum ÷ total de gêneros diferentes dos dois filmes."""
    # Dividir pela união, e não só contar os gêneros em comum, evita favorecer filmes
    # marcados com muitos gêneros, que teriam algo em comum com quase todos.
    def jaccard(text: str) -> float:
        other = split_genres(text)
        return len(target & other) / len(target | other)

    return genres.map(jaccard)


def audience_similarity(matrix: pd.DataFrame, movie_id: int, candidates: pd.Index) -> pd.Series:
    """Cosseno entre as notas do filme escolhido e as de cada candidato."""
    # Caso de borda: um filme sem nenhuma avaliação não tem coluna na matriz.
    if movie_id not in matrix.columns:
        return pd.Series(0.0, index=candidates)

    # O cosseno não aceita NaN. Preencher com 0 faz quem não avaliou não somar nada ao
    # numerador. A transposta (.T) é necessária porque o scikit-learn compara linhas,
    # e queremos comparar filmes, que são as colunas da matriz.
    target_vector = matrix[[movie_id]].fillna(0).T
    candidate_vectors = matrix[candidates].fillna(0).T
    return pd.Series(cosine_similarity(target_vector, candidate_vectors)[0], index=candidates)


def recommend(
    matrix: pd.DataFrame,
    catalog: pd.DataFrame,
    movie_id: int,
    min_ratings: int = 30,
    top_n: int = 5,
) -> pd.DataFrame:
    """Devolve até top_n filmes similares a movie_id, do mais para o menos parecido.

    O resultado pode ter menos de top_n linhas (ou nenhuma) se poucos filmes passarem
    no filtro; cabe à interface avisar o usuário.
    """
    # Filtro de ruído: com poucas notas, a semelhança de público pode ser só coincidência.
    # Filtrar antes do cálculo também deixa a busca mais rápida.
    popular_ids = catalog.index[catalog["n_ratings"] >= min_ratings]
    candidates = matrix.columns.intersection(popular_ids).drop(movie_id, errors="ignore")
    if candidates.empty:
        return pd.DataFrame(columns=RESULT_COLUMNS)

    score = audience_similarity(matrix, movie_id, candidates)

    # Se o filme escolhido não tem gênero informado, vale só o público: com o peso normal,
    # nenhum candidato passaria de 30%, por falta de dados e não por falta de semelhança.
    target_genres = split_genres(catalog.at[movie_id, "genres"])
    if target_genres:
        by_genre = genre_similarity(target_genres, catalog.loc[candidates, "genres"])
        score = GENRE_WEIGHT * by_genre + AUDIENCE_WEIGHT * score

    # clip corrige arredondamentos como 1.0000001, que quebrariam a barra de progresso.
    result = catalog.loc[candidates].assign(similarity=score.clip(0, 1))

    # Score 0 significa nenhum gênero e nenhum usuário em comum: não há base para recomendar.
    result = result[result["similarity"] > 0]

    # Em caso de empate (comum quando só o gênero conta), o filme mais avaliado vem antes.
    result = result.sort_values(["similarity", "n_ratings"], ascending=False)
    return result.head(top_n)[RESULT_COLUMNS]
