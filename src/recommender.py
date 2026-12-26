"""Recomendação item-item: encontra filmes avaliados de forma parecida pelos usuários.

Por que cosseno e não Pearson (corrwith)? Ele compara um filme com todos em uma só operação
e não gera NaN nem falsos 100% quando só 2 ou 3 pessoas avaliaram os dois filmes.
"""

import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

RESULT_COLUMNS = ["title", "genres", "similarity", "mean_rating", "n_ratings"]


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
    # Caso de borda: um filme sem nenhuma avaliação não tem coluna na matriz.
    if movie_id not in matrix.columns:
        return pd.DataFrame(columns=RESULT_COLUMNS)

    # Filtro de ruído: com poucas notas, a semelhança pode ser só coincidência.
    # Filtrar antes do cálculo também deixa a busca mais rápida.
    popular_ids = catalog.index[catalog["n_ratings"] >= min_ratings]
    candidates = matrix.columns.intersection(popular_ids).drop(movie_id, errors="ignore")
    if candidates.empty:
        return pd.DataFrame(columns=RESULT_COLUMNS)

    # O cosseno não aceita NaN. Preencher com 0 faz quem não avaliou não somar nada ao
    # numerador. A transposta (.T) é necessária porque o scikit-learn compara linhas,
    # e queremos comparar filmes, que são as colunas da matriz.
    target_vector = matrix[[movie_id]].fillna(0).T
    candidate_vectors = matrix[candidates].fillna(0).T
    scores = cosine_similarity(target_vector, candidate_vectors)[0]

    # clip corrige arredondamentos como 1.0000001, que quebrariam a barra de progresso.
    similarity = pd.Series(scores, index=candidates, name="similarity").clip(0, 1)

    # Score 0 significa nenhum usuário em comum: não há base para recomendar.
    top = similarity[similarity > 0].nlargest(top_n)

    # O join recupera título, gêneros e estatísticas e preserva a ordem do ranking.
    return top.to_frame().join(catalog)[RESULT_COLUMNS]
