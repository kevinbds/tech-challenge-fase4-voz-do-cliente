"""Conta os temas em todos os comentários que passam pelos filtros."""

import pandas as pd

from voice_of_customer.filters import NO_FILTERS, Filters
from voice_of_customer.topics.taxonomy import TOPICS


def add_topics(documents: pd.DataFrame, labels: dict[str, list[str]]) -> pd.DataFrame:
    """Cria a coluna "topics". Comentários iguais recebem os mesmos temas."""
    missing = set(documents["duplicate_key"]) - labels.keys()
    if missing:
        raise ValueError(f"{len(missing)} textos ainda sem tema. Rode: voc label")
    return documents.assign(topics=documents["duplicate_key"].map(labels))


def topic_frequency(
    documents: pd.DataFrame, reviews: pd.DataFrame, filters: Filters = NO_FILTERS
) -> pd.DataFrame:
    """Uma linha por tema, do mais ao menos comum.

    "share" é a parte dos comentários que cita o tema. "adjusted_share" corrige o fato de que
    clientes insatisfeitos escrevem mais: cada nota pesa conforme o total de avaliações com ela,
    com ou sem texto. A conta supõe que quem não escreveu diria o mesmo que quem escreveu e deu
    a mesma nota.
    """
    selected = documents[filters.mask(documents)]
    if selected.empty:
        return pd.DataFrame(columns=["topic", "comments", "share", "adjusted_share"])
    flags = pd.DataFrame(
        {code: [code in topics for topics in selected["topics"]] for code in TOPICS},
        index=selected.index,
    )
    all_reviews = reviews[filters.mask(reviews)]["score"].value_counts()
    by_score = flags.groupby(selected["score"]).mean()
    weights = all_reviews.reindex(by_score.index)
    table = pd.DataFrame(
        {
            "comments": flags.sum(),
            "share": flags.mean(),
            "adjusted_share": by_score.mul(weights / weights.sum(), axis=0).sum(),
        }
    )
    table = table[table["comments"] > 0].sort_values("comments", ascending=False, kind="stable")
    return table.rename_axis("topic").reset_index()
