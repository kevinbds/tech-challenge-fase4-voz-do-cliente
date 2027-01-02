"""Cruza os temas com a entrega real e as categorias, para orientar a gestão.

Os números mostram o que aparece junto, não o que causa o quê.
"""

import numpy as np
import pandas as pd

from voice_of_customer.topics.frequency import topic_frequency
from voice_of_customer.topics.taxonomy import TOPICS

COMPLAINTS = [code for code, topic in TOPICS.items() if topic.complaint]
PRODUCT = ["defect_or_quality", "wrong_item", "incomplete_order"]
MIN_COMMENTS = 300


def wilson(hits: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Intervalo de 95% para uma proporção."""
    share = hits / total
    center = (share + z**2 / (2 * total)) / (1 + z**2 / total)
    margin = z * np.sqrt(share * (1 - share) / total + z**2 / (4 * total**2)) / (1 + z**2 / total)
    return round(float(center - margin), 4), round(float(center + margin), 4)


def _flags(documents: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {code: [code in topics for topics in documents["topics"]] for code in TOPICS},
        index=documents.index,
    )


def _share(flag: pd.Series) -> dict:
    hits, total = int(flag.sum()), len(flag)
    low, high = wilson(hits, total)
    return {
        "comments": hits,
        "total": total,
        "share": round(hits / total, 4),
        "low": low,
        "high": high,
    }


def by_topic(documents: pd.DataFrame, reviews: pd.DataFrame, flags: pd.DataFrame) -> list[dict]:
    """Frequência de cada tema, nota média de quem o cita e peso entre as notas 1 e 2."""
    table = topic_frequency(documents, reviews).set_index("topic")
    unhappy = documents["score"] <= 2
    return [
        {
            "topic": code,
            "label": TOPICS[code].label,
            **_share(flags[code]),
            "adjusted_share": round(table.loc[code, "adjusted_share"], 4),
            "mean_score": round(documents.loc[flags[code], "score"].mean(), 2),
            "share_of_low_scores": round(flags.loc[unhappy, code].mean(), 4),
        }
        for code in table.index
    ]


def by_delivery(documents: pd.DataFrame, flags: pd.DataFrame) -> dict[str, dict]:
    """O que os clientes contam, conforme o que o sistema registrou da entrega."""
    return {
        status: {
            "comments": len(rows),
            "mean_score": round(rows["score"].mean(), 2),
            **{code: _share(flags.loc[rows.index, code]) for code in COMPLAINTS},
        }
        for status, rows in documents.groupby("delivery_status")
    }


def by_category(documents: pd.DataFrame, flags: pd.DataFrame, topic: str) -> list[dict]:
    """Categorias em que o tema passa da média da base, já descontada a margem de erro."""
    average = flags[topic].mean()
    rows = [
        {"category": category, **_share(flags.loc[group.index, topic])}
        for category, group in documents.groupby("category")
        if len(group) >= MIN_COMMENTS and category != "uncategorized"
    ]
    rows = [row for row in rows if row["low"] > average]
    return sorted(rows, key=lambda row: -row["share"])


def late_by_state(reviews: pd.DataFrame) -> list[dict]:
    """Atraso real entre os pedidos entregues, com ou sem comentário."""
    delivered = reviews[reviews["delivery_status"] != "not_delivered"]
    rows = [
        {"state": state, **_share(group["delivery_status"] == "late")}
        for state, group in delivered.groupby("state")
        if len(group) >= MIN_COMMENTS
    ]
    return sorted(rows, key=lambda row: -row["share"])


def analyze(documents: pd.DataFrame, reviews: pd.DataFrame) -> dict:
    flags = _flags(documents)
    return {
        "topics": by_topic(documents, reviews, flags),
        "delivery": by_delivery(documents, flags),
        "categories": {
            topic: {
                "average": round(flags[topic].mean(), 4),
                "above_average": by_category(documents, flags, topic),
            }
            for topic in PRODUCT
        },
        "late_by_state": late_by_state(reviews),
        "late_reviews": {
            status: {"reviews": len(rows), "mean_score": round(rows["score"].mean(), 2)}
            for status, rows in reviews.groupby("delivery_status")
        },
    }
