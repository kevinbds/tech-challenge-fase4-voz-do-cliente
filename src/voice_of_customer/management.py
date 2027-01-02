"""Cruza os temas com a entrega real e as categorias, para orientar a gestão.

Os números mostram o que aparece junto, não o que causa o quê.
"""

from statistics import NormalDist

import numpy as np
import pandas as pd

from voice_of_customer.evaluation.metrics import wilson
from voice_of_customer.topics.frequency import topic_frequency
from voice_of_customer.topics.taxonomy import TOPICS

COMPLAINTS = [code for code, topic in TOPICS.items() if topic.complaint]
DELIVERY = ["not_received", "late_delivery"]
PRODUCT = ["defect_or_quality", "wrong_item", "incomplete_order"]
MIN_COMMENTS = 300
PEAK = ("2017-11-01", "2018-03-31")  # compras dos meses com mais atraso
SUMMER_BEFORE = ("2017-01-01", "2017-03-31")  # os mesmos meses, um ano antes
SAME_DELAY = (4, 5)  # dias de atraso em que há muita gente que avaliou antes e depois de receber


def _flags(documents: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {code: [code in topics for topics in documents["topics"]] for code in TOPICS},
        index=documents.index,
    )


def _share(flag: pd.Series) -> dict:
    hits, total = int(flag.sum()), len(flag)
    if not total:
        return {"comments": 0, "total": 0}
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


def not_received_timing(documents: pd.DataFrame, flags: pd.DataFrame) -> dict[str, dict]:
    """Quem diz que não recebeu escreveu antes ou depois da entrega registrada?"""
    rows = documents[flags["not_received"] & (documents["delivery_status"] != "not_delivered")]
    return {
        status: {
            "comments": len(group),
            "after_deadline": int(group["written_after_deadline"].sum()),
            "after_delivery": int(group["written_after_delivery"].sum()),
            "after_delivery_several_items": int(
                (group["written_after_delivery"] & (group["item_count"] > 1)).sum()
            ),
        }
        for status, group in rows.groupby("delivery_status")
    }


def low_scores(
    documents: pd.DataFrame, reviews: pd.DataFrame, flags: pd.DataFrame
) -> dict[str, float]:
    """O que está por trás das notas 1 e 2."""
    on_time = flags[(documents["score"] <= 2) & (documents["delivery_status"] == "on_time")]
    flags = flags[documents["score"] <= 2]
    low = reviews[reviews["score"] <= 2]
    return {
        "reviews": len(low),
        "on_time": round(float((low["delivery_status"] == "on_time").mean()), 4),
        "comments": len(flags),
        "delivery_topics": round(float(flags[DELIVERY].any(axis=1).mean()), 4),
        "product_topics": round(float(flags[PRODUCT].any(axis=1).mean()), 4),
        "service_topic": round(float(flags["service_or_refund"].mean()), 4),
        "service_with_other_topic": round(
            float(flags.loc[flags["service_or_refund"], [*DELIVERY, *PRODUCT]].any(axis=1).mean()),
            4,
        ),
        "on_time_topics": {code: _share(on_time[code]) for code in COMPLAINTS},
    }


def _top_seller(group: pd.DataFrame, flag: pd.Series) -> dict:
    """Peso do maior vendedor na categoria, e a frequência do tema sem ele."""
    top = group["seller"] == group["seller"].value_counts().index[0]
    return {
        "top_seller": {"comments": int(flag[top].sum()), "total": int(top.sum())},
        "without_top_seller": _share(flag[~top]),
    }


def by_category(documents: pd.DataFrame, flags: pd.DataFrame) -> dict[str, dict]:
    """Categorias em que um tema de produto passa da média da base.

    São dezenas de comparações, e algumas passariam da média só por acaso. O método de
    Benjamini-Hochberg limita esses falsos destaques a cerca de 5% da lista.
    """
    rows = []
    for category, group in documents.groupby("category"):
        if len(group) < MIN_COMMENTS or category == "uncategorized":
            continue
        for topic in PRODUCT:
            average = flags[topic].mean()
            row = _share(flags.loc[group.index, topic])
            z = (row["share"] - average) / np.sqrt(average * (1 - average) / row["total"])
            seller = _top_seller(group, flags.loc[group.index, topic])
            p = NormalDist().cdf(-z)
            rows.append({"topic": topic, "category": category, **row, **seller, "p": p})
    rows.sort(key=lambda row: row["p"])
    passed = [i for i, row in enumerate(rows, 1) if row["p"] <= 0.05 * i / len(rows)]
    chosen = sorted(rows[: max(passed, default=0)], key=lambda row: -row["share"])
    return {
        topic: {
            "average": round(float(flags[topic].mean()), 4),
            "above_average": [
                {k: v for k, v in row.items() if k not in ("topic", "p")}
                for row in chosen
                if row["topic"] == topic
            ],
        }
        for topic in PRODUCT
    }


def late_by_state(reviews: pd.DataFrame) -> list[dict]:
    """Atraso real entre os pedidos entregues, com ou sem comentário."""
    delivered = reviews[reviews["delivery_status"] != "not_delivered"]
    rows = [
        {"state": state, **_share(group["delivery_status"] == "late")}
        for state, group in delivered.groupby("state")
        if len(group) >= MIN_COMMENTS
    ]
    return sorted(rows, key=lambda row: -row["share"])


def late_peak(reviews: pd.DataFrame) -> dict:
    """O atraso do Rio é de sempre ou de uma época? Compara com o resto do país."""
    delivered = reviews[reviews["delivery_status"] != "not_delivered"]
    late = delivered["delivery_status"] == "late"
    peak, rio = delivered["purchase_date"].between(*PEAK), delivered["state"] == "RJ"
    before = delivered["purchase_date"].between(*SUMMER_BEFORE)
    return {
        "from": PEAK[0],
        "to": PEAK[1],
        "rio_in_peak": _share(late[peak & rio]),
        "others_in_peak": _share(late[peak & ~rio]),
        "rio_outside": _share(late[~peak & rio]),
        "others_outside": _share(late[~peak & ~rio]),
        "rio_summer_before": _share(late[before & rio]),
        "others_summer_before": _share(late[before & ~rio]),
    }


def by_status(reviews: pd.DataFrame) -> dict[str, dict]:
    """Nota por situação da entrega. Nos atrasados, separa quem escreveu antes de receber."""

    def scores(rows: pd.DataFrame) -> dict:
        return {
            "reviews": len(rows),
            "mean_score": round(float(rows["score"].mean()), 2),
            "low_scores": round(float((rows["score"] <= 2).mean()), 4),
        }

    result = {status: scores(rows) for status, rows in reviews.groupby("delivery_status")}
    late = reviews[reviews["delivery_status"] == "late"]
    same = late[late["days_late"].between(*SAME_DELAY)]
    for name, rows in (
        ("late_before_arrival", late[~late["written_after_delivery"]]),
        ("late_after_arrival", late[late["written_after_delivery"]]),
        ("same_delay_before_arrival", same[~same["written_after_delivery"]]),
        ("same_delay_after_arrival", same[same["written_after_delivery"]]),
    ):
        if len(rows):
            result[name] = scores(rows)
    return result


def analyze(documents: pd.DataFrame, reviews: pd.DataFrame) -> dict:
    flags = _flags(documents)
    return {
        "topics": by_topic(documents, reviews, flags),
        "low_scores": low_scores(documents, reviews, flags),
        "delivery": by_delivery(documents, flags),
        "not_received_timing": not_received_timing(documents, flags),
        "categories": by_category(documents, flags),
        "late_by_state": late_by_state(reviews),
        "late_peak": late_peak(reviews),
        "scores_by_delivery": by_status(reviews),
    }
