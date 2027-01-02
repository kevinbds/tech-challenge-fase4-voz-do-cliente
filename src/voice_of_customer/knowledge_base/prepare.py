"""Transforma as tabelas da Olist em documentos: uma avaliação com texto por documento."""

import re
import unicodedata
from pathlib import Path

import pandas as pd

UNCATEGORIZED = "uncategorized"
_LETTER = re.compile(r"[^\W\d_]")
_INVALID = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufffd]")


def clean(text: str) -> str:
    """Normaliza espaços e caracteres inválidos. Acentos, negações e caixa são preservados."""
    text = _INVALID.sub(" ", unicodedata.normalize("NFC", text))
    return re.sub(r"\s+", " ", text).strip()


def duplicate_key(text: str) -> str:
    """Forma usada só para reconhecer comentários iguais ("Muito bom!" e "muito bom")."""
    return re.sub(r"[\W_]+", " ", text.lower()).strip()


def join_text(title: str, message: str) -> str:
    """Une título e mensagem. Campo sem nenhuma letra, como o título "10", é descartado."""
    title, message = (t if _LETTER.search(t) else "" for t in (clean(title), clean(message)))
    if title and message and duplicate_key(title) not in duplicate_key(message):
        return f"{title.rstrip('.')}. {message}"
    return message or title


def _read(raw: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(raw / f"olist_{name}_dataset.csv", dtype=str, keep_default_na=False)


def main_item(items: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    """Categoria e vendedor do item mais caro de cada pedido."""
    table = items.merge(
        products[["product_id", "product_category_name"]], on="product_id", how="left"
    )
    table["price"] = table["price"].astype(float)
    table = table.sort_values(["order_id", "price", "order_item_id"], ascending=[True, False, True])
    first = table.drop_duplicates("order_id").set_index("order_id")
    category = first["product_category_name"].fillna("").replace("", UNCATEGORIZED)
    return pd.DataFrame({"category": category, "seller": first["seller_id"]})


def build_orders(raw: Path) -> pd.DataFrame:
    """Uma linha por pedido, com os metadados usados em filtros e análises."""
    orders = _read(raw, "orders").merge(
        _read(raw, "customers")[["customer_id", "customer_state"]],
        on="customer_id",
        how="left",
        validate="one_to_one",
    )
    delivered_at = pd.to_datetime(orders["order_delivered_customer_date"], errors="coerce")
    delivered = delivered_at.dt.normalize()
    estimated = pd.to_datetime(orders["order_estimated_delivery_date"]).dt.normalize()
    delay = (delivered - estimated).dt.days
    status = pd.Series("on_time", index=orders.index)
    status[delay > 0] = "late"
    status[delivered.isna()] = "not_delivered"
    items = _read(raw, "order_items")
    main = main_item(items, _read(raw, "products"))
    item_count = orders["order_id"].map(items["order_id"].value_counts()).fillna(0)
    return pd.DataFrame(
        {
            "order_id": orders["order_id"],
            "purchase_date": pd.to_datetime(orders["order_purchase_timestamp"]).dt.normalize(),
            "state": orders["customer_state"],
            "category": orders["order_id"].map(main["category"]).fillna(UNCATEGORIZED),
            "seller": orders["order_id"].map(main["seller"]).fillna(""),
            "days_late": delay.astype("Int64"),
            "delivery_status": status,
            "delivered_at": delivered_at,
            "deadline": estimated,
            "item_count": item_count.astype("int8"),
        }
    )


def build_reviews(raw: Path) -> pd.DataFrame:
    """Uma linha por avaliação.

    Há avaliações ligadas a mais de um pedido. Elas contam uma vez só e ficam com o pedido em
    pior situação: sem entrega registrada, depois o maior atraso.
    """
    reviews = _read(raw, "order_reviews").merge(
        build_orders(raw), on="order_id", how="left", validate="many_to_one"
    )
    if reviews["purchase_date"].isna().any():
        raise ValueError("Há avaliação sem pedido correspondente")
    reviews["_rank"] = reviews["days_late"].astype("Float64").fillna(float("inf"))
    reviews = reviews.sort_values(["review_id", "_rank", "order_id"], ascending=[True, False, True])
    reviews["order_count"] = reviews.groupby("review_id")["order_id"].transform("size")
    reviews = reviews.drop_duplicates("review_id").reset_index(drop=True)
    texts = [
        join_text(title, message)
        for title, message in zip(
            reviews["review_comment_title"], reviews["review_comment_message"], strict=True
        )
    ]
    return pd.DataFrame(
        {
            "id": reviews["review_id"],
            "text": texts,
            "score": reviews["review_score"].astype("int8"),
            "review_date": pd.to_datetime(reviews["review_creation_date"]).dt.normalize(),
            "purchase_date": reviews["purchase_date"],
            "state": reviews["state"],
            "category": reviews["category"],
            "delivery_status": reviews["delivery_status"],
            "days_late": reviews["days_late"],
            "order_count": reviews["order_count"].astype("int8"),
            "item_count": reviews["item_count"],
            "seller": reviews["seller"],
            "written_after_deadline": pd.to_datetime(
                reviews["review_answer_timestamp"]
            ).dt.normalize()
            > reviews["deadline"],
            # Escreveu depois da entrega registrada? Sem entrega registrada, fica falso.
            "written_after_delivery": pd.to_datetime(reviews["review_answer_timestamp"])
            > reviews["delivered_at"],
        }
    )


def prepare(raw: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Devolve todas as avaliações, os documentos com texto e a contagem de cada etapa."""
    rows = _read(raw, "order_reviews")
    reviews = build_reviews(raw)
    documents = reviews[reviews["text"] != ""].reset_index(drop=True)
    documents["duplicate_key"] = documents["text"].map(duplicate_key)
    filled = (rows["review_comment_message"].str.strip() != "") | (
        rows["review_comment_title"].str.strip() != ""
    )
    with_text = rows.loc[filled, "review_id"].nunique()
    by_score = reviews["score"].value_counts().sort_index()
    documents_by_score = documents["score"].value_counts().reindex(by_score.index, fill_value=0)
    report = {
        "source_rows": len(rows),
        "unique_reviews": len(reviews),
        "reviews_with_multiple_orders": int((reviews["order_count"] > 1).sum()),
        "without_title_or_message": len(reviews) - with_text,
        "text_without_letters": with_text - len(documents),
        "documents": len(documents),
        "distinct_texts": int(documents["duplicate_key"].nunique()),
        "median_words": float(documents["text"].str.split().str.len().median()),
        "max_words": int(documents["text"].str.split().str.len().max()),
        "reviews_by_score": {str(n): int(q) for n, q in by_score.items()},
        "documents_by_score": {str(n): int(q) for n, q in documents_by_score.items()},
        "documents_by_delivery_status": {
            str(s): int(q) for s, q in documents["delivery_status"].value_counts().items()
        },
    }
    return reviews, documents, report
