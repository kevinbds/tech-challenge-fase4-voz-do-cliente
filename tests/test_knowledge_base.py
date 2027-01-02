import hashlib
import zipfile

import pandas as pd
import pytest

from voice_of_customer.knowledge_base.download import extract, missing_files
from voice_of_customer.knowledge_base.prepare import clean, join_text, prepare


@pytest.fixture
def raw(tmp_path):
    """Base mínima com os casos que já causaram duplicação ou perda na Olist."""
    orders = [
        # id, compra, entregue, previsto
        ("p1", "2018-01-01 10:00:00", "2018-01-10 23:50:00", "2018-01-10 00:00:00"),
        ("p2", "2018-01-02 10:00:00", "2018-01-15 08:00:00", "2018-01-10 00:00:00"),
        ("p3", "2018-01-03 10:00:00", "", "2018-01-10 00:00:00"),
        ("p4", "2018-01-04 10:00:00", "2018-01-05 08:00:00", "2018-01-10 00:00:00"),
    ]
    tables = {
        "orders": pd.DataFrame(
            [(p, f"c{p}", "delivered", c, e, v) for p, c, e, v in orders],
            columns=[
                "order_id",
                "customer_id",
                "order_status",
                "order_purchase_timestamp",
                "order_delivered_customer_date",
                "order_estimated_delivery_date",
            ],
        ),
        "customers": pd.DataFrame(
            [(f"c{p[0]}", "SP") for p in orders], columns=["customer_id", "customer_state"]
        ),
        "order_items": pd.DataFrame(
            [
                ("p1", "1", "barato", "5.0", "v1"),
                ("p1", "2", "caro", "90.0", "v2"),
                ("p2", "1", "vazio", "9.0", "v1"),
            ],
            columns=["order_id", "order_item_id", "product_id", "price", "seller_id"],
        ),
        "products": pd.DataFrame(
            [("barato", "artes"), ("caro", "perfumaria"), ("vazio", "")],
            columns=["product_id", "product_category_name"],
        ),
        "order_reviews": pd.DataFrame(
            [
                ("r1", "p1", "5", "10", "Muito bom!", "2018-01-11 00:00:00", "2018-01-11 12:00:00"),
                (
                    "r2",
                    "p2",
                    "1",
                    "",
                    "Chegou\r\n\r\natrasado",
                    "2018-01-12 00:00:00",
                    "2018-01-12 12:00:00",
                ),
                (
                    "r2",
                    "p3",
                    "1",
                    "",
                    "Chegou\r\n\r\natrasado",
                    "2018-01-12 00:00:00",
                    "2018-01-12 12:00:00",
                ),
                ("r3", "p4", "5", "", "muito bom", "2018-01-06 00:00:00", "2018-01-06 12:00:00"),
                ("r4", "p4", "4", "", "", "2018-01-06 00:00:00", "2018-01-06 12:00:00"),
                ("r5", "p4", "3", "", "👍 10", "2018-01-06 00:00:00", "2018-01-06 12:00:00"),
            ],
            columns=[
                "review_id",
                "order_id",
                "review_score",
                "review_comment_title",
                "review_comment_message",
                "review_creation_date",
                "review_answer_timestamp",
            ],
        ),
    }
    for name, table in tables.items():
        table.to_csv(tmp_path / f"olist_{name}_dataset.csv", index=False)
    return tmp_path


def test_cleaning_keeps_accents_and_negation():
    assert clean("  Não\r\n\r\nrecebi\x00 o  produto ") == "Não recebi o produto"


@pytest.mark.parametrize(
    ("title", "message", "expected"),
    [
        ("Recomendo", "", "Recomendo"),
        ("Atraso.", "Demorou um mês", "Atraso. Demorou um mês"),
        ("recomendo", "Recomendo a loja", "Recomendo a loja"),
        ("10", "Gostei", "Gostei"),
        ("", "...", ""),
    ],
)
def test_title_and_message_are_joined(title, message, expected):
    assert join_text(title, message) == expected


def test_review_with_two_orders_counts_once_with_worst_status(raw):
    _, documents, report = prepare(raw)
    assert documents["id"].is_unique
    shared = documents.set_index("id").loc["r2"]
    assert (shared["order_count"], shared["delivery_status"]) == (2, "not_delivered")
    assert report["reviews_with_multiple_orders"] == 1


def test_multiple_items_do_not_duplicate_and_use_priciest_category(raw):
    _, documents, _ = prepare(raw)
    assert documents.set_index("id")["category"].to_dict() == {
        "r1": "perfumaria",
        "r2": "uncategorized",
        "r3": "uncategorized",
    }


def test_delivery_on_estimated_day_is_not_late(raw):
    _, documents, _ = prepare(raw)
    first = documents.set_index("id").loc["r1"]
    assert (first["days_late"], first["delivery_status"]) == (0, "on_time")


def test_comment_written_before_delivery_is_marked(raw):
    reviews = prepare(raw)[0].set_index("id")
    # r1 e r3 escreveram depois de receber; r2 está ligada a um pedido sem entrega registrada.
    assert reviews["written_after_delivery"].to_dict() == {
        "r1": True,
        "r2": False,
        "r3": True,
        "r4": True,
        "r5": True,
    }
    # O prazo de todos era dia 10: r1 e r2 escreveram nos dias 11 e 12, e os outros no dia 6.
    assert reviews.index[reviews["written_after_deadline"]].tolist() == ["r1", "r2"]
    assert reviews["seller"].to_dict() == {"r1": "v2", "r2": "", "r3": "", "r4": "", "r5": ""}
    assert reviews["item_count"].to_dict() == {"r1": 2, "r2": 0, "r3": 0, "r4": 0, "r5": 0}


def test_counts_add_up(raw):
    reviews, documents, r = prepare(raw)
    discarded = r["without_title_or_message"] + r["text_without_letters"]
    assert r["unique_reviews"] == discarded + r["documents"] == len(reviews) == 5
    assert sum(r["documents_by_score"].values()) == len(documents) == 3
    assert r["distinct_texts"] == 2


def test_file_with_unexpected_hash_is_rejected(tmp_path):
    archive = tmp_path / "data.zip"
    with zipfile.ZipFile(archive, "w") as zip_:
        zip_.writestr("a.csv", "content")
    target = tmp_path / "raw"
    with pytest.raises(ValueError, match="a.csv"):
        extract(archive, target, {"a.csv": "0" * 64})
    assert list(target.iterdir()) == []
    valid = {"a.csv": hashlib.sha256(b"content").hexdigest()}
    extract(archive, target, valid)
    assert missing_files(target, valid) == []
