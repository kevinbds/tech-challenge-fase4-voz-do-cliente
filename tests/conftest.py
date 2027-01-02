import numpy as np
import pandas as pd
import pytest

from voice_of_customer.knowledge_base.prepare import duplicate_key
from voice_of_customer.retrieval.vector import VectorSearch

WORDS = ("entreg", "atras", "quebr", "bom")


def encode(texts):
    """Codificador de teste: uma dimensão por palavra, mais uma constante."""
    vectors = np.array([[t.lower().count(word) for word in WORDS] + [0.1] for t in texts], float)
    return (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)


@pytest.fixture
def documents():
    rows = [
        ("a", "A entrega atrasou", 1, "late", "artes", "SP", "2018-01-10"),
        ("b", "Produto veio quebrado", 2, "on_time", "artes", "RJ", "2018-02-10"),
        ("c", "Muito bom!", 5, "on_time", "bebes", "SP", "2018-03-10"),
        ("d", "muito bom", 5, "on_time", "bebes", "MG", "2018-04-10"),
        ("e", "Nao recebi, entrega atrasada", 1, "late", "bebes", "SP", "2018-05-10"),
    ]
    columns = ["id", "text", "score", "delivery_status", "category", "state", "purchase_date"]
    table = pd.DataFrame(rows, columns=columns)
    table["purchase_date"] = pd.to_datetime(table["purchase_date"])
    table["item_count"] = 1
    table["days_late"] = [4, 0, 0, 0, 5]
    table["written_after_delivery"] = [True, True, True, True, False]
    table["written_after_deadline"] = [True, False, False, False, True]
    table["seller"] = ["v1", "v2", "v1", "v1", "v1"]
    table["duplicate_key"] = table["text"].map(duplicate_key)
    return table


@pytest.fixture
def vector(documents, tmp_path):
    search = VectorSearch(documents, tmp_path / "index", "test", encode)
    search.index(documents)
    return search
