from datetime import date

import numpy as np
import pandas as pd
import pytest

from voice_of_customer.filters import Filters
from voice_of_customer.knowledge_base.prepare import duplicate_key
from voice_of_customer.retrieval.hybrid import HybridSearch, rrf
from voice_of_customer.retrieval.lexical import LexicalSearch, terms
from voice_of_customer.retrieval.vector import VectorSearch

TOPICS = ("entreg", "atras", "quebr", "bom")


def encode(texts):
    """Codificador de teste: uma dimensão por tema, mais uma constante."""
    vectors = np.array([[t.lower().count(topic) for topic in TOPICS] + [0.1] for t in texts], float)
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
    table["duplicate_key"] = table["text"].map(duplicate_key)
    return table


@pytest.fixture
def vector(documents, tmp_path):
    search = VectorSearch(documents, tmp_path / "index", "test", encode)
    search.index(documents)
    return search


FILTERS = [
    Filters(),
    Filters(scores=(1, 2)),
    Filters(delivery_status=("late",), states=("SP",)),
    Filters(categories=("bebes",), purchased_from=date(2018, 4, 10)),
    Filters(purchased_from=date(2018, 2, 1), purchased_to=date(2018, 3, 10)),
    Filters(scores=(3,)),
]


@pytest.mark.parametrize("filters", FILTERS)
def test_vector_filter_matches_table_filter(documents, vector, filters):
    expected = set(np.flatnonzero(filters.mask(documents)))
    assert set(vector.search("entrega", 5, filters)) == expected


@pytest.mark.parametrize("filters", FILTERS)
def test_lexical_search_respects_filters(documents, filters):
    found = LexicalSearch(documents).search("entrega atrasada quebrado bom", 5, filters)
    assert set(found) == set(np.flatnonzero(filters.mask(documents)))


def test_reindexing_does_not_duplicate(documents, vector):
    assert vector.index(documents) == 0
    assert len(vector) == len(documents)


def test_terms_ignore_accents_and_inflection_but_keep_negation():
    assert terms("Não entregaram") == terms("nao entregaram")
    assert terms("atrasado") == terms("atrasados")
    assert "nao" in terms("não recebi")


def test_lexical_returns_nothing_for_unknown_terms(documents):
    assert LexicalSearch(documents).search("criptomoeda", 5) == []


def test_rrf_rewards_documents_in_both_rankings():
    assert rrf([[1, 2, 3], [4, 2, 5]])[0] == 2
    assert rrf([[], []]) == []


def test_hybrid_shows_duplicate_text_once(documents, vector):
    found = HybridSearch(documents, LexicalSearch(documents), vector).search("bom", 5)
    texts = [documents["duplicate_key"].iat[e.position] for e in found]
    assert texts.count("muito bom") == 1
    assert len(texts) == len(set(texts))


def test_reranker_sets_final_order(documents, vector):
    def prefer_broken(_, texts):
        return [1.0 if "quebrado" in t else 0.0 for t in texts]

    search = HybridSearch(documents, LexicalSearch(documents), vector, prefer_broken)
    first = search.search("entrega", 3)[0]
    assert (documents["id"].iat[first.position], first.relevance) == ("b", 1.0)
