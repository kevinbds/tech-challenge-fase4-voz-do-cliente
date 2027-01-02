import pandas as pd
import pytest
from test_topics import LABELS

from voice_of_customer import management
from voice_of_customer.evaluation.metrics import wilson
from voice_of_customer.evaluation.retrieval import agreement
from voice_of_customer.management import analyze
from voice_of_customer.topics.frequency import add_topics


def test_wilson_matches_a_known_value():
    assert wilson(10, 100) == pytest.approx((0.0552, 0.1744), abs=1e-4)


def test_reports_are_crossed_with_real_delivery(documents):
    result = analyze(add_topics(documents, LABELS), documents)
    late = result["delivery"]["late"]
    assert (late["comments"], late["late_delivery"]["comments"]) == (2, 2)
    assert result["delivery"]["on_time"]["late_delivery"]["comments"] == 0
    assert result["not_received_timing"]["late"]["after_delivery"] == 0
    assert result["not_received_timing"]["late"]["after_deadline"] == 1
    scores = result["scores_by_delivery"]
    assert scores["late_before_arrival"]["reviews"] + scores["late_after_arrival"]["reviews"] == 2
    assert result["low_scores"]["delivery_topics"] == pytest.approx(2 / 3, abs=1e-4)
    assert scores["same_delay_after_arrival"]["reviews"] == 1
    on_time = result["low_scores"]["on_time_topics"]
    assert on_time["defect_or_quality"] == on_time["defect_or_quality"] | {
        "comments": 1,
        "total": 1,
    }
    first = result["topics"][0]
    assert first["comments"] == 2


def test_agreement_discounts_chance():
    check = {("q", str(i)): grade for i, grade in enumerate([2, 2, 0, 0])}
    same = {("q", str(i)): grade for i, grade in enumerate([1, 2, 0, 0])}
    half = {("q", str(i)): grade for i, grade in enumerate([2, 0, 2, 0])}
    assert agreement(check, same)["kappa"] == 1
    assert agreement(check, half)["kappa"] == 0


def test_category_shows_how_much_comes_from_one_seller(monkeypatch):
    """Em "artes", 30 de 40 têm defeito, e 28 são do mesmo vendedor. Nas outras, só 2 de 160."""
    monkeypatch.setattr(management, "MIN_COMMENTS", 20)
    documents = pd.DataFrame(
        {
            "category": ["artes"] * 40 + ["bebes"] * 160,
            "seller": ["v1"] * 28 + ["v2"] * 12 + ["v3"] * 160,
        }
    )
    flags = pd.DataFrame(False, index=documents.index, columns=management.PRODUCT)
    flags.loc[[*range(30), 50, 51], "defect_or_quality"] = True
    flags.loc[[0, 60, 61, 62], flags.columns != "defect_or_quality"] = True
    result = management.by_category(documents, flags)["defect_or_quality"]
    assert result["average"] == pytest.approx(32 / 200)
    (row,) = result["above_average"]
    assert (row["category"], row["comments"], row["total"]) == ("artes", 30, 40)
    assert row["top_seller"]["comments"] == 28
    assert row["without_top_seller"]["share"] == pytest.approx(2 / 12, abs=1e-4)
