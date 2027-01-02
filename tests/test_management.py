import pytest
from test_topics import LABELS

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
    first = result["topics"][0]
    assert first["comments"] == 2


def test_agreement_discounts_chance():
    check = {("q", str(i)): grade for i, grade in enumerate([2, 2, 0, 0])}
    same = {("q", str(i)): grade for i, grade in enumerate([1, 2, 0, 0])}
    half = {("q", str(i)): grade for i, grade in enumerate([2, 0, 2, 0])}
    assert agreement(check, same)["kappa"] == 1
    assert agreement(check, half)["kappa"] == 0
