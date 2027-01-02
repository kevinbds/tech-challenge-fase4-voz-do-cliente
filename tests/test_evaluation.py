import json

import numpy as np
import pytest

from voice_of_customer.evaluation import metrics
from voice_of_customer.evaluation.answers import refusal_summary
from voice_of_customer.evaluation.questions import load_questions
from voice_of_customer.evaluation.retrieval import judge_missing, score
from voice_of_customer.evaluation.topics import f1_scores


class FakeJudge:
    """Dá nota 2 a tudo e guarda quantos comentários recebeu."""

    def __init__(self):
        self.judged = 0

    def ask(self, system, user, schema, max_tokens):
        self.judged += len(schema["required"])
        return json.dumps(dict.fromkeys(schema["required"], 2))


def test_metrics_on_a_known_ranking():
    assert metrics.precision([2, 0, 1], 4) == 0.5
    assert metrics.recall([2, 0, 1], [2, 1, 1, 0], 4) == pytest.approx(2 / 3)
    assert metrics.ndcg([2, 1, 0], [0, 1, 2], 3) == 1
    assert metrics.ndcg([0, 1, 2], [0, 1, 2], 3) < 1


def test_interval_contains_the_mean():
    result = metrics.interval([0, 1] * 20)
    assert result["low"] < result["mean"] == 0.5 < result["high"]


def test_f1_ignores_topics_without_examples():
    expected = np.array([[1, 0], [1, 0]], bool)
    found = np.array([[1, 0], [0, 0]], bool)
    assert f1_scores(expected, found).tolist() == [pytest.approx(2 / 3), 1]


def test_questions_are_well_formed():
    questions = load_questions()
    assert len({q.id for q in questions}) == len({q.text for q in questions}) == len(questions)
    assert {q.kind for q in questions} == {"reports", "frequency", "no_evidence", "out_of_scope"}


def test_only_missing_pairs_are_judged(documents):
    question = next(q for q in load_questions() if q.kind == "reports")
    judgments, model = {(question.id, "a"): 0}, FakeJudge()
    assert sum(judge_missing([question], {question.id: [0, 1]}, documents, judgments, model)) == 1
    assert (judgments[question.id, "a"], judgments[question.id, "b"], model.judged) == (0, 2, 1)


def test_comment_outside_the_requested_filter_counts_as_an_error(documents):
    question = next(q for q in load_questions() if q.filters.states == ("RJ",))
    judgments = {(question.id, id_): 2 for id_ in "ab"}
    rows = score([question], {"any": {question.id: [0, 1]}}, documents, judgments)
    assert rows["precision"].tolist() == [0.1]
    assert rows["inside_filters"].tolist() == [0.1]


def test_refusals_are_split_by_expected_answer():
    records = [
        {"kind": "no_evidence", "refusal": "not_enough"},
        {"kind": "out_of_scope", "refusal": None},
        {"kind": "reports", "refusal": "no_reports"},
    ]
    assert refusal_summary(records) == {"correct_refusals": "1/2", "wrong_refusals": "1/1"}
