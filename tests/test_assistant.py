import json

import pytest
from test_topics import LABELS

from voice_of_customer.assistant.answer import (
    Assistant,
    check_statements,
    outside_period,
    without_quantity,
)
from voice_of_customer.assistant.question import plan_question
from voice_of_customer.llm import ChatModel
from voice_of_customer.retrieval.hybrid import HybridSearch
from voice_of_customer.retrieval.lexical import LexicalSearch
from voice_of_customer.topics.frequency import add_topics

PLAN = {
    "kind": "reports",
    "search": "entrega",
    "focus": "all",
    "topics": [],
    "scores": [],
    "delivery_status": [],
    "categories": [],
    "states": [],
    "from": "",
    "to": "",
}


class FakeModel(ChatModel):
    """Devolve o plano combinado e, depois, a resposta combinada. Guarda o que recebeu."""

    def __init__(self, plan=None, answer=None):
        self.plan = PLAN | (plan or {})
        self.answer = answer or {"supported": False, "statements": []}
        self.received = []

    def ask(self, system, user, schema=None, max_tokens=0):
        self.received.append(user)
        return json.dumps(self.plan if "kind" in schema["properties"] else self.answer)


def build(documents, vector, model, relevance=1.0):
    documents = add_topics(documents, LABELS)
    search = HybridSearch(
        documents, LexicalSearch(documents), vector, lambda _, texts: [relevance] * len(texts)
    )
    return Assistant(documents, documents, search, model)


def test_answer_cites_the_comments_it_used(documents, vector):
    statement = {"text": "A entrega atrasou [1].", "evidence": [1]}
    model = FakeModel(answer={"supported": True, "statements": [statement]})
    answer = build(documents, vector, model).ask("E a entrega?")
    assert answer.refusal is None
    assert answer.text == "A entrega atrasou. [1]"
    assert answer.evidence.loc[1, "text"] in model.received[-1]


def test_model_is_told_which_filters_were_used(documents, vector):
    model = FakeModel(plan={"states": ["SP"], "scores": [1, 2]})
    build(documents, vector, model).ask("O que dizem em São Paulo?")
    assert "pedidos com: nota 1 ou 2; estado SP." in model.received[1]


def test_out_of_scope_does_not_search_or_write(documents, vector):
    model = FakeModel(plan={"kind": "out_of_scope"})
    answer = build(documents, vector, model).ask("Qual foi o lucro?")
    assert (answer.refusal, len(model.received)) == ("out_of_scope", 1)


def test_irrelevant_comments_become_a_refusal(documents, vector):
    model = FakeModel(answer={"supported": True, "statements": [{"text": "x", "evidence": [1]}]})
    answer = build(documents, vector, model, relevance=0.0).ask("Falam de drones?")
    assert (answer.refusal, len(model.received)) == ("no_reports", 1)


def test_filters_without_comments_become_a_refusal(documents, vector):
    answer = build(documents, vector, FakeModel(plan={"scores": [3]})).ask("E a nota 3?")
    assert answer.refusal == "no_reports"


def test_unsupported_answer_becomes_a_refusal(documents, vector):
    assert build(documents, vector, FakeModel()).ask("E a entrega?").refusal == "not_enough"


def test_frequency_numbers_come_from_the_count(documents, vector):
    plan = {"kind": "frequency", "focus": "complaints"}
    answer = build(documents, vector, FakeModel(plan=plan)).ask("Quais os principais problemas?")
    assert answer.statements[0].count == "Atraso ou demora: 40,0% dos comentários (2 de 5)."
    assert "Elogio" not in answer.text
    for statement in answer.statements:
        assert set(statement.evidence) <= set(answer.evidence.index)


def test_count_warns_when_it_may_not_answer(documents, vector):
    question, plan = "Qual a nota média?", {"kind": "frequency"}
    answer = build(documents, vector, FakeModel(plan=plan)).ask(question)
    assert answer.warning and answer.statements and answer.refusal is None
    model = FakeModel(plan=plan, answer={"supported": True, "statements": []})
    assert build(documents, vector, model).ask(question).warning == ""


@pytest.mark.parametrize(
    ("question", "outside"),
    [
        ("Quais os problemas em 2023?", True),
        ("E as reclamações de 2015?", True),
        ("Compare 2018 com o ano 2019", False),
        ("E em 2017?", False),
        ("Produto de 2000 reais veio com defeito?", False),
        ("O que dizem da entrega?", False),
    ],
)
def test_year_outside_the_data_is_noticed(question, outside):
    assert outside_period(question) is outside


@pytest.mark.parametrize(
    "item",
    [
        {"text": "Sem comentário válido", "evidence": [99]},
        {"text": "Atrasou 30 dias", "evidence": [1]},
        {"text": "", "evidence": [1]},
    ],
)
def test_statements_without_support_are_dropped(documents, item):
    evidence = documents.set_axis(range(1, len(documents) + 1))
    assert check_statements([item], evidence) == ()


@pytest.mark.parametrize(
    ("written", "expected"),
    [
        ("Vários mencionam atraso.", "Há clientes que mencionam atraso."),
        ("Muitos clientes dizem que atrasou.", "Há clientes que dizem que atrasou."),
        ("Vários clientes tiveram atraso.", "Há clientes que tiveram atraso."),
        ("Muitos clientes irritados pedem troca.", "Muitos clientes irritados pedem troca."),
        ("A maioria dos clientes reclama.", "Parte dos clientes reclama."),
        ("Muitos produtos chegam quebrados.", "Muitos produtos chegam quebrados."),
    ],
)
def test_model_cannot_say_how_many_clients(written, expected):
    assert without_quantity(written) == expected


def test_numbers_from_the_question_and_scores_are_allowed(documents):
    evidence = documents.set_axis(range(1, len(documents) + 1))
    item = {"text": "Em 2018, deram nota 1 pelo atraso.", "evidence": [1]}
    assert check_statements([item], evidence, "E em 2018?")
    assert not check_statements([item], evidence, "E agora?")


def test_plan_ignores_invalid_and_all_inclusive_filters():
    raw = {
        "scores": [1, 2, 3, 4, 5],
        "categories": ["inventada"],
        "from": "ontem",
        "states": ["SP"],
    }
    plan = plan_question("?", ["artes", "bebes"], FakeModel(plan=raw))
    assert (plan.filters.scores, plan.filters.categories) == ((), ())
    assert (plan.filters.purchased_from, plan.filters.states) == (None, ("SP",))
