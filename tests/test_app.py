import pytest

pytest.importorskip("streamlit")

import streamlit as st
from streamlit.testing.v1 import AppTest
from test_assistant import FakeModel, build

from voice_of_customer import paths
from voice_of_customer.assistant import load
from voice_of_customer.llm import ModelError

EXAMPLE = "Qual foi o lucro da empresa em 2018?"


def open_app(monkeypatch, assistant):
    monkeypatch.setattr(load, "load_assistant", lambda: assistant)
    app = AppTest.from_file(str(paths.ROOT / "src" / "voice_of_customer" / "app.py"))
    st.cache_resource.clear()
    return app.run(timeout=20)


def button(app, label):
    return next(b for b in app.button if b.label == label)


def test_screen_shows_answer_filters_and_evidence(monkeypatch, documents, vector):
    statement = {"text": "A entrega atrasou.", "evidence": [1]}
    model = FakeModel({"scores": [1]}, {"supported": True, "statements": [statement]})
    app = open_app(monkeypatch, build(documents, vector, model))
    app.text_input(key="question").set_value("E a entrega?")
    button(app, "Perguntar").click()
    app.run(timeout=20)
    assert not app.exception
    assert any("A entrega atrasou. **[1]**" in m.value for m in app.markdown)
    assert app.multiselect(key="scores").value == [1]
    assert {t.value for t in app.text} >= {"A entrega atrasou", "Nao recebi, entrega atrasada"}


def test_changed_filters_are_used_again(monkeypatch, documents, vector):
    app = open_app(monkeypatch, build(documents, vector, FakeModel({"kind": "frequency"})))
    app.text_input(key="question").set_value("Quais os temas?")
    button(app, "Perguntar").click()
    app.run(timeout=20)
    app.multiselect(key="states").set_value(["RJ"])
    button(app, "Refazer com estes filtros").click()
    app.run(timeout=20)
    assert not app.exception
    assert app.multiselect(key="states").value == ["RJ"]
    assert any("filtros: 1." in c.value for c in app.caption)


def test_year_before_the_first_purchase_keeps_the_filter(monkeypatch, documents, vector):
    model = FakeModel({"kind": "frequency", "from": "2016-01-01", "to": "2018-12-31"})
    app = open_app(monkeypatch, build(documents, vector, model))
    button(app, EXAMPLE).click()
    app.run(timeout=20)
    assert str(app.date_input(key="start").value) == "2016-09-01"
    assert str(app.date_input(key="end").value) == "2018-10-31"


def test_model_offline_shows_a_clear_message(monkeypatch, documents, vector):
    class Offline(FakeModel):
        def ask(self, *args, **kwargs):
            raise ModelError("O modelo de linguagem não respondeu.")

    app = open_app(monkeypatch, build(documents, vector, Offline()))
    button(app, EXAMPLE).click()
    app.run(timeout=20)
    assert not app.exception
    assert "não respondeu" in app.error[0].value


def test_refusal_is_visible(monkeypatch, documents, vector):
    app = open_app(monkeypatch, build(documents, vector, FakeModel({"kind": "out_of_scope"})))
    button(app, EXAMPLE).click()
    app.run(timeout=20)
    assert not app.exception
    assert "não respondem" in app.warning[0].value


def test_missing_index_is_explained_on_the_screen(monkeypatch):
    def fail():
        raise load.MissingStep("Rode: uv run voc index")

    monkeypatch.setattr(load, "load_assistant", fail)
    app = AppTest.from_file(str(paths.ROOT / "src" / "voice_of_customer" / "app.py"))
    st.cache_resource.clear()
    app.run(timeout=20)
    assert not app.exception
    assert "voc index" in app.error[0].value


def test_topic_without_its_own_example_has_no_broken_marks(monkeypatch, documents, vector):
    """Um comentário só, com dois temas: o segundo tema fica sem exemplo para citar."""
    model = FakeModel(
        {"kind": "frequency", "scores": [1], "states": ["SP"], "categories": ["bebes"]}
    )
    app = open_app(monkeypatch, build(documents, vector, model))
    button(app, EXAMPLE).click()
    app.run(timeout=20)
    assert not app.exception
    lines = [m.value for m in app.markdown if m.value.startswith("- ")]
    assert len(lines) == 2
    assert not any("****" in line for line in lines)
