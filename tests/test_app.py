import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest
from test_assistant import FakeModel, build

from voice_of_customer import paths
from voice_of_customer.assistant import load


def open_app(monkeypatch, assistant):
    monkeypatch.setattr(load, "load_assistant", lambda: assistant)
    app = AppTest.from_file(str(paths.ROOT / "src" / "voice_of_customer" / "app.py"))
    import streamlit as st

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


def test_refusal_is_visible(monkeypatch, documents, vector):
    app = open_app(monkeypatch, build(documents, vector, FakeModel({"kind": "out_of_scope"})))
    button(app, "Qual foi o lucro da empresa em 2018?").click()
    app.run(timeout=20)
    assert not app.exception
    assert "não respondem" in app.warning[0].value
