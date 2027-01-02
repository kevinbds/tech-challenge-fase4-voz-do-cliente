import httpx
import pytest

from voice_of_customer import paths
from voice_of_customer.assistant import load
from voice_of_customer.formatting import category_label, category_name
from voice_of_customer.llm import ChatModel, InvalidAnswer, ModelError

SCHEMA = {"type": "object", "properties": {"ok": {}}, "required": ["ok"]}


def reply(monkeypatch, content=None, status=200):
    body = {"choices": [{"message": {"content": content}}]}
    request = httpx.Request("POST", "http://127.0.0.1")
    monkeypatch.setattr(
        httpx, "post", lambda *a, **k: httpx.Response(status, json=body, request=request)
    )


def test_missing_step_says_which_command_to_run(monkeypatch, tmp_path):
    monkeypatch.setattr(paths, "DOCUMENTS", tmp_path / "documents.parquet")
    with pytest.raises(load.MissingStep, match="voc prepare"):
        load.load_assistant()


def test_incomplete_index_is_reported(monkeypatch, documents, vector, tmp_path):
    for name in ("DOCUMENTS", "REVIEWS"):
        monkeypatch.setattr(paths, name, tmp_path / f"{name}.parquet")
        documents.to_parquet(tmp_path / f"{name}.parquet")
    monkeypatch.setattr(paths, "TOPIC_LABELS", tmp_path / "DOCUMENTS.parquet")
    monkeypatch.setattr(load, "read_labels", lambda _: {})
    monkeypatch.setattr(load, "add_topics", lambda table, _: table)
    monkeypatch.setattr(load, "encoder", lambda _: None)
    monkeypatch.setattr(load, "VectorSearch", lambda *_: documents.iloc[:2])
    with pytest.raises(load.MissingStep, match="voc index"):
        load.load_assistant()


def test_model_answer_is_read(monkeypatch):
    reply(monkeypatch, '{"ok": 1}')
    assert ChatModel().ask_json("", "", SCHEMA, 10) == {"ok": 1}


@pytest.mark.parametrize("content", ['{"ok": ', "{}", "[]", "", None])
def test_bad_model_answer_has_a_clear_message(monkeypatch, content):
    reply(monkeypatch, content)
    with pytest.raises(InvalidAnswer, match="Tente de novo"):
        ChatModel().ask_json("", "", SCHEMA, 10)


def test_model_not_downloaded_has_a_clear_message(monkeypatch):
    reply(monkeypatch, status=404)
    with pytest.raises(ModelError, match="foi baixado"):
        ChatModel().ask("", "")


def test_screen_name_does_not_change_the_text_sent_to_the_model():
    assert category_label("moveis_escritorio") == "Móveis de escritório"
    assert category_name("moveis_escritorio") == "Móveis escritório"
    assert category_label("telefonia") == "Telefonia"
