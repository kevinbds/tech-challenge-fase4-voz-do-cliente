import json

import pandas as pd
import pytest

from voice_of_customer.filters import Filters
from voice_of_customer.llm import ChatModel, ModelError
from voice_of_customer.topics.frequency import add_topics, topic_frequency
from voice_of_customer.topics.labeling import (
    label_all,
    publish_labels,
    published_labels,
    read_labels,
    tidy,
)

LABELS = {
    "a entrega atrasou": ["late_delivery"],
    "produto veio quebrado": ["defect_or_quality"],
    "muito bom": ["praise_store"],
    "nao recebi entrega atrasada": ["not_received", "late_delivery"],
}


class FakeModel(ChatModel):
    """Marca "other" em tudo e conta as chamadas."""

    def __init__(self):
        self.calls = 0

    def ask(self, system, user, schema=None, max_tokens=0):
        self.calls += 1
        return json.dumps({key: ["other"] for key in schema["required"]})


def test_tidy_drops_other_next_to_a_real_topic():
    assert tidy(["other", "praise_store", "praise_store"]) == ["praise_store"]
    assert tidy(["other"]) == ["other"]


def test_labeling_resumes_where_it_stopped(tmp_path):
    texts, path, model = (
        {str(i): f"texto {i}" for i in range(25)},
        tmp_path / "l.jsonl",
        FakeModel(),
    )
    assert sum(label_all(dict(list(texts.items())[:12]), path, model)) == 12
    assert sum(label_all(texts, path, model)) == 13
    assert read_labels(path).keys() == texts.keys()
    assert model.calls == 4


def test_truncated_answer_splits_the_batch(tmp_path):
    class Truncated(FakeModel):
        def ask(self, system, user, schema=None, max_tokens=0):
            answer = super().ask(system, user, schema, max_tokens)
            return answer[:5] if "texto 3" in user else answer

    texts, path = {str(i): f"texto {i}" for i in range(10)}, tmp_path / "l.jsonl"
    assert sum(label_all(texts, path, Truncated())) == 9
    assert texts.keys() - read_labels(path).keys() == {"3"}


def test_model_offline_stops_at_once(tmp_path):
    class Offline(FakeModel):
        def ask(self, *args, **kwargs):
            self.calls += 1
            raise ModelError("fora do ar")

    model = Offline()
    with pytest.raises(ModelError):
        list(label_all({str(i): "x" for i in range(2000)}, tmp_path / "l.jsonl", model))
    assert model.calls < 50


def test_line_cut_by_a_shutdown_is_labeled_again(tmp_path):
    path = tmp_path / "l.jsonl"
    path.write_text('{"key": "0", "topics": ["other"]}\n{"key": "1", "to', encoding="utf-8")
    assert sum(label_all({"0": "a", "1": "b"}, path, FakeModel())) == 1
    assert read_labels(path).keys() == {"0", "1"}


def test_missing_label_stops_the_count(documents):
    with pytest.raises(ValueError, match="voc label"):
        add_topics(documents, {})


def test_duplicates_count_in_frequency(documents):
    table = topic_frequency(add_topics(documents, LABELS), documents).set_index("topic")
    assert table.loc["praise_store", "comments"] == 2
    assert table.loc["late_delivery", "share"] == pytest.approx(2 / 5)


def test_adjusted_share_follows_all_reviews(documents):
    silent = pd.DataFrame({"score": [5] * 95})
    reviews = pd.concat([documents, silent], ignore_index=True)
    table = topic_frequency(add_topics(documents, LABELS), reviews).set_index("topic")
    # 97 das 100 avaliações têm nota 5, e todo comentário com nota 5 é elogio.
    assert table.loc["praise_store", "adjusted_share"] == pytest.approx(0.97)
    assert table.loc["late_delivery", "adjusted_share"] == pytest.approx(0.02)


def test_frequency_respects_filters(documents):
    table = topic_frequency(add_topics(documents, LABELS), documents, Filters(scores=(2,)))
    assert table["topic"].tolist() == ["defect_or_quality"]
    assert topic_frequency(add_topics(documents, LABELS), documents, Filters(scores=(3,))).empty


def test_published_labels_have_ids_only_and_can_be_read_back(documents, tmp_path):
    path = tmp_path / "labels.csv"
    publish_labels(documents, LABELS, path)
    assert "entrega atrasou" not in path.read_text(encoding="utf-8")
    assert published_labels(documents, path) == LABELS
