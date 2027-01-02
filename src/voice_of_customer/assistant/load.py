"""Monta o assistente com a base, os índices e os modelos."""

import pandas as pd

from voice_of_customer import paths
from voice_of_customer.assistant.answer import Assistant
from voice_of_customer.llm import ChatModel
from voice_of_customer.models import encoder, reranker
from voice_of_customer.retrieval.hybrid import HybridSearch
from voice_of_customer.retrieval.lexical import LexicalSearch
from voice_of_customer.retrieval.vector import VectorSearch
from voice_of_customer.topics.frequency import add_topics
from voice_of_customer.topics.labeling import read_labels


class MissingStep(RuntimeError):
    """Falta rodar um passo da instalação."""


def load_assistant() -> Assistant:
    steps = {paths.DOCUMENTS: "voc prepare", paths.TOPIC_LABELS: "voc label --published"}
    for path, command in steps.items():
        if not path.exists():
            raise MissingStep(f"Falta um passo da instalação. Rode: uv run {command}")
    documents = add_topics(pd.read_parquet(paths.DOCUMENTS), read_labels(paths.TOPIC_LABELS))
    vector = VectorSearch(documents, paths.INDEXES, "bge-m3", encoder("bge-m3"))
    if len(vector) != len(documents):
        raise MissingStep("O índice de busca está incompleto. Rode: uv run voc index")
    search = HybridSearch(documents, LexicalSearch(documents), vector, reranker())
    reviews = pd.read_parquet(paths.REVIEWS)
    # Com a relevância mínima em uso, a reescrita evita recusas por engano (reports/limits.json).
    return Assistant(documents, reviews, search, ChatModel(), use_rewrite=True)
