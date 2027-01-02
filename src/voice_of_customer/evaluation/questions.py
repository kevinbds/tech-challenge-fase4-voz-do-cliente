"""Perguntas de avaliação: o tipo esperado, os filtros esperados e a parte (ajuste ou teste)."""

import json
from dataclasses import dataclass
from datetime import date

from voice_of_customer import paths
from voice_of_customer.filters import Filters


@dataclass(frozen=True)
class EvaluationQuestion:
    id: str
    kind: str
    split: str
    source: str
    text: str
    filters: Filters


def read_filters(raw: dict) -> Filters:
    lists = ("scores", "delivery_status", "categories", "states")
    return Filters(
        **{field: tuple(raw.get(field, ())) for field in lists},
        purchased_from=date.fromisoformat(raw["from"]) if "from" in raw else None,
        purchased_to=date.fromisoformat(raw["to"]) if "to" in raw else None,
    )


def load_questions() -> list[EvaluationQuestion]:
    return [
        EvaluationQuestion(
            row["id"],
            row["kind"],
            row["split"],
            row["source"],
            row["question"],
            read_filters(row["filters"]),
        )
        for row in json.loads(paths.QUESTIONS.read_text(encoding="utf-8"))
    ]
