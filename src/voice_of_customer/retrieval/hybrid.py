"""Junta as duas buscas, reordena os candidatos e escolhe as evidências."""

from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from voice_of_customer.filters import NO_FILTERS, Filters
from voice_of_customer.retrieval.lexical import LexicalSearch
from voice_of_customer.retrieval.vector import VectorSearch

Reranker = Callable[[str, list[str]], list[float]]


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal Rank Fusion: soma 1/(k + posição) e dispensa escalas comparáveis."""
    points: dict[int, float] = {}
    for ranking in rankings:
        for position, document in enumerate(ranking, 1):
            points[document] = points.get(document, 0.0) + 1 / (k + position)
    return sorted(points, key=lambda d: -points[d])


@dataclass(frozen=True)
class Evidence:
    position: int
    relevance: float | None


class HybridSearch:
    def __init__(
        self,
        documents: pd.DataFrame,
        lexical: LexicalSearch,
        vector: VectorSearch,
        rerank: Reranker | None = None,
        candidates: int = 50,
    ):
        self.documents = documents
        self._lexical = lexical
        self._vector = vector
        self._rerank = rerank
        self._candidates = candidates

    def _without_duplicates(self, positions: list[int]) -> list[int]:
        """Mantém só o primeiro de cada texto igual, para dar lugar a evidências diferentes."""
        seen: dict[str, int] = {}
        for p in positions:
            seen.setdefault(self.documents["duplicate_key"].iat[p], p)
        return list(seen.values())

    def search(self, question: str, k: int = 12, filters: Filters = NO_FILTERS) -> list[Evidence]:
        # Repetidos ocupam vagas, então cada busca traz o dobro do necessário.
        rankings = [
            self._without_duplicates(engine.search(question, 2 * self._candidates, filters))
            for engine in (self._lexical, self._vector)
        ]
        positions = self._without_duplicates(
            rrf([ranking[: self._candidates] for ranking in rankings])
        )
        if not self._rerank or not positions:
            return [Evidence(p, None) for p in positions[:k]]
        positions = positions[: self._candidates]
        scores = self._rerank(question, [self.documents["text"].iat[p] for p in positions])
        order = sorted(zip(positions, scores, strict=True), key=lambda pair: -pair[1])
        return [Evidence(p, float(score)) for p, score in order[:k]]
