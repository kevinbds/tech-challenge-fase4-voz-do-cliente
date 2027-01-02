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


def without_duplicates(documents: pd.DataFrame, positions: list[int]) -> list[int]:
    """Mantém só o primeiro de cada texto igual, para dar lugar a evidências diferentes."""
    seen: dict[str, int] = {}
    for p in positions:
        seen.setdefault(documents["duplicate_key"].iat[p], p)
    return list(seen.values())


@dataclass(frozen=True)
class Evidence:
    """Comentário escolhido e a posição dele na busca por palavras e na por significado."""

    position: int
    relevance: float | None
    word_rank: int | None = None
    meaning_rank: int | None = None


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

    def search(
        self, question: str, k: int = 12, filters: Filters = NO_FILTERS, rewrite: str = ""
    ) -> list[Evidence]:
        """Com "rewrite", busca também por esse texto, e vale a maior relevância dos dois.

        Só a pergunta não basta: "O que os clientes do Rio dizem sobre a greve?" recebe relevância
        quase zero até em comentário sobre a greve, porque ninguém escreve assim.
        """
        queries = [text for text in (question, rewrite) if text]
        # Repetidos ocupam vagas, então cada busca traz o dobro do necessário.
        rankings = [
            without_duplicates(self.documents, engine.search(text, 2 * self._candidates, filters))[
                : self._candidates
            ]
            for text in queries
            for engine in (self._lexical, self._vector)
        ]
        positions = without_duplicates(self.documents, rrf(rankings))
        words, meanings = (self._best_ranks(rankings[i::2]) for i in (0, 1))
        scores: list[float | None] = [None] * len(positions)
        if self._rerank and positions:
            positions = positions[: self._candidates]
            texts = [self.documents["text"].iat[p] for p in positions]
            by_query = [self._rerank(query, texts) for query in queries]
            scores = [float(max(values)) for values in zip(*by_query, strict=True)]
            order = sorted(range(len(positions)), key=lambda i: -scores[i])
            positions, scores = [positions[i] for i in order], [scores[i] for i in order]
        return [
            Evidence(p, score, words.get(p), meanings.get(p))
            for p, score in zip(positions[:k], scores[:k], strict=True)
        ]

    @staticmethod
    def _best_ranks(rankings: list[list[int]]) -> dict[int, int]:
        best: dict[int, int] = {}
        for ranking in rankings:
            for rank, position in enumerate(ranking, 1):
                best[position] = min(rank, best.get(position, rank))
        return best
