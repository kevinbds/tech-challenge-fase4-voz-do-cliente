"""Busca por palavras (BM25), forte em termos exatos."""

import re
import unicodedata

import bm25s
import numpy as np
import pandas as pd
import Stemmer

from voice_of_customer.filters import NO_FILTERS, Filters

_STEMMER = Stemmer.Stemmer("portuguese")
# "não" e "nunca" ficam de fora desta lista de propósito: mudam o sentido do relato.
_STOPWORDS = frozenset(
    "a o as os um uma uns umas de do da dos das em no na nos nas por pelo pela para pra com que e "
    "ou se ao aos foi ser eu me meu minha seu sua sobre qual quais quem como quando onde".split()
)


def terms(text: str) -> list[str]:
    """Palavras sem acento e reduzidas ao radical. Clientes escrevem "nao" e "não"."""
    # O acento sai antes da redução: com ele, "não" viraria "na" e a negação se perderia.
    plain = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
    return _STEMMER.stemWords([w for w in re.findall(r"\w+", plain) if w not in _STOPWORDS])


class LexicalSearch:
    def __init__(self, documents: pd.DataFrame):
        self.documents = documents
        self._bm25 = bm25s.BM25()
        self._bm25.index([terms(t) for t in documents["text"]], show_progress=False)

    def search(self, question: str, k: int, filters: Filters = NO_FILTERS) -> list[int]:
        """Posições dos documentos, do mais ao menos parecido. Sem termo em comum, não entra."""
        known = [t for t in terms(question) if t in self._bm25.vocab_dict]
        if not known:
            return []
        points = self._bm25.get_scores(known)
        points = np.where(filters.mask(self.documents), points, 0.0)
        order = np.argsort(-points, kind="stable")[:k]
        return [int(i) for i in order if points[i] > 0]
